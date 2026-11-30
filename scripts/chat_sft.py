"""
Supervised fine-tuning (SFT) or RL-preference training.
Run as:

    torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- \\
        --dataset-root /path/to/sft_data \\
        --num-iterations 2000

Dataset format: parquet files under domain subdirectories, each with a 'messages' column.
'messages' is a list of {"role": "user"/"assistant"/"system", "content": "..."} dicts,
or a JSON-serialised string of the same structure.

For RL-style training where only the last assistant turn is supervised:
    --mask-history
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import gc
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "nanollm", "inductor"))
import time

import torch
import torch._inductor.config as inductor_config
import wandb

inductor_config.fx_graph_cache = True

import torch.distributed as dist

from nanollm.checkpoint_manager import (
    add_checkpoint_retention_arg,
    load_model,
    load_optimizer_state,
    prune_checkpoints,
    save_checkpoint,
)
from nanollm.common import (
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_peak_flops,
    is_ddp_initialized,
    print0,
)
from nanollm.dataloader import sft_loader, sft_pretokenized_loader
from nanovllm import EngineConfig, LLMEngine, SamplingParams
from nanollm.flash_attention import HAS_FA3
from nanollm.loss_eval import evaluate_loss
from nanollm.memory_preflight import check_cuda_memory, reclaim_cuda_cache
from scripts.chat_eval import run_chat_eval
from tasks.sft.registry import CHAT_TASKS, CHAT_TASKS_BY_NAME

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="SFT / RL fine-tuning")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--load-optimizer", type=int, default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
# Dataset
parser.add_argument("--dataset-root", type=str, required=True, help="root folder whose subdirectories are domains; each domain contains parquet files with a 'messages' column")
parser.add_argument("--buffer-size", type=int, default=128, help="per-domain conversation buffer size for best-fit packing")
parser.add_argument("--mask-history", action="store_true", help="only supervise the last assistant turn (RL-style); default: supervise all assistant turns (SFT-style)")
parser.add_argument("--pretokenized", action="store_true", help="dataset-root is an offline neat-packed SFT dataset (scripts/pretokenize.py --mode sft); uses block-diagonal attention")
# Training horizon
parser.add_argument("--num-iterations", type=int, required=True, help="number of optimisation steps")
# Batch sizes
parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain checkpoint)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain checkpoint)")
parser.add_argument("--total-batch-size", type=int, default=None, help="total batch size in tokens (default: inherit from pretrain checkpoint)")
# Optimisation
parser.add_argument("--embedding-lr", type=float, default=None, help="LR for embedding params (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="LR for unembedding params (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="LR for matrix params (Muon; default: inherit from pretrain)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="fraction of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="fraction of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# Evaluation
parser.add_argument("--eval-every", type=int, default=200, help="evaluate val loss every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=40*524288, help="tokens to use for val loss evaluation")
parser.add_argument("--chatcore-every", type=int, default=-1, help="evaluate ChatCORE metric every N steps (-1 = disable)")
parser.add_argument(
    "--chatcore-batch-size",
    type=int,
    default=32,
    help="evaluation batch size for ChatCORE tasks (independent of training batch size)",
)
parser.add_argument(
    "--sample-every",
    type=int,
    default=-1,
    help="generate fixed chat samples every N steps (-1 = disable)",
)
parser.add_argument(
    "--sample-max-tokens",
    type=int,
    default=64,
    help="maximum new tokens for each periodic chat sample",
)
parser.add_argument(
    "--inference-kv-cache-gib",
    type=float,
    default=4.0,
    help="GPU memory reserved for the paged KV cache during ChatCORE",
)
parser.add_argument(
    "--save-every",
    type=int,
    default=-1,
    help="save checkpoints every N steps (-1 = only at end)",
)
parser.add_argument(
    "--memory-check-only", action="store_true",
    help="run one CUDA training update and check enabled eval/sampling workloads, then exit without saving",
)
parser.add_argument("--no-compile", action="store_true", help="disable torch.compile")
add_checkpoint_retention_arg(parser)
args = parser.parse_args()
assert args.num_iterations > 0, "--num-iterations must be > 0"
assert args.chatcore_batch_size > 0, "--chatcore-batch-size must be > 0"
assert args.sample_max_tokens > 0, "--sample-max-tokens must be > 0"
assert args.inference_kv_cache_gib > 0, "--inference-kv-cache-gib must be > 0"
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
if args.memory_check_only and device_type != "cuda":
    parser.error("--memory-check-only requires CUDA")
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_current_memory = torch.cuda.memory_allocated if device_type == "cuda" else lambda: 0
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float("inf")

use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanollm-sft", name=args.run, config=user_config)

if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

# Load model + tokenizer
model, tokenizer, meta = load_model("base", device, phase="train", model_tag=args.model_tag, step=args.model_step)

# Inherit hyperparameters from pretrained checkpoint where not explicitly set
pretrain_user_config = meta.get("user_config", {})
for name, fallback, source in [
    ("max_seq_len",       2048,   meta),
    ("device_batch_size", 32,     meta),
    ("total_batch_size",  524288, meta),
    ("embedding_lr",      0.3,    pretrain_user_config),
    ("unembedding_lr",    0.004,  pretrain_user_config),
    ("matrix_lr",         0.02,   pretrain_user_config),
]:
    arg_val = getattr(args, name)
    pretrain_val = source.get(name)
    if arg_val is None:
        resolved = pretrain_val if pretrain_val is not None else fallback
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from pretrained checkpoint")
    elif pretrain_val is not None and arg_val != pretrain_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}")
    else:
        print0(f"Using {name}={arg_val}")

orig_model = model
if args.pretokenized and not args.no_compile:
    print0("!" * 80)
    print0("WARNING: --pretokenized uses per-batch-varying cu_seqlens for block-diagonal")
    print0("attention, which is incompatible with torch.compile(dynamic=False). Forcing")
    print0("--no-compile. (Revisit dynamic=True once training is confirmed working.)")
    print0("!" * 80)
    args.no_compile = True
if args.no_compile:
    print0("torch.compile disabled (--no-compile flag set)")
else:
    model = torch.compile(model, dynamic=False)
model_config_kwargs = meta.get("model_config", {})
_flops_global_batch = args.device_batch_size * ddp_world_size
num_flops_per_token = model.estimate_flops(_flops_global_batch, args.max_seq_len) / (_flops_global_batch * args.max_seq_len)

tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
assert args.total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# Optimizer
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=0.0,
)

base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_data = load_optimizer_state("base", device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step)
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                for p in group["params"]:
                    state = optimizer.state[p]
                    if "momentum_buffer" in state:
                        state["momentum_buffer"].zero_()
        print0("Loaded optimizer state (momentum buffers zeroed, second moments kept, LRs reset)")
    else:
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer")

if device_type == "cuda" and hasattr(optimizer, "initialize_state"):
    optimizer.initialize_state()

scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# Scale initial LR
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# LR schedule (warmup → constant → warmdown)
def get_lr_multiplier(step):
    progress = step / args.num_iterations
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

def get_muon_momentum(step):
    frac = min(step / 300, 1.0)
    return (1 - frac) * 0.85 + frac * 0.95

# -----------------------------------------------------------------------------
# Dataloaders
if args.pretokenized:
    print0("Loading SFT dataloader — mode: pretokenized (offline neat-packed, block-diagonal)")
    train_loader = sft_pretokenized_loader(
        args.device_batch_size, args.max_seq_len, split="train",
        dataset_root=args.dataset_root, device=device,
    )
    build_val_loader = lambda: sft_pretokenized_loader(
        args.device_batch_size, args.max_seq_len, split="val",
        dataset_root=args.dataset_root, device=device,
    )
else:
    mode_str = "RL (last-turn only)" if args.mask_history else "SFT (all assistant turns)"
    print0(f"Loading SFT dataloader — mode: {mode_str}")
    train_loader = sft_loader(
        args.device_batch_size, args.max_seq_len, split="train",
        dataset_root=args.dataset_root, tokenizer=tokenizer,
        device=device, buffer_size=args.buffer_size, mask_history=args.mask_history,
    )
    build_val_loader = lambda: sft_loader(
        args.device_batch_size, args.max_seq_len, split="val",
        dataset_root=args.dataset_root, tokenizer=tokenizer,
        device=device, buffer_size=args.buffer_size, mask_history=args.mask_history,
    )

# -----------------------------------------------------------------------------
# Training loop
def unpack_batch(batch):
    """sft_loader yields (x, y); sft_pretokenized_loader yields (x, y, cu_seqlens, position_ids)."""
    if len(batch) == 4:
        return batch
    x, y = batch
    return x, y, None, None


x, y, cu_seqlens, position_ids = unpack_batch(next(train_loader))
min_val_loss    = float("inf")
last_val_loss   = None
smooth_loss     = 0.0
ema_beta        = 0.9
total_train_time = 0.0
last_chatcore = None
last_chatcore_metrics = {}
step = 0


eval_steps = max(1, args.eval_tokens // world_tokens_per_fwdbwd)
if device_type == "cuda":
    print0("CUDA memory preflight | first training update", flush=True)


def run_validation(steps):
    model.eval()
    try:
        return evaluate_loss(model, build_val_loader(), steps)
    finally:
        model.train()


def build_chatcore_engine():
    return LLMEngine(
        orig_model,
        tokenizer,
        EngineConfig(
            max_num_seqs=args.chatcore_batch_size,
            kv_cache_memory_gib=args.inference_kv_cache_gib,
        ),
    )


def run_samples(*, preflight=False):
    sample_conversations = [
        {
            "messages": [
                {"role": "user", "content": "Giải thích ngắn gọn vì sao bầu trời có màu xanh."},
                {"role": "assistant", "content": ""},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Viết một lời chúc sinh nhật ấm áp bằng tiếng Việt."},
                {"role": "assistant", "content": ""},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "If a train travels 120 km in 2 hours, what is its average speed?"},
                {"role": "assistant", "content": ""},
            ]
        },
    ]
    sample_prompts = [
        tokenizer.render_for_completion(
            conversation, enable_thinking=False
        )
        for conversation in sample_conversations
    ]
    block_size = EngineConfig.block_size
    # All fixed prompts can be resident at once. Round each request independently.
    num_blocks = sum(
        (len(prompt) + args.sample_max_tokens + block_size - 1) // block_size
        for prompt in sample_prompts
    )
    model.eval()
    try:
        with LLMEngine(
            orig_model,
            tokenizer,
            EngineConfig(max_num_seqs=len(sample_prompts), num_kv_blocks=num_blocks),
        ) as engine:
            samples = engine.generate(
                sample_prompts,
                SamplingParams(
                    max_tokens=args.sample_max_tokens,
                    temperature=0.0,
                    ignore_eos=preflight,
                ),
            )
            if not preflight:
                for index, sample in enumerate(samples, 1):
                    completion = tokenizer.decode(sample.output_token_ids)
                    print0(f"Step {step:05d} | sample {index}: {completion}")
    finally:
        model.train()


def run_memory_preflight():
    # SFT always validates at the end, even when periodic validation is disabled.
    with check_cuda_memory(device, "validation loss", "Reduce --device-batch-size or --max-seq-len."):
        run_validation(1)
    if args.chatcore_every > 0:
        phase = "ChatCORE" if args.memory_check_only else "ChatCORE smoke batch per task"
        with check_cuda_memory(
            device, phase,
            "Reduce --chatcore-batch-size or adjust --inference-kv-cache-gib.",
        ):
            model.eval()
            try:
                with build_chatcore_engine() as engine:
                    for task in CHAT_TASKS:
                        limit = task.periodic_limit
                        if not args.memory_check_only:
                            limit = min(limit, args.chatcore_batch_size * ddp_world_size)
                        run_chat_eval(
                            task.name, model, tokenizer, engine,
                            batch_size=args.chatcore_batch_size,
                            max_problems=limit,
                            shuffle=True, seed=42,
                        )
            finally:
                model.train()
    if args.sample_every > 0 and master_process:
        with check_cuda_memory(
            device, "sampling",
            "Reduce --sample-max-tokens or disable sampling with --sample-every -1.",
        ):
            run_samples(preflight=True)
    if ddp:
        dist.barrier()
    print0("CUDA memory preflight passed", flush=True)


while True:
    last_step = (step == args.num_iterations)

    # Synchronize last_step across all ranks to avoid hangs in distributed training
    if ddp:
        last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        last_step = bool(last_step_tensor.item())

    # Validation loss
    if not args.memory_check_only and (last_step or (args.eval_every > 0 and step % args.eval_every == 0)):
        val_loss = run_validation(eval_steps)
        last_val_loss = val_loss
        print0(f"Step {step:05d} | val loss: {val_loss:.4f}")
        if val_loss < min_val_loss:
            min_val_loss = val_loss
        wandb_run.log({
            "step": step,
            "val/loss": val_loss,
            "system/gpu_memory_allocated_gib": get_current_memory() / (1024**3),
            "system/gpu_memory_peak_gib": get_max_memory() / (1024**3),
            "total_training_time": total_train_time,
        })

    # Save at the end and optionally at a periodic cadence. All ranks
    # participate because optimizer state is sharded by rank.
    should_save = last_step or (
        step > 0 and args.save_every > 0 and step % args.save_every == 0
    )
    if should_save and not args.memory_check_only:
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", f"step_{step:05d}")
        save_checkpoint(
            checkpoint_dir, step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_loss": last_val_loss,
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": args.total_batch_size,
                "loop_state": {
                    "min_val_loss": min_val_loss,
                    "smooth_loss": smooth_loss,
                    "total_train_time": total_train_time,
                },
            },
            tokenizer=tokenizer,
            rank=ddp_rank,
        )
        # Wait for all optimizer shards before removing older checkpoints.
        if ddp:
            dist.barrier()
        if master_process:
            prune_checkpoints(os.path.dirname(checkpoint_dir), args.max_checkpoints, step_directories=True)
        if ddp:
            dist.barrier()

    if device_type == "cuda" and step == 1 and (args.memory_check_only or not last_step):
        run_memory_preflight()
        if args.memory_check_only:
            wandb_run.finish()
            compute_cleanup()
            raise SystemExit(0)

    # ChatCORE metric
    if args.chatcore_every > 0 and (last_step or (step > 0 and step % args.chatcore_every == 0)):
        model.eval()
        reclaim_cuda_cache(device)
        with build_chatcore_engine() as engine:
            task_results = {}
            task_metrics = {}
            task_timings = {}
            for task in CHAT_TASKS:
                task_name = task.name
                limit = task.periodic_limit
                acc = run_chat_eval(
                    task_name,
                    model,
                    tokenizer,
                    engine,
                    batch_size=args.chatcore_batch_size,
                    max_problems=limit,
                    shuffle=True,
                    seed=42,
                )
                task_results[task_name] = acc
                task_metrics[task_name] = dict(engine.last_eval_metrics)
                task_timings[task_name] = dict(engine.last_eval_timing)
                print0(
                    f"Step {step:05d} | ChatCORE {task_name} "
                    f"(N={limit}): {100 * acc:.2f}%"
                )
                gc.collect()
                if device_type == "cuda":
                    torch.cuda.empty_cache()

        centered_scores = []
        for task_name, score in task_results.items():
            baseline = CHAT_TASKS_BY_NAME[task_name].random_baseline
            centered_scores.append((score - baseline) / (1.0 - baseline))
        chatcore = sum(centered_scores) / len(centered_scores)
        last_chatcore = chatcore
        last_chatcore_metrics = task_metrics

        print0(f"Step {step:05d} | ChatCORE: {chatcore:.4f}")
        all_metric_logs = {
            f"chatcore/{task_name}/{metric_name}": value
            for task_name, metrics in task_metrics.items()
            for metric_name, value in metrics.items()
        }
        timing_logs = {
            f"chatcore_timing/{task_name}/{metric_name}": value
            for task_name, metrics in task_timings.items()
            for metric_name, value in metrics.items()
        }
        wandb_run.log({
            "step": step,
            "chatcore": chatcore,
            **{f"chatcore/{task_name}": score for task_name, score in task_results.items()},
            **all_metric_logs,
            **timing_logs,
        })
        model.train()

    # Periodic qualitative samples. Only rank 0 generates, then all ranks wait
    # before entering checkpointing or the next distributed optimizer step.
    should_sample = (
        args.sample_every > 0
        and (last_step or (step > 0 and step % args.sample_every == 0))
    )
    if should_sample:
        if master_process:
            reclaim_cuda_cache(device)
            run_samples()
        if ddp:
            dist.barrier()

    if last_step:
        break

    # -------------------------------------------------------------------------
    # Single training step
    synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        loss = model(x, y, cu_seqlens=cu_seqlens, position_ids=position_ids)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        x, y, cu_seqlens, position_ids = unpack_batch(next(train_loader))

    lrm            = get_lr_multiplier(step)
    muon_momentum  = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = muon_momentum
    if scaler is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    model.zero_grad(set_to_none=True)

    synchronize()
    t1 = time.time()
    dt = t1 - t0
    step += 1
    # -------------------------------------------------------------------------

    smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * train_loss.item()
    debiased    = smooth_loss / (1 - ema_beta**step)
    pct_done    = 100 * step / args.num_iterations
    tok_per_sec = int(args.total_batch_size / dt)
    flops_per_sec = num_flops_per_token * args.total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_train_time += dt
    current_memory_gib = get_current_memory() / (1024**3)
    peak_memory_gib = get_max_memory() / (1024**3)
    print0(f"step {step:05d}/{args.num_iterations} ({pct_done:.1f}%) | loss: {debiased:.6f} | lrm: {lrm:.3f} | dt: {dt*1000:.1f}ms | tok/s: {tok_per_sec:,} | mfu: {mfu:.1f}% | memory: {current_memory_gib:.2f}/{peak_memory_gib:.2f} GiB | time: {total_train_time/60:.1f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "train/loss": debiased,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "system/gpu_memory_allocated_gib": current_memory_gib,
            "system/gpu_memory_peak_gib": peak_memory_gib,
            "total_training_time": total_train_time,
        })

    if step == 1:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif step % 5000 == 0:
        gc.collect()

# final stats
print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.1f} MiB")
print0(f"Total training time: {total_train_time/60:.1f}m")
print0(f"Min val loss: {min_val_loss:.4f}")

from nanollm.report import get_report

get_report().log(section="SFT", data=[
    user_config,
    {"num_iterations": step, "ddp_world_size": ddp_world_size},
    {
        "min_val_loss": min_val_loss,
        "final_val_loss": last_val_loss,
        "ChatCORE": last_chatcore,
        "ChatCORE task metrics": last_chatcore_metrics,
        "GPU memory allocated GiB": get_current_memory() / (1024**3),
        "GPU memory peak GiB": get_max_memory() / (1024**3),
    },
])

wandb_run.finish()
compute_cleanup()
