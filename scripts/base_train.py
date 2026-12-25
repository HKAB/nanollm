"""
Train model. From root directory of the project, run as:

python -m scripts.base_train --pretrained-model-path /path/to/model --dataset-root /path/to/dataset --run my_run_name

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train
"""

import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
# Persistent torch.compile cache — avoids recompiling on every restart
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "nanollm", "inductor"))
import argparse
import gc
import json
import math
import time
from dataclasses import asdict
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config
import torch.distributed as dist
import wandb

from nanollm.exp.inkling import ALL_METHODS
from nanollm.fp8 import Float8LinearConfig, convert_to_float8_training

inductor_config.fx_graph_cache = True  # persist compiled FX graphs to disk
# The fused Muon step is compiled independently even when --no-compile is used
# for the model. Ling's heterogeneous matrix shapes plus bounded MoE group
# chunks require 16 legitimate specializations, exceeding PyTorch's default 8.
# Keep compatibility with PyTorch versions using either configuration name.
if hasattr(dynamo_config, "recompile_limit"):
    dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, 32)
if hasattr(dynamo_config, "cache_size_limit"):
    dynamo_config.cache_size_limit = max(dynamo_config.cache_size_limit, 32)

from nanollm.checkpoint_manager import (
    add_checkpoint_retention_arg,
    build_model,
    load_checkpoint,
    load_optimizer_state,
    load_pretrained_hf,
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
    print_banner,
)
from nanollm.dataloader import (
    pretrain_loader,
    pretrain_loader_with_state,
)
from nanovllm import EngineConfig, LLMEngine, SamplingParams
from nanollm.report import get_report
from nanollm.flash_attention import HAS_FA3
from nanollm.inkling_init import initialize_from_inkling_mini, inkling_mini_student_config
from nanollm.models.inkling import InklingConfig, InklingModel
from nanollm.loss_eval import evaluate_loss
from nanollm.models.qwen import Linear, Qwen3_5Model
from nanollm.profiler import CudaModuleProfiler, CudaModuleRanges
from nanollm.training_perf import TrainingPerfRecorder
from nanollm.tokenizer import get_tokenizer
from nanollm.cuda_memory import reclaim_cuda_cache
from scripts.base_eval import evaluate_core

print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
parser.add_argument("--wandb-only-metrics", action="store_true", help="send routine training and validation metrics to W&B, sample training every 10 updates, and disable CUDA phase timers")
parser.add_argument("--wandb-project", type=str, default="nanollm", help="wandb project name")
parser.add_argument("--wandb-entity", type=str, default=None, help="wandb entity/team name (leave blank for personal account)")
parser.add_argument("--wandb-id", type=str, default=None, help="wandb run ID — pass the previous run ID with --resume-from-step to continue the same dashboard run")
parser.add_argument("--wandb-tags", type=str, default=None, help="comma-separated tags, e.g. '0.8B,pretrain,fp8'")
parser.add_argument("--wandb-notes", type=str, default=None, help="free-text notes attached to this wandb run")
parser.add_argument("--wandb-watch", action="store_true", help="log gradient/weight histograms via wandb.watch() — adds overhead, use for debugging")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU and torchao)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
    # (window pattern not used for Qwen3.5)
# Training horizon (manual for continued pretraining)
parser.add_argument("--num-iterations", type=int, default=2000, help="number of optimization steps (manual)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. reduce to 16,8,4,... if OOM.")
parser.add_argument("--total-batch-size", type=int, default=131072, help="total batch size in tokens (manual)")
parser.add_argument("--embedding-lr", type=float, default=0.03, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.003, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.10, help="weight decay for matrix params")
parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"], help="optimizer for matrix params: muon (default) or adamw (for debugging)")
parser.add_argument("--optimizer-state-offload", action="store_true", help="store single-GPU optimizer states in pinned CPU memory and stage one group at a time")
parser.add_argument("--matrix-lr", type=float, default=0.005, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.05, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=100, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.2, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.1, help="final LR as fraction of initial LR")
parser.add_argument("--gradient-checkpointing", action="store_true", help="recompute activations during backward to save memory (allows larger --device-batch-size)")
parser.add_argument(
    "--gradient-checkpointing-interval", type=int, default=1,
    help="with --gradient-checkpointing, 1 checkpoints every block (default); "
         "larger values checkpoint every Nth transformer block for Qwen/Qwen-Ma "
         "or every Nth MoE block for Ling/LingMa",
)
parser.add_argument("--moe-bias-update-rate", type=float, default=1e-3, help="loss-free MoE expert-bias update rate (Ling default: 1e-3; 0 disables)")
parser.add_argument("--inkling-checkpoint-count", type=int, default=1, help="checkpoint the first N layer visits in each gradient checkpointing interval")
parser.add_argument("--inkling-sdpa", action="store_true", help="use fused CUDA efficient attention with trainable Inkling bias and sinks")
parser.add_argument("--moe-backend", type=str, default="auto", choices=["auto", "torch", "transformer_engine", "grouped_mm"], help="Routed-expert backend (Transformer Engine for Ling, grouped_mm for Inkling)")
parser.add_argument("--linear-cross-entropy-backend", type=str, default="auto", choices=["auto", "torch", "liger"], help="Qwen and Ling training loss backend (auto uses Liger on CUDA when installed, otherwise PyTorch)")
parser.add_argument("--timing-every", type=int, default=0, help="print lightweight CUDA phase/component timings every N training steps (0 disables)")
parser.add_argument("--profile-module", action="append", default=[], metavar="LABEL=GLOB", help="aggregate first-microbatch CUDA forward time by module name glob or type:ClassGlob; repeatable")
parser.add_argument("--perf", action="store_true", help="write per-rank performance metrics under the model checkpoint directory")
parser.add_argument("--profile-start-step", type=int, help="first zero-based optimizer step to capture with Nsight Systems")
parser.add_argument("--profile-steps", type=int, default=5, help="number of consecutive steps to capture with --profile-start-step")
parser.add_argument("--no-compile", action="store_true", help="disable torch.compile (useful for debugging or unsupported hardware)")
parser.add_argument("--logit-softcap", type=float, default=0.0, help="tanh softcap applied before cross-entropy loss (0 uses the model default)")
parser.add_argument("--stage-from-tag", help="load weights, optimizer and step from another base tag, starting a new dataset and validation history")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val loss every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
parser.add_argument(
    "--pretrained-model-path",
    type=str,
    help="path or HF repo id of pretrained model/tokenizer",
)
parser.add_argument(
    "--inkling", action="store_true", help="train an Inkling MoE model",
)
parser.add_argument("--inkling-experiment", choices=tuple(ALL_METHODS))
parser.add_argument("--inkling-experiment-dir", help="Prepared students and validation curves for the Inkling sweep")
parser.add_argument("--inkling-config", help="JSON overrides for InklingConfig")
parser.add_argument("--inkling-teacher-path", help="local Inkling-2-Mini-Base snapshot for sensitivity initialization")
parser.add_argument("--inkling-init-weights", help="prepared student safetensors to load instead of recalibrating Base")
parser.add_argument("--inkling-tokenizer", help="Inkling tokenizer directory or HF repository")
parser.add_argument(
    "--gemma-tokenizer-path", "--gemma-model-path",
    help="Gemma 4 tokenizer directory or HF repo ID. Enables Qwen-Ma or LingMa.",
)
parser.add_argument("--dataset-root", type=str, required=True, help="root of merged flat shards (output of pretokenize_and_merge.py)")
add_checkpoint_retention_arg(parser)
args = parser.parse_args()
if args.stage_from_tag is not None:
    if args.inkling or not args.stage_from_tag or not args.model_tag or args.resume_from_step < 0:
        parser.error("--stage-from-tag requires a non-Inkling run with --model-tag and --resume-from-step")
    if args.resume_from_step >= args.num_iterations:
        parser.error("the stage must end after --resume-from-step")
if args.inkling_init_weights and (not args.inkling_teacher_path or args.inkling_experiment):
    parser.error("--inkling-init-weights requires --inkling-teacher-path outside experiment sweeps")
if args.inkling_experiment or args.inkling_experiment_dir:
    if not (args.inkling and args.inkling_experiment and args.inkling_experiment_dir
            and args.inkling_teacher_path and not args.inkling_config and args.resume_from_step < 0):
        parser.error("Inkling sweeps require a fresh run with the Base teacher, experiment ID and directory")
    from nanollm.exp.inkling import initialize_student, record_validation, student_config, validation_loss
if args.inkling:
    if args.moe_backend == "transformer_engine":
        parser.error("Inkling uses --moe-backend grouped_mm for grouped CUDA expert dispatch")
    if args.pretrained_model_path or args.gemma_tokenizer_path:
        parser.error("--inkling uses --inkling-tokenizer or --inkling-teacher-path")
    if args.resume_from_step < 0 and not (args.inkling_tokenizer or args.inkling_teacher_path):
        parser.error("a new Inkling run requires --inkling-tokenizer or --inkling-teacher-path")
    if args.inkling_tokenizer and args.inkling_teacher_path:
        parser.error("teacher initialization uses the tokenizer in the snapshot")
    if args.resume_from_step >= 0 and (args.inkling_config or args.inkling_tokenizer or args.inkling_teacher_path):
        parser.error("Inkling resume uses the checkpoint configuration and tokenizer")
elif not args.pretrained_model_path or args.inkling_config or args.inkling_tokenizer or args.inkling_teacher_path:
    parser.error("standard pretraining requires --pretrained-model-path and Inkling options require --inkling")
if args.moe_backend == "grouped_mm" and not args.inkling:
    parser.error("--moe-backend grouped_mm requires --inkling")
if args.gradient_checkpointing_interval < 1:
    parser.error("--gradient-checkpointing-interval must be at least 1")
if args.gradient_checkpointing_interval != 1 and not args.gradient_checkpointing:
    parser.error("--gradient-checkpointing-interval requires --gradient-checkpointing")
if not 1 <= args.inkling_checkpoint_count <= args.gradient_checkpointing_interval:
    parser.error("--inkling-checkpoint-count must be between 1 and the checkpointing interval")
if args.inkling_checkpoint_count != 1 and not (args.inkling and args.gradient_checkpointing):
    parser.error("--inkling-checkpoint-count requires Inkling with gradient checkpointing")
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
perf_enabled = args.perf or args.profile_start_step is not None
if args.profile_start_step is not None:
    if device_type != "cuda":
        parser.error("--profile-start-step requires CUDA")
    if args.profile_start_step < 0 or args.profile_steps < 1:
        parser.error("--profile-start-step must be non-negative and --profile-steps must be positive")
    if os.environ.get("LOCAL_WORLD_SIZE", "1") != os.environ.get("WORLD_SIZE", "1"):
        parser.error("Nsight capture supports single-node launches")
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_current_memory = torch.cuda.memory_allocated if device_type == "cuda" else lambda: 0
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
if use_dummy_wandb:
    wandb_run = DummyWandb()
else:
    tags = [t.strip() for t in args.wandb_tags.split(",")] if args.wandb_tags else None
    wandb_run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_id,
        name=args.run,
        config=user_config,
        tags=tags,
        notes=args.wandb_notes,
        resume="allow",  # safe no-op when id=None; resumes the run when id is provided
    )
    # Use "step" as the primary x-axis for every metric panel
    wandb.define_metric("step")
    wandb.define_metric("*", step_metric="step")

# Flash Attention status
from nanollm.flash_attention import USE_FA3

using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3 (Hopper GPU detected), efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")

    print0("!" * 80)

# -----------------------------------------------------------------------------
# Initialize the Model

base_dir = get_base_dir()
default_tag = "pretrained_0.8B"
if args.inkling:
    default_tag = "inkling_moe_mini" if args.inkling_teacher_path else "inkling_moe"
output_dirname = args.model_tag or default_tag
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resume_dir = checkpoint_dir
if args.stage_from_tag:
    resume_dir = os.path.join(base_dir, "base_checkpoints", args.stage_from_tag)
    if os.path.realpath(resume_dir) == os.path.realpath(checkpoint_dir):
        parser.error("--stage-from-tag must differ from the output tag")
    print0(f"Starting new dataset from {resume_dir}, saving to {checkpoint_dir}")
resuming = args.resume_from_step != -1
if args.inkling and resuming:
    model, tokenizer, meta_data = build_model(checkpoint_dir, args.resume_from_step, device, "train")
    if not isinstance(model, InklingModel):
        parser.error("--inkling requires an Inkling MoE checkpoint")
    if args.max_seq_len > model.config.context_length:
        parser.error("--max-seq-len exceeds the Inkling checkpoint context length")
    optimizer_data = load_optimizer_state(
        "base", "cpu" if args.optimizer_state_offload else device, ddp_rank,
        model_tag=output_dirname, step=args.resume_from_step,
    )
    if optimizer_data is None:
        raise FileNotFoundError(f"Missing optimizer shard for Inkling resume in {checkpoint_dir}")
    meta_data_loaded = meta_data
elif args.inkling:
    overrides = {}
    if args.inkling_config:
        with open(args.inkling_config, encoding="utf-8") as handle:
            overrides = json.load(handle)
    overrides.setdefault("context_length", args.max_seq_len)
    if args.inkling_experiment:
        config = student_config(args.inkling_experiment, args.max_seq_len)
    elif args.inkling_teacher_path:
        config = inkling_mini_student_config(overrides)
    else:
        config = InklingConfig(**overrides)
    if args.max_seq_len > config.context_length:
        parser.error("--max-seq-len exceeds the configured Inkling context length")
    tokenizer = get_tokenizer(args.inkling_teacher_path or args.inkling_tokenizer, config.architectures)
    if max(tokenizer.tokenizer.get_vocab().values()) >= config.vocab_size:
        parser.error("the tokenizer has token IDs outside the configured Inkling vocabulary")
    with torch.device("meta"):
        model = InklingModel(config)
    if args.inkling_experiment:
        model.to_empty(device=device)
        initialize_student(model, args.inkling_experiment, args.inkling_experiment_dir, args.inkling_teacher_path)
    elif args.inkling_teacher_path:
        initialize_from_inkling_mini(
            model, args.inkling_teacher_path, dataset_root=args.dataset_root,
            device=device, weights=args.inkling_init_weights,
        )
    else:
        model.to_empty(device=device)
        model.init_weights()
    meta_data_loaded = {"model_config": asdict(config)}
else:
    print0(f"Loading pretrained model from: {args.pretrained_model_path}")
    model, tokenizer, meta_data_loaded = load_pretrained_hf(
        args.pretrained_model_path,
        device,
        phase="train",
        moe_backend=args.moe_backend,
        gemma_tokenizer_path=args.gemma_tokenizer_path,
    )
if args.inkling:
    print0(f"Inkling MoE backend: {model.set_moe_backend(args.moe_backend)}")
model_config_kwargs = meta_data_loaded["model_config"]
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")

# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# If we are resuming, overwrite the model parameters with those of the checkpoint
if resuming and not args.inkling:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(
        resume_dir,
        args.resume_from_step,
        device,
        load_optimizer=True,
        rank=ddp_rank,
        optimizer_device="cpu" if args.optimizer_state_offload else device,
    )
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy

if args.inkling_sdpa:
    if not args.inkling:
        parser.error("--inkling-sdpa requires --inkling")
    for block in model.transformer.h:
        block.attn.use_sdpa = True
    print0("Inkling SDPA attention enabled")

# Gradient checkpointing (must be set before torch.compile)
if args.gradient_checkpointing:
    model.enable_gradient_checkpointing()
    set_checkpoint_interval = getattr(
        model, "set_gradient_checkpointing_interval", None
    )
    if set_checkpoint_interval is not None:
        set_checkpoint_interval(args.gradient_checkpointing_interval)
    elif args.gradient_checkpointing_interval != 1:
        raise ValueError(
            f"{type(model).__name__} does not support partial gradient checkpointing"
        )
    if args.inkling:
        model.gradient_checkpointing_count = args.inkling_checkpoint_count
        print0(f"Checkpointing {args.inkling_checkpoint_count} of every {args.gradient_checkpointing_interval} Inkling layer visits")
    elif args.gradient_checkpointing_interval == 1:
        print0("✓ Gradient checkpointing enabled for every block")
    else:
        print0(
            "✓ Gradient checkpointing enabled for every "
            f"{args.gradient_checkpointing_interval}th block"
        )

# Logit softcap
if args.logit_softcap > 0:
    model.logit_softcap = args.logit_softcap
    print0(f"✓ Logit softcap enabled: {args.logit_softcap}")

# Fused linear + cross entropy avoids materializing full training logits. Other
# models retain their existing PyTorch loss unless Liger is explicitly requested.
set_linear_cross_entropy_backend = getattr(
    model, "set_linear_cross_entropy_backend", None
)
if set_linear_cross_entropy_backend is not None:
    set_linear_cross_entropy_backend(
        args.linear_cross_entropy_backend,
        softcap=args.logit_softcap,
    )
    if args.inkling:
        model_config_kwargs["logit_softcap"] = model.logit_softcap
elif args.linear_cross_entropy_backend == "liger":
    raise ValueError(
        f"{type(model).__name__} does not support the Liger linear cross entropy backend"
    )

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        uses_fused_loss = getattr(model, "linear_cross_entropy_backend", None) == "liger"

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            # The fused loss projects with the head weight directly.
            if uses_fused_loss and fqn == "lm_head":
                return False
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
if args.no_compile:
    print0("torch.compile disabled (--no-compile flag set)")
else:
    model = torch.compile(model, dynamic=False) # the inputs to model will never change shape so dynamic=False is safe
if args.wandb_watch and not use_dummy_wandb:
    wandb.watch(orig_model, log="gradients", log_freq=100, log_graph=False)
    print0("✓ wandb.watch() enabled: gradient histograms will be logged every 100 steps")

# -----------------------------------------------------------------------------
# Manual training setup for continued pretraining (no scaling-law auto-tuning)

# Get parameter counts for logging
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
# estimate_flops returns TOTAL FLOPs for a (global_batch_size x seq_len) batch,
# so divide by the token count to get true per-token FLOPs (used for MFU / FLOP logging).
_flops_global_batch = args.device_batch_size * ddp_world_size
num_flops_per_token = model.estimate_flops(_flops_global_batch, args.max_seq_len) / (_flops_global_batch * args.max_seq_len)
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# Manually configured batch size / LR / WD
if args.total_batch_size <= 0:
    raise ValueError("--total-batch-size must be > 0")
total_batch_size = args.total_batch_size
batch_lr_scale = 1.0  # manual mode: no implicit LR scaling
weight_decay_scaled = args.weight_decay  # manual mode: no implicit WD scaling

print0("Using manual training config (continued pretraining mode, scaling laws disabled).")
print0(f"Configured total batch size: {total_batch_size:,} tokens")
print0(f"Configured LRs: embedding={args.embedding_lr}, unembedding={args.unembedding_lr}, matrix={args.matrix_lr}, scalar={args.scalar_lr}")
print0(f"Configured weight decay: {weight_decay_scaled}")

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

if args.num_iterations <= 0:
    raise ValueError("--num-iterations must be > 0 in manual training mode")
num_iterations = args.num_iterations
print0(f"Using manually configured number of iterations: {num_iterations:,}")

total_tokens = total_batch_size * num_iterations
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# Learning rate schedule (linear warmup, constant, linear warmdown)
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
    use_muon=(args.optimizer == "muon"),
    state_offload=args.optimizer_state_offload,
)
print0(f"Optimizer: {args.optimizer} for matrix params")

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

if not hasattr(optimizer, "initialize_state"):
    if args.optimizer_state_offload:
        raise ValueError("The selected optimizer does not support CPU state offload")
else:
    optimizer_state_bytes = optimizer.initialize_state()
    optimizer_state_device = "pinned CPU" if args.optimizer_state_offload else device
    print0(
        "Optimizer state initialized eagerly: "
        f"{optimizer_state_bytes / 1024**3:.2f} GiB on {optimizer_state_device}"
    )

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None if not resuming or args.stage_from_tag else meta_data["dataloader_state_dict"]

print0(f"Pretokenized dataset root: {args.dataset_root}")
trace_range = nullcontext

train_loader = pretrain_loader_with_state(
    args.device_batch_size, args.max_seq_len, split="train",
    dataset_root=args.dataset_root, device=device,
    resume_state_dict=dataloader_resume_state_dict,
    trace_range=lambda name: trace_range(name),
)
build_val_loader = lambda: pretrain_loader(
    args.device_batch_size, args.max_seq_len, split="val",
    dataset_root=args.dataset_root, device=device,
)
x, y, prefetched_state = next(train_loader)
dataloader_state_dict = dataloader_resume_state_dict

# -----------------------------------------------------------------------------
# Training loop

def record_cuda_event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_loss = None # will be set if eval_every > 0
    min_val_loss = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_loss = None if args.stage_from_tag else meta_data["val_loss"]
    min_val_loss = float("inf") if args.stage_from_tag else loop_state["min_val_loss"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

profile_start = args.profile_start_step
profile_stop = None
if profile_start is not None:
    profile_stop = profile_start + args.profile_steps
    if not step <= profile_start < profile_stop <= num_iterations:
        parser.error(f"capture must fit in optimizer steps [{step}, {num_iterations})")

perf = None
if perf_enabled:
    perf_dir = os.path.join(checkpoint_dir, "perf", f"step-{step:06d}")
    try:
        perf = TrainingPerfRecorder(
            perf_dir,
            rank=ddp_rank,
            cuda_device=device if device_type == "cuda" else None,
            metadata={
                "world_size": ddp_world_size,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device) if device_type == "cuda" else device_type,
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "precision": str(COMPUTE_DTYPE),
                "model_config": model_config_kwargs,
                "grad_accum_steps": grad_accum_steps,
                "total_batch_size": total_batch_size,
                "start_step": step,
                "end_step": num_iterations,
                "profile_stop_step": profile_stop,
                "config": user_config,
            },
        )
    except FileExistsError:
        parser.error(f"performance metrics already exist in {perf_dir}. Move that directory or use a different --model-tag.")
    print0(f"Performance metrics will be written to {perf_dir}", flush=True)
perf_phase = perf.phase if perf else nullcontext
perf_oom = perf.watch_oom if perf and device_type == "cuda" else lambda *_: nullcontext()
if perf and device_type == "cuda":
    get_max_memory = perf.run_peak_allocated


eval_steps = args.eval_tokens // world_tokens_per_fwdbwd


def run_validation(steps):
    model.eval()
    try:
        # Inkling validation uses a distinct loss reduction and can reuse eager
        # weights without compiling a second large graph at step zero.
        eval_model = orig_model if isinstance(orig_model, InklingModel) else model
        with disable_fp8(eval_model):
            if args.inkling_experiment:
                bpt, count, fingerprint = validation_loss(eval_model, build_val_loader(), steps)
                if master_process:
                    timed_tokens = max(0, step - 11) * total_batch_size
                    throughput = timed_tokens / total_training_time if total_training_time else None
                    record_validation(args.inkling_experiment_dir, args.inkling_experiment, step,
                                      step * total_batch_size, bpt, count, fingerprint,
                                      throughput, get_max_memory() / 1024**3)
                return bpt
            return evaluate_loss(eval_model, build_val_loader(), steps)
    finally:
        model.train()


def run_samples():
    prompts = [
        "Một cây làm chẳng nên non,",
        "Thấy Tấm bắt được một giỏ đầy, Cám bảo chị:",
        "Trăm năm trong cõi người ta,",
        "Cacbon có 2 hóa trị là",
        "Vừa gà vừa chó bó lại cho tròn 36 con 100 chân chẵn. Hỏi có bao nhiêu con gà, bao nhiêu con chó?"
    ]
    tokenized_prompts = [tokenizer(prompt) for prompt in prompts]
    sample_max_tokens = 16
    sample_block_size = EngineConfig.block_size
    # Prompts run sequentially: reserve only the longest sequence's cache,
    # rather than budgeting against the entire GPU alongside training state.
    sample_num_blocks = (
        max(map(len, tokenized_prompts)) + sample_max_tokens + sample_block_size - 1
    ) // sample_block_size
    model.eval()
    try:
        if isinstance(orig_model, InklingModel):
            with disable_fp8(orig_model), torch.inference_mode():
                for prompt in tokenized_prompts:
                    tokens = list(prompt)
                    if not tokens:
                        tokens.append(tokenizer.get_bos_token_id())
                    remaining = orig_model.config.context_length - len(tokens)
                    for _ in range(min(sample_max_tokens, remaining)):
                        idx = torch.tensor([tokens], device=device)
                        token = orig_model(idx, logit_positions=-1).argmax(-1).item()
                        tokens.append(token)
                        if token in tokenizer.get_eos_token_ids():
                            break
                    print0(tokenizer.decode(tokens))
            return
        with disable_fp8(orig_model), LLMEngine(
            orig_model, tokenizer, EngineConfig(
                max_num_seqs=1,
                block_size=sample_block_size,
                num_kv_blocks=sample_num_blocks,
            ),
        ) as engine:  # use orig_model to avoid recompilation
            for tokens in tokenized_prompts:
                sample = engine.generate(
                    tokens,
                    SamplingParams(
                        max_tokens=sample_max_tokens, temperature=0,
                    ),
                )[0]
                print0(tokenizer.decode(
                    sample.prompt_token_ids + sample.output_token_ids
                ))
    finally:
        model.train()


# Go!
module_ranges = None
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step
    captured = profile_start is not None and profile_start <= step < profile_stop
    if captured and step == profile_start:
        if master_process:
            torch.cuda.nvtx.range_push("nanollm_capture")
        # Start collection before any rank enters the first marked step.
        if ddp:
            dist.barrier()
        trace_range = torch.cuda.nvtx.range
        if isinstance(orig_model, Qwen3_5Model):
            orig_model.trace_fused_loss = True
        if args.no_compile and hasattr(orig_model, "profiling_modules"):
            module_ranges = CudaModuleRanges(orig_model.profiling_modules())
    if captured:
        torch.cuda.nvtx.range_push(f"train/step {step} rank {ddp_rank}")
    if perf:
        perf.begin_step(step, captured=captured)

    # once in a while: evaluate the val loss (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0 or (args.stage_from_tag and step == args.resume_from_step)):
        with perf_phase("validation"), trace_range("validation"):
            val_loss = run_validation(eval_steps)
            if not args.wandb_only_metrics:
                print0(f"Step {step:05d} | Validation loss: {val_loss:.6f}")
            if val_loss < min_val_loss:
                min_val_loss = val_loss
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "val/loss": val_loss,
                **({"val/perplexity": 2 ** val_loss} if args.inkling_experiment else {}),
                "system/gpu_memory_allocated_gib": get_current_memory() / (1024**3),
                "system/gpu_memory_peak_gib": get_max_memory() / (1024**3),
            })

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    should_save = last_step or (
        step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0
    )
    if should_save:
        with perf_phase("checkpoint"), trace_range("checkpoint"):
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(), # model parameters
                optimizer.state_dict(), # optimizer state
                { # metadata saved as json
                    "step": step,
                    "val_loss": val_loss, # loss at last step
                    "model_config": model_config_kwargs,
                    "user_config": user_config, # inputs to the training script
                    "device_batch_size": args.device_batch_size,
                    "max_seq_len": args.max_seq_len,
                    "total_batch_size": total_batch_size,
                    "dataloader_state_dict": dataloader_state_dict,
                    "loop_state": { # all loop state (other than step) so that we can resume training
                        "min_val_loss": min_val_loss,
                        "smooth_train_loss": smooth_train_loss,
                        "total_training_time": total_training_time,
                    },
                },
                tokenizer=tokenizer,
                rank=ddp_rank,
            )
            # Wait for all optimizer shards before removing older checkpoints.
            if ddp:
                dist.barrier()
            if master_process:
                prune_checkpoints(checkpoint_dir, args.max_checkpoints)
            if ddp:
                dist.barrier()

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        with perf_phase("core_eval"), trace_range("core_eval"):
            reclaim_cuda_cache(device)
            model.eval()
            with disable_fp8(orig_model):
                results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
            print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
            raw_core_logs = {
                f"core/{task_name}/accuracy": value
                for task_name, value in results["results"].items()
            }
            centered_core_logs = {
                f"core/{task_name}/centered": value
                for task_name, value in results["centered_results"].items()
            }
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "core_metric": results["core_metric"],
                **raw_core_logs,
                **centered_core_logs,
            })
            model.train()

    # Qualitative samples use the eager model and run after scheduled checkpoints.
    should_sample = args.sample_every > 0 and (
        last_step or (step > 0 and step % args.sample_every == 0)
    )
    if should_sample:
        with perf_phase("sampling"), trace_range("sampling"):
            if master_process:
                reclaim_cuda_cache(device)
                run_samples()
            if ddp:
                dist.barrier()

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        if perf:
            perf.end_step(tokens=0, update_ms=None)
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    with perf_oom("pre_update_sync"), trace_range("train/pre_update_sync"):
        synchronize()
    if perf:
        perf.before_update()
    t0 = time.perf_counter()
    timing_enabled = (
        device_type == "cuda"
        and not args.wandb_only_metrics
        and args.timing_every > 0
        and step % args.timing_every == 0
    )
    timing_events = {
        "forward": [], "backward": [], "data": [],
        "grad_clip": [], "optimizer": [],
    }
    component_timer = None
    for micro_step in range(grad_accum_steps):
        if timing_enabled and micro_step == 0 and args.profile_module:
            component_timer = CudaModuleProfiler(orig_model, args.profile_module)
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("forward", micro_step), trace_range("train/forward"):
            loss = model(x, y)
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["forward"].append((phase_start, phase_end))
        if component_timer is not None:
            component_timer.close()
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("backward", micro_step), trace_range("train/backward"):
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["backward"].append((phase_start, phase_end))
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("next_batch", micro_step), trace_range("train/next_batch"):
            # The loader resumes after the saved row group. Save the consumed
            # batch, so a prefetch at a group boundary never skips the next group.
            dataloader_state_dict = prefetched_state
            x, y, prefetched_state = next(train_loader)
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["data"].append((phase_start, phase_end))
    # step the optimizer
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("grad_clip"), trace_range("train/grad_clip"):
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["grad_clip"].append((phase_start, phase_end))
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("optimizer"), trace_range("train/optimizer"):
            scaler.step(optimizer)
            scaler.update()
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["optimizer"].append((phase_start, phase_end))
    else:
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("grad_clip"), trace_range("train/grad_clip"):
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["grad_clip"].append((phase_start, phase_end))
        phase_start = record_cuda_event() if timing_enabled else None
        with perf_oom("optimizer"), trace_range("train/optimizer"):
            optimizer.step()
        if timing_enabled:
            phase_end = record_cuda_event()
            timing_events["optimizer"].append((phase_start, phase_end))
    moe_load_imbalance = None
    if args.moe_bias_update_rate > 0 and hasattr(orig_model, "update_moe_expert_bias"):
        moe_load_imbalance = orig_model.update_moe_expert_bias(args.moe_bias_update_rate)
    model.zero_grad(set_to_none=True)
    with perf_oom("loss_readback_and_sync"), trace_range("train/loss_readback_and_sync"):
        train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
        synchronize()
    t1 = time.perf_counter()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = num_iterations - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    epoch = f"ep{dataloader_state_dict['epoch']} pq{dataloader_state_dict['pq_idx']} rg{dataloader_state_dict['rg_idx']}"
    current_memory_gib = get_current_memory() / (1024**3)
    peak_memory_gib = get_max_memory() / (1024**3)
    if not args.wandb_only_metrics:
        print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f}% | memory: {current_memory_gib:.2f}/{peak_memory_gib:.2f} GiB | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    if timing_enabled:
        phase_ms = {
            category: sum(start.elapsed_time(end) for start, end in pairs)
            for category, pairs in timing_events.items()
        }
        accounted_ms = sum(phase_ms.values())
        other_ms = max(0.0, dt * 1000 - accounted_ms)
        print0(
            "timing | "
            + " | ".join(
                f"{name}: {milliseconds:.1f}ms ({100 * milliseconds / (dt * 1000):.1f}%)"
                for name, milliseconds in phase_ms.items()
            )
            + f" | other/CPU: {other_ms:.1f}ms ({100 * other_ms / (dt * 1000):.1f}%)"
        )
        if component_timer is not None:
            component_ms = component_timer.elapsed_ms()
            first_forward_ms = timing_events["forward"][0][0].elapsed_time(
                timing_events["forward"][0][1]
            )
            component_total_ms = sum(component_ms.values())
            component_ms["other_forward"] = max(0.0, first_forward_ms - component_total_ms)
            print0(
                f"timing first microbatch forward ({first_forward_ms:.1f}ms) | "
                + " | ".join(
                    f"{name}: {milliseconds:.1f}ms ({100 * milliseconds / first_forward_ms:.1f}%)"
                    for name, milliseconds in component_ms.items()
                )
            )
    wandb_interval = 10 if args.wandb_only_metrics else 100
    if step % wandb_interval == 0 or (args.wandb_only_metrics and step + 1 == num_iterations):
        lr_log = {f"train/lr_{g['kind']}": g["lr"] for g in optimizer.param_groups}
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/grad_norm": grad_norm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": epoch,
            "system/gpu_memory_allocated_gib": current_memory_gib,
            "system/gpu_memory_peak_gib": peak_memory_gib,
            **lr_log,
        }
        if moe_load_imbalance is not None:
            log_data["train/moe_max_relative_load_imbalance"] = moe_load_imbalance
        wandb_run.log(log_data)

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

    if perf:
        perf.end_step(tokens=total_batch_size, update_ms=dt * 1000)
    if captured:
        torch.cuda.nvtx.range_pop()
        if step == profile_stop:
            trace_range = nullcontext
            if isinstance(orig_model, Qwen3_5Model):
                orig_model.trace_fused_loss = False
            if module_ranges:
                module_ranges.close()
            # Keep collection open until the last marked step has finished on all ranks.
            if ddp:
                dist.barrier()
            if master_process:
                torch.cuda.nvtx.range_pop()

if perf:
    perf.close()

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_loss is not None:
    print0(f"Minimum validation loss: {min_val_loss:.6f}")

# Log to report
get_report().log(section="Base model training", data=[
    user_config, # CLI args
    { # stats about the training setup
        "Number of parameters": num_params,
        "Number of FLOPs per token": f"{num_flops_per_token:e}",
        "Configured number of iterations": num_iterations,
        "Number of training tokens": total_tokens,
        "DDP world size": ddp_world_size,
        "warmup_steps": args.warmup_steps,
        "warmdown_ratio": args.warmdown_ratio,
        "final_lr_frac": args.final_lr_frac,
    },
    { # stats about training outcomes
        "Minimum validation loss": min_val_loss if val_loss is not None else None,
        "Final validation loss": val_loss,
        "CORE metric estimate": results.get("core_metric", None),
        "CORE task accuracies": results.get("results", {}),
        "CORE centered task scores": results.get("centered_results", {}),
        "MFU %": f"{mfu:.2f}%",
        "Total training flops": f"{flops_so_far:e}",
        "Total training time": f"{total_training_time/60:.2f}m",
        "Peak memory usage": f"{get_max_memory() / 1024 / 1024:.2f}MiB",
        "Current allocated memory": f"{get_current_memory() / 1024 / 1024:.2f}MiB",
    }
])

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
