"""On-policy distillation with local reverse KL or remote Gemma vLLM scores."""

import argparse
import json
import math
import subprocess
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from nanollm.checkpoint_manager import (
    add_checkpoint_retention_arg,
    load_model,
    load_pretrained_hf,
    prune_checkpoints,
    save_checkpoint,
)
from nanollm.common import (
    COMPUTE_DTYPE,
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_dist_info,
    get_peak_flops,
    print0,
)
from nanollm.opd_vllm import (
    TurnStops,
    VLLMTeacher,
    sparse_jsd,
    student_prompt,
    teacher_prompt,
)
from nanollm.reverse_kl import linear_reverse_kl, resolve_reverse_kl_backend
from nanovllm import EngineConfig, LLMEngine, OutputSpec, SamplingParams


def parse_model_kwargs(value):
    try:
        kwargs = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"Expected a JSON object: {error.msg}") from error
    if not isinstance(kwargs, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return kwargs


def add_model_args(parser, prefix=""):
    parser.add_argument(f"--{prefix}model-source", choices=("base", "sft", "rl", "opd"))
    parser.add_argument(f"--{prefix}model-tag")
    parser.add_argument(f"--{prefix}model-step", type=int)
    parser.add_argument(f"--{prefix}hf-model", help="Hugging Face repo ID or local snapshot")
    parser.add_argument(f"--{prefix}model-kwargs", type=parse_model_kwargs, default={},
                        help="JSON object of keyword arguments for the model loader")


def model_args(args, prefix=""):
    return [getattr(args, prefix + name) for name in ("model_source", "model_tag", "model_step", "hf_model")]


def load_native_model(source, tag, step, hf_model, device, **kwargs):
    if not hf_model:
        return load_model(source or "sft", device, phase="eval", model_tag=tag, step=step, **kwargs)

    model_dir = Path(hf_model).expanduser()
    if not model_dir.is_dir():
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            hf_model, allow_patterns=["config.json", "tokenizer.json", "*.safetensors"],
        )
    return load_pretrained_hf(model_dir, device, phase="eval", **kwargs)


def load_teacher(args, device):
    if args.teacher_hf_backend == "transformers":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.teacher_hf_model).backend_tokenizer
        kwargs = args.teacher_model_kwargs.copy()
        kwargs.setdefault("dtype", COMPUTE_DTYPE if device.type == "cuda" else torch.float32)
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher_hf_model, **kwargs).to(device)
        return teacher, tokenizer

    teacher, tokenizer, _ = load_native_model(*model_args(args, "teacher_"), device, **args.teacher_model_kwargs)
    return teacher, tokenizer.tokenizer


def exact_teacher_head(teacher, backend):
    if backend == "native":
        return teacher.lm_head, teacher.logit_softcap
    # These text forwards apply a plain linear head and optional final softcap.
    supported = {"gemma4", "gemma4_text", "llama", "qwen2", "qwen3"}
    head = teacher.get_output_embeddings()
    if (teacher.config.model_type not in supported or teacher.base_model is teacher
            or type(head) is not torch.nn.Linear):
        raise ValueError(f"Exact reverse KL does not support the output head of {type(teacher).__name__}")
    return head, getattr(teacher.config.get_text_config(), "final_logit_softcapping", None) or 0.0


def exact_teacher_hidden(teacher, backend, inputs):
    if backend == "transformers":
        return teacher.base_model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state
    return teacher(inputs, hidden_states_only=True)


def render_prompt(tokenizer, prompt, prompt_format, max_seq_len):
    if prompt_format == "raw":
        return tokenizer.encode(prompt, prepend=tokenizer.get_bos_token_id())
    conversation = {"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": ""},
    ]}
    return tokenizer.render_for_completion(conversation, enable_thinking=None, max_tokens=max_seq_len)


def collate_rollouts(outputs, pad_id, device):
    sequences, targets, sampled_logprobs = [], [], []
    for output in outputs:
        prompt = output.prompt_token_ids
        completion = output.output_token_ids
        sequences.append(torch.tensor((prompt + completion)[:-1], device=device))
        # The last prompt position predicts the first completion token.
        targets.append(torch.tensor([-1] * (len(prompt) - 1) + completion, device=device))
        if output.token_logprobs is not None:
            sampled_logprobs.append(torch.nn.functional.pad(output.token_logprobs, (len(prompt) - 1, 0)))

    pad = torch.nn.utils.rnn.pad_sequence
    return (
        pad(sequences, batch_first=True, padding_value=pad_id),
        pad(targets, batch_first=True, padding_value=-1),
        pad(sampled_logprobs, batch_first=True) if sampled_logprobs else None,
    )


def completion_logprobs(logits, targets, completion_mask):
    selected_logits = logits[completion_mask].float()
    selected_ids = targets[completion_mask].unsqueeze(-1)
    return selected_logits.log_softmax(dim=-1).gather(-1, selected_ids).squeeze(-1)


def importance_sampling(current_logprobs, sampled_logprobs, advantages):
    """Return per-token losses and ratios for sampled completion tokens."""
    ratio = (current_logprobs - sampled_logprobs.detach()).exp()
    return -ratio * advantages.detach(), ratio


def gpu_utilization(device):
    try:
        return torch.cuda.utilization(device)
    except Exception:
        # The driver or optional management library may not expose utilization.
        pass

    # Match by UUID because CUDA's device index can differ from nvidia-smi's.
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if uuid is not None and not torch.version.hip:
        gpu_id = "GPU-" + str(uuid).removeprefix("GPU-")
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "-i", gpu_id, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=1, text=True,
            )
            return int(output.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


@contextmanager
def measure_phase(timings, name, device, *, wall_clock=False):
    if timings is None:
        yield
    elif device.type == "cuda" and not wall_clock:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        timings[name].append((start, end))
    else:
        if device.type == "mps":
            torch.mps.synchronize()
        start = perf_counter()
        yield
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        timings[name].append(perf_counter() - start)


def phase_seconds(timings):
    return {
        name: sum(start.elapsed_time(end) for start, end in samples) / 1000
        if isinstance(samples[0], tuple) else sum(samples)
        for name, samples in timings.items()
    }


def train(args, ddp, rank, world_size, device):
    from datasets import load_dataset

    if args.prompt_file:
        file_format = "parquet" if Path(args.prompt_file).suffix == ".parquet" else "json"
        dataset = load_dataset(file_format, data_files=args.prompt_file, split="train")
    else:
        dataset = load_dataset(args.dataset, split=args.dataset_split)
    dataset = dataset.select_columns([args.prompt_column]).shuffle(seed=args.seed)
    remote = bool(args.teacher_vllm_url)
    student, tokenizer, meta = load_native_model(*model_args(args), device, **args.model_kwargs)
    student.float()
    if args.gradient_checkpointing:
        student.enable_gradient_checkpointing()
    exact = args.objective == "exact-reverse-kl"
    jsd = args.objective == "sparse-jsd"
    sampled_mode = args.objective == "sampled"
    max_seq_len = min(args.max_seq_len, student.config.context_length)
    if remote:
        from transformers import AutoTokenizer

        teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_tokenizer, local_files_only=True)
        if tokenizer.tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("Gemma OPD requires identical student and teacher token IDs")
        if len(teacher_tokenizer) != student.config.vocab_size:
            raise ValueError("Student head and Gemma vocabulary sizes differ")
        teacher = VLLMTeacher(args.teacher_vllm_url, args.teacher_served_model,
                              student.config.vocab_size, args.teacher_timeout, args.teacher_retries)
        if rank == 0:
            print0(f"Checking vLLM model {args.teacher_served_model} and teacher scores", flush=True)
            teacher.verify(teacher_tokenizer)
        if ddp:
            dist.barrier()
    else:
        teacher, teacher_tokenizer = load_teacher(args, device)
        teacher.eval().requires_grad_(False)
        if tokenizer.tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError("OPD requires identical student and teacher token-to-ID mappings")

        teacher_config = teacher.config
        if args.teacher_hf_backend == "transformers":
            teacher_config = teacher_config.get_text_config()
        if teacher_config.vocab_size < student.config.vocab_size:
            raise ValueError("The teacher must score every token ID the student can sample")
        if exact:
            kl_backend = resolve_reverse_kl_backend(args.reverse_kl_backend, device)
            teacher_head, teacher_softcap = exact_teacher_head(teacher, args.teacher_hf_backend)
        max_seq_len = min(max_seq_len, getattr(teacher_config, "context_length", None)
                           or getattr(teacher_config, "max_position_embeddings", None) or args.max_seq_len)
    if args.max_new_tokens >= max_seq_len:
        raise ValueError("--max-new-tokens must leave room for the prompt in both models")

    if remote:
        # Skip oversized prompts deterministically on every rank, without truncating instructions.
        max_prompt = max_seq_len - args.max_new_tokens

        def fits(row):
            text = row[args.prompt_column]
            return ((isinstance(text, list) or isinstance(text, str) and bool(text.strip()))
                    and len(student_prompt(tokenizer, text)) <= max_prompt
                    and len(teacher_prompt(teacher_tokenizer, text)) + 1 <= max_prompt)

        # Filter only the prompt pool needed for the requested run.
        needed = args.max_steps * args.rollout_prompts
        selected = []
        scanned = 0
        for scanned, row in enumerate(dataset, start=1):
            if fits(row):
                selected.append(scanned - 1)
                if len(selected) >= needed:
                    break
        print0(f"Selected {len(selected)} eligible prompts from {scanned} scanned rows", flush=True)
        dataset = dataset.select(selected)
    rounds_per_epoch = len(dataset) // args.rollout_prompts
    if rounds_per_epoch == 0:
        raise ValueError("Not enough usable rows for --rollout-prompts")
    num_steps = min(args.max_steps, rounds_per_epoch * args.num_epochs)
    prompts_per_rank = args.rollout_prompts // world_size
    pad_id = tokenizer.get_pad_token_id()
    concurrency = min(args.rollout_batch_size, prompts_per_rank * args.num_samples)
    block_size = EngineConfig.block_size
    engine_config = EngineConfig(
        max_num_seqs=concurrency,
        max_model_len=max_seq_len,
        num_kv_blocks=concurrency * math.ceil(max_seq_len / block_size),
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    wandb_run = DummyWandb()
    if rank == 0 and args.run != "dummy":
        import wandb

        run_config = {key: value for key, value in vars(args).items() if not key.endswith("model_kwargs")}
        wandb_run = wandb.init(project="nanollm-opd", name=args.run, config=run_config)

    backend = "vllm" if remote else args.teacher_hf_backend
    print0(f"Student native ({type(student).__name__}, nanoVLLM rollout) | "
           f"teacher {backend} ({type(teacher).__name__}) | {args.objective}", flush=True)
    print0(f"{num_steps} OPD steps | {args.rollout_prompts * args.num_samples} completions per step", flush=True)
    if exact:
        print0(f"Exact full-vocabulary reverse KL | {kl_backend} backend", flush=True)
    engine = LLMEngine(student, TurnStops(tokenizer) if remote else tokenizer, engine_config)
    log_cuda = rank == 0 and device.type == "cuda"
    gpu_peak_flops = get_peak_flops(torch.cuda.get_device_name(device)) if log_cuda else math.inf
    estimate_flops = getattr(student, "estimate_flops", None) if math.isfinite(gpu_peak_flops) else None
    recent_step_times = deque(maxlen=20)
    for step in range(1, num_steps + 1):
        step_started = perf_counter()
        timings = defaultdict(list) if rank == 0 else None
        with measure_phase(timings, "rollout", device, wall_clock=True):
            start = ((step - 1) % rounds_per_epoch) * args.rollout_prompts + rank * prompts_per_rank
            prompt_texts = dataset[start:start + prompts_per_rank][args.prompt_column]
            if remote:
                prompts = [student_prompt(tokenizer, prompt) for prompt in prompt_texts]
                contexts = [teacher_prompt(teacher_tokenizer, text) for text in prompt_texts]
            else:
                prompts = [render_prompt(tokenizer, prompt, args.prompt_format, max_seq_len) for prompt in prompt_texts]
            student.eval()
            # Synchronous inference uses the current weights. Free KV state before backpropagation.
            with torch.no_grad():
                outputs = engine.generate(
                    prompts,
                    sampling=SamplingParams(
                        max_tokens=args.max_new_tokens, num_samples=args.num_samples,
                        temperature=args.temperature, top_k=args.top_k,
                        seed=args.seed + ((step - 1) * world_size + rank) * prompts_per_rank * args.num_samples,
                    ),
                    output=OutputSpec(logprobs=sampled_mode),
                )
            engine.release_cache()

        if remote:
            student.train()
            with measure_phase(timings, "teacher", device, wall_clock=True):
                # nanoVLLM orders outputs prompt-major, then sample-major.
                pairs = []
                for i, output in enumerate(outputs):
                    idx = i // args.num_samples
                    if output.prompt_token_ids != prompts[idx]:
                        raise RuntimeError("Rollout prompt order changed")
                    answer = output.output_token_ids
                    pairs.append((contexts[idx], answer))
                teacher_scores = teacher.score(pairs, args.teacher_batch_size)
        count = sum(len(out.output_token_ids) for out in outputs)
        token_count = torch.tensor(count, device=device)
        if ddp:
            dist.all_reduce(token_count)
        totals = torch.zeros(1 if exact else 2 if jsd else 3, device=device)
        student_flops = 0
        for offset in range(0, len(outputs), args.device_batch_size):
            inputs, targets, sampled = collate_rollouts(outputs[offset:offset + args.device_batch_size], pad_id, device)
            if estimate_flops is not None:
                student_flops += estimate_flops(*inputs.shape)
            mask = targets >= 0
            if exact or remote:
                positions = mask.flatten().nonzero(as_tuple=True)[0]
            if sampled_mode:
                sampled = sampled[mask]
            if remote:
                labels = [score for seq in teacher_scores[offset:offset + args.device_batch_size] for score in seq]
                scores = torch.tensor(labels, dtype=torch.float32, device=device)
                if scores.shape != (positions.numel(), 3):
                    raise ValueError("Teacher labels and student target count differ")
                if sampled_mode:
                    advantages = scores[:, 2] - sampled
            else:
                with measure_phase(timings, "teacher", device), torch.no_grad():
                    if exact:
                        hidden = exact_teacher_hidden(teacher, args.teacher_hf_backend, inputs)
                        teacher_hidden = hidden.flatten(0, 1).index_select(0, positions)
                        del hidden
                    else:
                        if args.teacher_hf_backend == "transformers":
                            logits = teacher(input_ids=inputs, use_cache=False).logits
                        else:
                            logits = teacher(inputs)
                        advantages = completion_logprobs(logits, targets, mask) - sampled
                        del logits

            with measure_phase(timings, "student_forward", device):
                if remote:
                    hidden = student(inputs, hidden_states_only=True)
                    logits = student.project_logits(hidden.flatten(0, 1).index_select(0, positions))
                    ids = targets.flatten().index_select(0, positions)
                    if jsd:
                        losses = sparse_jsd(logits, ids, scores)
                    else:
                        current = logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
                        losses, ratios = importance_sampling(current, sampled, advantages)
                    del hidden, logits
                elif exact:
                    hidden = student(inputs, hidden_states_only=True)
                    student_hidden = hidden.flatten(0, 1).index_select(0, positions)
                    del hidden
                    losses = linear_reverse_kl(
                        student_hidden, student.lm_head.weight, teacher_hidden, teacher_head.weight,
                        teacher_bias=teacher_head.bias, student_softcap=student.logit_softcap,
                        teacher_softcap=teacher_softcap, backend=kl_backend,
                    )
                else:
                    current = completion_logprobs(student(inputs), targets, mask)
                    losses, ratios = importance_sampling(current, sampled, advantages)
                loss_sum = losses.sum()
            with measure_phase(timings, "student_backward", device):
                # Gradient averaging across ranks gives a global completion-token mean.
                (loss_sum * world_size / token_count).backward()
            if exact:
                totals += loss_sum.detach()
            elif jsd:
                totals[0] += loss_sum.detach()
                totals[1] += (scores[:, 0] == ids).sum()
            else:
                totals += torch.stack((loss_sum.detach(), -advantages.sum(), ratios.detach().sum()))

        if ddp:
            for parameter in student.parameters():
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)
            dist.all_reduce(totals)
        with measure_phase(timings, "optimizer", device):
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if rank == 0:
            loss, *sampled_metrics = (totals / token_count).tolist()
            logs = dict(step=step, loss=loss, completion_tokens=token_count.item(), grad_norm=grad_norm.item())
            if exact:
                logs["teacher_kl"] = loss
                objective_text = f"exact reverse KL {loss:.6f}"
            elif jsd:
                agreement, = sampled_metrics
                logs.update(teacher_jsd=loss, teacher_top1_agreement=agreement)
                objective_text = f"sparse JSD {loss:.6f} | teacher top-1 agreement {agreement:.3f}"
            else:
                reverse_kl, ratio = sampled_metrics
                logs.update(teacher_kl=reverse_kl, importance_ratio=ratio)
                objective_text = f"loss {loss:.6f} | sampled reverse KL {reverse_kl:.6f} | mean ratio {ratio:.6f}"
            step_seconds = perf_counter() - step_started
            # The scalar copies above wait for all timed work on the CUDA stream.
            phases = phase_seconds(timings)
            phase_text = ", ".join(f"{name.replace('_', ' ')} {seconds:.3f}s" for name, seconds in phases.items())
            recent_step_times.append(step_seconds)
            eta_seconds = (num_steps - step) * (sum(recent_step_times) / len(recent_step_times))
            eta = timedelta(seconds=math.ceil(eta_seconds))
            tok_per_sec = logs["completion_tokens"] / step_seconds
            logs.update({"timing/step_s": step_seconds, "timing/eta_s": eta_seconds,
                         "train/completion_tok_per_sec": tok_per_sec})
            logs.update({f"timing/{name}_s": seconds for name, seconds in phases.items()})
            gpu_text = ""
            if log_cuda:
                current_gib = torch.cuda.memory_allocated(device) / 1024**3
                peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
                utilization = gpu_utilization(device)
                logs.update({"system/gpu_memory_allocated_gib": current_gib,
                             "system/gpu_memory_peak_gib": peak_gib})
                util_text = "n/a" if utilization is None else f"{utilization}%"
                if utilization is not None:
                    logs["system/gpu_utilization_pct"] = utilization
                gpu_text = f" | GPU memory {current_gib:.2f}/{peak_gib:.2f} GiB | GPU util {util_text}"
                if estimate_flops is not None:
                    # Student forward/backward FLOPs as a share of end-to-end step time.
                    mfu = 100 * student_flops / (step_seconds * gpu_peak_flops)
                    logs["train/student_mfu"] = mfu
                    gpu_text += f" | student MFU {mfu:.1f}%"
            print0(f"Step {step}/{num_steps} | {objective_text} | grad norm {logs['grad_norm']:.6f} "
                   f"| tokens {logs['completion_tokens']} | {step_seconds:.2f}s | {tok_per_sec:.1f} tok/s"
                   f" | {phase_text}{gpu_text} | ETA {eta}", flush=True)
            wandb_run.log(logs)
        if rank == 0 and args.save_every and (step % args.save_every == 0 or step == num_steps):
            checkpoint_dir = Path(get_base_dir()) / "chatopd_checkpoints" / args.save_tag
            save_checkpoint(checkpoint_dir, step, student.state_dict(), None,
                            {**meta, "step": step, "opd_objective": args.objective,
                             "student_source_step": meta.get("step")}, tokenizer=tokenizer)
            prune_checkpoints(checkpoint_dir, args.max_checkpoints)

    wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_model_args(parser, "teacher-")
    parser.add_argument("--teacher-hf-backend", choices=("native", "transformers"), default="native")
    parser.add_argument("--teacher-vllm-url", help="Remote vLLM root URL, optional /v1 suffix")
    parser.add_argument("--teacher-served-model", default="gemma-4-31B-it")
    parser.add_argument("--teacher-tokenizer", help="Local Gemma tokenizer and chat template directory")
    parser.add_argument("--teacher-batch-size", type=int, default=4)
    parser.add_argument("--teacher-timeout", type=float, default=120)
    parser.add_argument("--teacher-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--objective", choices=("sampled", "exact-reverse-kl", "sparse-jsd"))
    parser.add_argument("--reverse-kl-backend", choices=("auto", "torch", "triton"), default="auto",
                        help="Exact reverse KL backend (auto uses Triton on NVIDIA CUDA when installed)")
    parser.add_argument("--dataset", default="hkab/vi-ifeval")
    parser.add_argument("--dataset-split")
    parser.add_argument("--prompt-file", help="Local JSON, JSONL, or parquet with a prompt column")
    parser.add_argument("--prompt-format", choices=("chat", "raw"), default="chat")
    parser.add_argument("--device-type", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--rollout-prompts", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--rollout-batch-size", type=int, default=4)
    parser.add_argument("--device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", default="dummy")
    parser.add_argument("--save-tag", default="opd")
    parser.add_argument("--save-every", type=int, default=0, help="Checkpoint interval, 0 disables saving")
    add_checkpoint_retention_arg(parser)
    args = parser.parse_args()

    for prefix in ("", "teacher_"):
        source, tag, step, hf_model = model_args(args, prefix)
        if hf_model and any(value is not None for value in (source, tag, step)):
            parser.error(f"Choose either a model source/tag/step or --{prefix.replace('_', '-')}hf-model")
    remote = bool(args.teacher_vllm_url)
    args.dataset_split = args.dataset_split or ("train" if remote else "test")
    args.objective = args.objective or ("sparse-jsd" if remote else "sampled")
    jsd = args.objective == "sparse-jsd"
    if args.temperature is None:
        args.temperature = .7 if jsd else 1.
    if args.top_k is None:
        args.top_k = 40 if jsd else 0
    if not math.isfinite(args.temperature) or args.temperature <= 0 or args.top_k < 0:
        parser.error("Invalid rollout temperature or top-k")
    if not jsd and (args.temperature != 1. or args.top_k):
        parser.error("Reverse KL requires untruncated temperature-1 sampling")
    if remote:
        if any(v is not None for v in model_args(args, "teacher_")) or args.teacher_hf_backend != "native":
            parser.error("Choose either vLLM or a local teacher")
        if not args.teacher_tokenizer or args.objective == "exact-reverse-kl" or args.prompt_format != "chat":
            parser.error("vLLM requires --teacher-tokenizer, chat format and sparse-jsd or sampled")
        if not args.prompt_file and args.dataset == "hkab/vi-ifeval":
            parser.error("Supply an OPD training prompt file or dataset, not the default evaluation set")
        if args.teacher_batch_size < 1 or args.teacher_retries < 0 or not 0 < args.teacher_timeout < math.inf:
            parser.error("Invalid teacher connection settings")
    elif jsd:
        parser.error("sparse-jsd requires --teacher-vllm-url")
    elif not (args.teacher_hf_model or args.teacher_model_tag):
        parser.error("Specify --teacher-hf-model or --teacher-model-tag")
    if args.teacher_hf_backend == "transformers" and not args.teacher_hf_model:
        parser.error("--teacher-hf-backend transformers requires --teacher-hf-model")
    for name in ("rollout_prompts", "num_samples", "rollout_batch_size", "device_batch_size",
                 "max_seq_len", "max_new_tokens", "num_epochs", "max_steps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--lr must be positive and --weight-decay must be nonnegative")
    if args.save_every and (Path(args.save_tag).name != args.save_tag or args.save_tag in ("", ".", "..")):
        parser.error("Use one directory name for --save-tag")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")

    _, _, _, world_size = get_dist_info()
    device_type = args.device_type or autodetect_device_type()
    if world_size > 1 and device_type != "cuda":
        parser.error("Multi-process OPD requires CUDA")
    if args.rollout_prompts % world_size:
        parser.error("--rollout-prompts must be divisible by world size")
    _, rank, _, world_size, device = compute_init(device_type)
    try:
        train(args, dist.is_initialized(), rank, world_size, device)
    finally:
        compute_cleanup()


if __name__ == "__main__":
    main()
