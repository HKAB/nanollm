"""Clipped group-relative policy optimization with synchronous nanoVLLM rollouts."""

import argparse
import copy
import itertools
import math
import os
import re
from collections import deque
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import wandb

from nanollm.opd.reverse_kl import linear_reverse_kl, resolve_reverse_kl_backend


def group_advantages(rewards):
    """Normalize over every answer, including zero-reward failures."""
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    std = centered.square().mean(dim=1, keepdim=True).sqrt()
    active = (rewards.amax(dim=1, keepdim=True) > rewards.amin(dim=1, keepdim=True)).expand_as(rewards)
    return (centered / (std + 1e-4)).masked_fill(~active, 0), active


def reference_kl(model, hidden, reference, reference_hidden, targets, backend):
    """Exact KL(policy || initial policy), averaged over generated tokens per answer."""
    mask = targets >= 0
    token_kl = linear_reverse_kl(
        hidden[mask], model.lm_head.weight, reference_hidden[mask], reference.lm_head.weight,
        student_softcap=model.logit_softcap, teacher_softcap=reference.logit_softcap,
        backend=backend,
    )
    per_token = token_kl.new_zeros(targets.shape).masked_scatter(mask, token_kl)
    return per_token.sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def repetition_rate(ids):
    """Fraction of token four-grams that have appeared earlier in the answer."""
    if len(ids) < 4:
        return 0.0
    unique = set(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(unique) / (len(ids) - 3)


def training_minibatches(active, batch_size, device, ddp):
    """Keep rollout boundaries aligned across ranks even when one rank has no usable data."""
    order = torch.randperm(len(active))
    batches = [indices[active[indices]].tolist() for indices in order.split(batch_size)]
    sizes = torch.tensor([len(batch) for batch in batches], device=device)
    if ddp:
        dist.all_reduce(sizes)
    for batch, total in zip(batches, sizes.tolist()):
        if total:
            yield batch, total


def sum_gradients(model):
    """Losses already use a global denominator. Empty ranks contribute zero."""
    params = list(model.parameters())
    used = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for param, present in zip(params, used.tolist()):
        if present:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad)


def policy_terms(logits, targets, advantages, old_logprobs, *, ratio_level="sequence", clip_eps=0.2, drift=None):
    """Clipped surrogate per completion, with entropy over sampled positions."""
    mask = targets >= 0
    lengths = mask.sum(-1).clamp_min(1)
    log_probs = logits.float().log_softmax(dim=-1)
    token_logprobs = log_probs.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    log_ratio = (token_logprobs - old_logprobs.detach()).masked_fill(~mask, 0)
    if drift is not None:
        # Sampled KL(rollout || current) and out-of-band ratios over completion tokens.
        with torch.no_grad():
            delta = log_ratio.detach()
            clipped = (delta < math.log1p(-clip_eps)) | (delta > math.log1p(clip_eps))
            drift += torch.stack(((delta.expm1() - delta).sum(), clipped.sum(), mask.sum()))
    if ratio_level != "token":
        log_ratio = log_ratio.sum(-1)
        if ratio_level == "sequence":
            log_ratio = log_ratio / lengths
    else:
        advantages = advantages[:, None]

    # Select min(ratio * A, clipped_ratio * A) before exponentiating.
    # A negative advantage reverses the ordering of the two ratios.
    clipped_log_ratio = log_ratio.clamp(math.log1p(-clip_eps), math.log1p(clip_eps))
    sign = advantages.sign()
    signed_log_ratio = log_ratio.masked_fill(advantages == 0, 0) * sign
    effective_log_ratio = sign * torch.minimum(signed_log_ratio, sign * clipped_log_ratio)
    objective = effective_log_ratio.exp() * advantages
    if ratio_level == "token":
        objective = (objective * mask).sum(-1) / lengths

    with torch.no_grad():
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        entropy = (entropy * mask).sum(-1) / lengths
    return -objective.masked_fill(~mask.any(-1), 0), entropy

def main():
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(os.getenv("NANOLLM_CACHE_DIR") or os.path.expanduser("~/.cache/nanollm"), "inductor"))
    from torch._inductor import config as inductor_config

    inductor_config.fx_graph_cache = True

    from nanollm.checkpoint_manager import (
        add_checkpoint_retention_arg,
        load_model,
        load_pretrained_hf,
        prune_checkpoints,
        save_checkpoint,
    )
    from nanollm.common import (
        DummyWandb,
        autodetect_device_type,
        compute_cleanup,
        compute_init,
        get_base_dir,
        print0,
    )
    from nanovllm import EngineConfig, LLMEngine, OutputSpec, SamplingParams
    from nanollm.tokenizers.gemma4_tokenizer import Gemma4Tokenizer, TurnStops

    # -----------------------------------------------------------------------------
    # CLI arguments
    parser = argparse.ArgumentParser(description="Clipped group-relative policy optimization")
    # Logging
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    parser.add_argument("--sample-every", type=int, default=5, help="log one training rollout on rounds 1, N, 2N, ... (0 disables)")
    parser.add_argument("--sample-max-chars", type=int, default=800, help="maximum displayed characters per sample field")
    # Runtime
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--task", choices=("gsm8k", "ifbench"), default="gsm8k")
    parser.add_argument("--dataset-root", help="IFBench directory with train.jsonl and val.jsonl")
    parser.add_argument("--ifbench-reward", choices=("strict", "shaped"), default="strict")
    parser.add_argument("--save-tag", help="Save native RL checkpoints under this run tag")
    # Model loading
    parser.add_argument("--model-source", choices=("base", "sft", "opd", "rl"),
                        help="native checkpoint stage (default: sft)")
    parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
    parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
    parser.add_argument("--hf-model", help="Hugging Face repo ID or local safetensors directory")
    parser.add_argument("--hf-backend", choices=("native", "transformers"), default="native",
                        help="load a registered native architecture by default; transformers is for comparison")
    parser.add_argument("--lr", "--hf-lr", type=float, default=1e-6, help="AdamW learning rate for IFBench or HF models")
    # Training horizon
    parser.add_argument("--max-steps", type=int, default=None, help="cap rollout rounds for smoke tests")
    parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over training prompts")
    # Batch sizes / sampling
    parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
    parser.add_argument("--rollout-batch-size", type=int,
                        help="max active rollout sequences per rank (default: device batch size)")
    parser.add_argument("--rollout-prompts", "--examples-per-step", type=int, default=16,
                        help="total prompts per rollout round across ranks")
    parser.add_argument("--num-samples", type=int, default=8, help="completions per prompt")
    parser.add_argument("--minibatch-size", type=int, default=16,
                        help="completions per rank per optimizer update")
    parser.add_argument("--update-epochs", type=int, default=1, help="passes over each fixed rollout batch")
    parser.add_argument("--ratio-level", choices=("sequence", "token", "sequence-sum"), default=None,
                        help="GSPO geometric mean, token GRPO, or raw sequence likelihood ratio")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="ratio clipping around 1")
    parser.add_argument("--kl-beta", type=float, help="Frozen reference KL weight (IFBench default 0.01, 0 disables)")
    # Generation
    parser.add_argument("--max-new-tokens", type=int, default=256, help="max tokens to generate per sample")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--top-k", type=int, default=0, help="top-k sampling (0 = disabled)")
    # Optimization
    parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
    parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
    parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
    parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
    # Evaluation / checkpointing
    parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
    parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
    parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
    add_checkpoint_retention_arg(parser)
    args = parser.parse_args()
    if args.num_samples < 2 or args.device_batch_size < 1 or args.rollout_prompts < 1:
        parser.error("num-samples must be >= 2 and batch sizes must be positive")
    if args.rollout_batch_size is not None and args.rollout_batch_size < 1:
        parser.error("rollout-batch-size must be positive")
    if args.rollout_batch_size is None:
        args.rollout_batch_size = args.device_batch_size
    if args.minibatch_size < 1 or args.update_epochs < 1 or not 0 < args.clip_eps < 1:
        parser.error("minibatch-size and update-epochs must be positive; clip-eps must be in (0, 1)")
    if args.temperature != 1.0 or args.top_k != 0:
        parser.error("matching rollout and training distributions requires --temperature=1 and --top-k=0")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.hf_model and any(value is not None for value in (args.model_source, args.model_tag, args.model_step)):
        parser.error("--hf-model cannot be combined with --model-source, --model-tag, or --model-step")
    if not args.hf_model and args.hf_backend != "native":
        parser.error("--hf-backend transformers requires --hf-model")
    use_transformers = bool(args.hf_model and args.hf_backend == "transformers")
    if args.sample_every < 0 or args.sample_max_chars < 1:
        parser.error("sample-every must be nonnegative and sample-max-chars must be positive")
    ifbench = args.task == "ifbench"
    if args.kl_beta is None:
        args.kl_beta = 0.01 if ifbench else 0.0
    if not math.isfinite(args.kl_beta) or args.kl_beta < 0:
        parser.error("--kl-beta must be finite and nonnegative")
    if args.kl_beta and not ifbench:
        parser.error("--kl-beta requires --task ifbench")
    if args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("--lr must be positive and finite")
    if args.max_new_tokens < 1 or args.num_epochs < 1:
        parser.error("max-new-tokens and num-epochs must be positive")
    if args.save_tag and (use_transformers or Path(args.save_tag).name != args.save_tag or args.save_tag == ".."):
        parser.error("--save-tag requires a single native checkpoint directory name")
    args.ratio_level = args.ratio_level or ("token" if ifbench else "sequence")
    evaluate = args.eval_every > 0 and args.eval_examples > 0
    if ifbench:
        if not args.dataset_root or use_transformers:
            parser.error("IFBench requires --dataset-root and native nanoVLLM rollouts")
        from tasks.rl.ifbench import IFBench

        train_task = IFBench(args.dataset_root, "train", shaped=args.ifbench_reward == "shaped")
        val_task = IFBench(args.dataset_root, "val") if evaluate else None
    else:
        from tasks.sft.gsm8k import GSM8K

        train_task = GSM8K(subset="main", split="train", format_prompt=True)
        val_task = GSM8K(subset="main", split="test", format_prompt=True) if evaluate else None
    num_steps = (len(train_task) // args.rollout_prompts) * args.num_epochs
    if not num_steps:
        parser.error("Need at least --rollout-prompts training examples")
    if args.max_steps is not None:
        num_steps = min(num_steps, args.max_steps)
    user_config = vars(args).copy()
    # -----------------------------------------------------------------------------

    # Init compute/precision
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, ddp_world_size, device = compute_init(device_type)
    ddp = ddp_world_size > 1
    if ddp and not dist.is_initialized():
        parser.error("Multi-process GRPO requires CUDA")
    if args.rollout_prompts % ddp_world_size:
        parser.error("rollout-prompts must be divisible by world size")
    prompts_per_rank = args.rollout_prompts // ddp_world_size
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.

    # wandb logging init
    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanollm-rl", name=args.run, config=user_config)

    # Init model and tokenizer
    if use_transformers:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
        model = AutoModelForCausalLM.from_pretrained(args.hf_model, dtype=torch.float32).to(device).eval()
    elif args.hf_model:
        model_dir = Path(args.hf_model).expanduser()
        if not model_dir.is_dir():
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(
                args.hf_model, allow_patterns=["config.json", "tokenizer.json", "*.safetensors"],
            )
        model, tokenizer, meta = load_pretrained_hf(model_dir, device, phase="eval")
    else:
        model, tokenizer, meta = load_model(
            args.model_source or "sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step,
        )

    if not use_transformers:
        from nanollm.flash_attention import report_training_attention
        report_training_attention(model, device)

    # Behavior logprobs stay fixed while the same weights move from rollout to training.
    if ifbench or args.hf_model:
        model.float()
    reference = None
    if args.kl_beta:
        # Snapshot once, before nanoVLLM allocates its cache or the optimizer changes weights.
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        kl_backend = resolve_reverse_kl_backend("auto", device)
        print0(f"Frozen initial policy | exact reference KL ({kl_backend}) | beta {args.kl_beta:g}")
    stops = TurnStops(tokenizer) if isinstance(tokenizer, Gemma4Tokenizer) else tokenizer
    eos_ids = stops.get_eos_token_ids() if ifbench else set()

    def decode_completion(output):
        ids = output.output_token_ids
        if ids and ids[-1] in eos_ids:
            ids = ids[:-1]
        return tokenizer.decode(ids)

    engine = None
    if not use_transformers:
        # Bound IFBench KV allocation by the prompt budget and generation limit.
        blocks = None
        if ifbench:
            length = min(model.config.context_length, 2048 + args.max_new_tokens)
            blocks = args.rollout_batch_size * math.ceil(length / EngineConfig.block_size)
        engine = LLMEngine(model, stops, EngineConfig(
            max_num_seqs=args.rollout_batch_size, num_kv_blocks=blocks,
        ))

    rollout_backend = "transformers" if engine is None else "nanovllm"
    print0(f"Rollout backend: {rollout_backend} | max active sequences per rank: {args.rollout_batch_size}")

    def render_prompt(conversation):
        if not use_transformers:
            return tokenizer.render_for_completion(conversation, enable_thinking=False if ifbench else None)
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                conversation["messages"][:-1], tokenize=False, add_generation_prompt=True,
            )
            # Qwen templates can prefill an opening tag or an empty reasoning block.
            text = re.sub(r"<think>\s*(?:</think>\s*)?\Z", "", text)
        else:
            question = conversation["messages"][-2]["content"]
            text = f"Question: {question}\nAnswer: "
        return tokenizer.encode(text, add_special_tokens=False)


    def policy_logits(inputs):
        if not use_transformers:
            return model(inputs)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model(inputs, use_cache=False).logits


    def release_rollout_cache():
        if engine is not None:
            engine.release_cache()


    def generate_rollouts(prompt, *, num_samples, max_tokens, temperature=1.0, top_k=0,
                            seed=42, logprobs=False):
        if use_transformers:
            ids = torch.tensor([prompt], device=device)
            eos_id = tokenizer.eos_token_id
            # Use an explicit config so checkpoint defaults cannot change the sampling distribution.
            from transformers import GenerationConfig

            config = GenerationConfig(
                do_sample=True, temperature=temperature, top_k=top_k, top_p=1.0,
                max_new_tokens=max_tokens, num_return_sequences=num_samples,
                eos_token_id=eos_id, pad_token_id=eos_id,
                return_dict_in_generate=True, output_scores=logprobs,
            )
            cuda_devices = [device.index] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=cuda_devices), torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda",
            ):
                torch.random.default_generator.manual_seed(seed)
                if cuda_devices:
                    torch.cuda.manual_seed(seed)
                generated = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config)
            completions = generated.sequences[:, len(prompt):]
            sampled = None
            if logprobs:
                sampled = torch.stack([
                    score.float().log_softmax(-1).gather(1, completions[:, i:i + 1]).squeeze(1)
                    for i, score in enumerate(generated.scores)
                ], dim=1)
            outputs = []
            for i, tokens in enumerate(completions.tolist()):
                if eos_id in tokens:
                    tokens = tokens[:tokens.index(eos_id) + 1]
                outputs.append(SimpleNamespace(
                    output_token_ids=tokens,
                    finish_reason="eos" if eos_id in tokens else "length",
                    token_logprobs=None if sampled is None else sampled[i, :len(tokens)],
                ))
            return outputs
        return engine.generate(
            prompt,
            sampling=SamplingParams(
                num_samples=num_samples, max_tokens=max_tokens,
                temperature=temperature, top_k=top_k, seed=seed,
            ),
            output=OutputSpec(logprobs=logprobs),
        )

    @contextmanager
    def measure_phase(timings, name, *, cuda=False):
        if cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            yield
            end.record()
            timings[name].append((start, end))
        else:
            start = perf_counter()
            yield
            timings[name].append(perf_counter() - start)


    def summarize_timings(timings):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        totals = torch.tensor([
            sum(start.elapsed_time(end) / 1000 for start, end in samples)
            if samples and isinstance(samples[0], tuple) else sum(samples)
            for samples in timings.values()
        ], device=device, dtype=torch.float32)
        maxima = totals.clone()
        if ddp:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            totals /= ddp_world_size
        return {
            f"timing/{name}_{stat}_s": value
            for stat, values in (("mean", totals.tolist()), ("max", maxima.tolist()))
            for name, value in zip(timings, values)
        }


    @torch.no_grad()
    def collect_rollouts(round_idx, rank_indices, timings, *, log_sample=False):
        examples = [(idx, train_task[idx]) for idx in itertools.islice(rank_indices, prompts_per_rank)]
        prompts = [render_prompt(conversation) for _, conversation in examples]

        with measure_phase(timings, "rollout"):
            if engine is not None:
                # The engine returns completions in prompt order, even when EOS
                # frees slots and the scheduler admits later prompts.
                outputs = generate_rollouts(
                    prompts, num_samples=args.num_samples, max_tokens=args.max_new_tokens,
                    logprobs=True, seed=hash((round_idx, ddp_rank)) & 0x7FFFFFFF,
                )
            else:
                outputs = []
                for (example_idx, _), prompt in zip(examples, prompts):
                    for offset in range(0, args.num_samples, args.rollout_batch_size):
                        outputs.extend(generate_rollouts(
                            prompt,
                            num_samples=min(args.rollout_batch_size, args.num_samples - offset),
                            max_tokens=args.max_new_tokens, logprobs=True,
                            seed=hash((round_idx, example_idx, offset)) & 0x7FFFFFFF,
                        ))
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        sequences, old_logprobs, scores = [], [], []
        sample = None
        for prompt_idx, ((example_idx, conversation), prompt) in enumerate(zip(examples, prompts)):
            start = prompt_idx * args.num_samples
            group = outputs[start:start + args.num_samples]
            with measure_phase(timings, "reward"):
                prompt_text = tokenizer.decode(prompt)
                completions = [decode_completion(output) for output in group]
                if ifbench:
                    group_rewards = train_task.group_rewards(conversation, completions)
                else:
                    reward_context = {**conversation, "completion_prompt": prompt_text}
                    group_rewards = [train_task.reward(reward_context, text) for text in completions]
            if log_sample and prompt_idx == 0:
                sample = {
                    "example": example_idx,
                    "prompt": prompt_text,
                    "completion": completions[0],
                    "expected_answer": conversation.get("answer", conversation.get("instruction_id_list", "")),
                    "completion_tokens": len(group[0].output_token_ids),
                    "finish_reason": group[0].finish_reason,
                }
            for output in group:
                sequences.append(torch.tensor(prompt + output.output_token_ids, device=device))
                old_logprobs.append(output.token_logprobs)

            scores.extend(group_rewards)

        release_rollout_cache()
        # Gather small per-answer records once for exact global percentiles and rates.
        records = torch.tensor([
            (score, out.finish_reason == "length", len(out.output_token_ids), repetition_rate(out.output_token_ids))
            for score, out in zip(scores, outputs, strict=True)
        ], dtype=torch.float32, device=device)
        if ddp:
            gathered = [torch.empty_like(records) for _ in range(ddp_world_size)]
            dist.all_gather(gathered, records)
            records = torch.cat(gathered)
        return sequences, old_logprobs, records.cpu(), sample

    def collate_rollouts(sequences, old_logprobs, indices):
        inputs = [sequences[i][:-1] for i in indices]
        targets, behavior_logprobs = [], []
        for i in indices:
            sampled_logprobs = old_logprobs[i]
            target = sequences[i][1:].clone()
            prompt_length = target.numel() - sampled_logprobs.numel()
            target[:prompt_length] = -1
            targets.append(target)
            behavior_logprobs.append(torch.nn.functional.pad(sampled_logprobs, (prompt_length, 0)))
        pad = torch.nn.utils.rnn.pad_sequence
        return (
            pad(inputs, batch_first=True, padding_value=0),
            pad(targets, batch_first=True, padding_value=-1),
            pad(behavior_logprobs, batch_first=True),
        )

    # -----------------------------------------------------------------------------
    # Strict pass@k on held-out prompts
    def run_eval(task, max_examples, num_samples):
        for idx in range(ddp_rank, min(max_examples, len(task)), ddp_world_size):
            conversation = task[idx]
            prompt = render_prompt(conversation)
            outputs = []
            chunk_size = args.rollout_batch_size if use_transformers else num_samples
            for offset in range(0, num_samples, chunk_size):
                outputs.extend(generate_rollouts(
                    prompt, num_samples=min(chunk_size, num_samples - offset),
                    max_tokens=args.max_new_tokens, top_k=0 if ifbench else 50, seed=42 + idx * num_samples + offset,
                ))
            yield [
                (not ifbench or output.finish_reason != "length")
                and task.evaluate(conversation, decode_completion(output))
                for output in outputs
            ]

    # -----------------------------------------------------------------------------
    # Training loop

    # Init the optimizer
    if ifbench or args.hf_model:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = model.setup_optimizer(
            unembedding_lr=args.unembedding_lr,
            embedding_lr=args.embedding_lr,
            matrix_lr=args.matrix_lr,
            weight_decay=args.weight_decay,
        )
        for group in optimizer.param_groups:
            group["lr"] *= args.init_lr_frac
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]

    # Learning rate scheduler: simple rampdown to zero over num_steps
    def get_lr_multiplier(it):
        lrm = 1.0 - it / num_steps
        return lrm

    rank_indices = itertools.cycle(range(ddp_rank, len(train_task), ddp_world_size))
    print0(f"{num_steps} rounds | {args.rollout_prompts * args.num_samples} completions per round")

    recent_rounds = deque(maxlen=20)
    for step in range(num_steps):
        model.eval()
        if engine is not None:
            engine.notify_weights_updated()

        if val_task is not None and step % args.eval_every == 0:
            passk = torch.zeros(args.device_batch_size, device=device) # pass@k for k=1..device_batch_size
            records = list(run_eval(val_task, args.eval_examples, args.device_batch_size))
            release_rollout_cache()
            for k in range(1, args.device_batch_size + 1):
                passk[k - 1] = sum(any(outcomes[:k]) for outcomes in records)
            num_records = torch.tensor(len(records), dtype=torch.long, device=device)
            if ddp:
                dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
                dist.all_reduce(passk, op=dist.ReduceOp.SUM)
            passk = passk / num_records.item() # normalize by the total number of records
            print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
            print0(f"Step {step} | {', '.join(print_passk)}")
            log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
            wandb_run.log({
                "step": step,
                **log_passk,
            })

        # Time between round summaries includes later evaluations and checkpoint writes.
        # Exclude startup and the initial validation pass.
        if step == 0:
            round_start = perf_counter()
        timings = {name: [] for name in ("rollout", "reward", "forward", "backward")}
        round_number = step + 1
        log_sample = master_process and args.sample_every > 0 and (
            round_number == 1 or round_number % args.sample_every == 0
        )
        sequences, old_logprobs, records, sample = collect_rollouts(
            step, rank_indices, timings, log_sample=log_sample,
        )
        if ifbench:
            model.train()
        num_rollouts = len(sequences)
        checker_scores, truncated_flags, lengths, repeats = records.unbind(dim=1)
        finished = ~truncated_flags.bool()
        rewards = checker_scores.masked_fill(~finished, 0) if ifbench else checker_scores
        group_adv, active = group_advantages(rewards.view(-1, args.num_samples))
        local = slice(ddp_rank * num_rollouts, (ddp_rank + 1) * num_rollouts)
        advantages = group_adv.flatten()[local].to(device)
        train_mask = active.flatten()[local] if ifbench else torch.ones(num_rollouts, dtype=torch.bool)
        metrics = torch.zeros(3, device=device)
        drift = torch.zeros(3, device=device)
        updates = 0
        lrm = get_lr_multiplier(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm

        for _ in range(args.update_epochs):
            for minibatch, global_size in training_minibatches(train_mask, args.minibatch_size, device, ddp):
                for offset in range(0, len(minibatch), args.device_batch_size):
                    indices = minibatch[offset:offset + args.device_batch_size]
                    inputs, targets, behavior_logprobs = collate_rollouts(sequences, old_logprobs, indices)
                    with measure_phase(timings, "forward", cuda=device.type == "cuda"):
                        if reference is not None:
                            with torch.no_grad():
                                ref_hidden = reference(inputs, hidden_states_only=True)
                            hidden = model(inputs, hidden_states_only=True)
                            kl = reference_kl(model, hidden, reference, ref_hidden, targets, kl_backend)
                            logits = model.project_logits(hidden)
                            del hidden, ref_hidden
                        else:
                            logits = policy_logits(inputs)
                        losses, entropy = policy_terms(
                            logits, targets, advantages[indices], behavior_logprobs,
                            ratio_level=args.ratio_level, clip_eps=args.clip_eps, drift=drift,
                        )
                        del logits
                        if reference is not None:
                            metrics[2] += kl.detach().sum()
                            losses = losses + args.kl_beta * kl
                        loss = losses.sum() / global_size
                    with measure_phase(timings, "backward", cuda=device.type == "cuda"):
                        loss.backward()
                    metrics[0] += losses.detach().sum()
                    metrics[1] += entropy.sum()

                if ddp:
                    sum_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                updates += 1
                model.zero_grad(set_to_none=True)

        generation_stats = engine.last_generation_stats if engine is not None else {}
        decode = metrics.new_tensor([generation_stats.get("decode_steps", 0),
                                     generation_stats.get("decode_tokens", 0)])
        stats = torch.cat((metrics / args.update_epochs, drift, decode))
        if ddp:
            dist.all_reduce(stats)
        loss_sum, entropy_sum, ref_sum, kl_sum, clipped, tokens, decode_steps, decode_tokens = stats.tolist()
        count = len(rewards)
        trained = int(active.sum()) if ifbench else count
        loss = loss_sum / max(trained, 1)
        entropy = entropy_sum / max(trained, 1)
        ref_kl = ref_sum / max(trained, 1)
        approx_kl = kl_sum / max(tokens, 1)
        clip_fraction = clipped / max(tokens, 1)
        rollout_tokens = int(lengths.sum())
        truncated = int(truncated_flags.sum())
        p95 = int(lengths.kthvalue(math.ceil(0.95 * count)).values)
        reward_finished = rewards[finished].mean().item() if finished.any() else None
        reward_truncated = checker_scores[~finished].mean().item() if truncated else None
        finished_pass = (finished & (rewards >= 1)).float().mean().item()
        zero_groups = (~active.any(dim=1)).float().mean().item()
        repetition = repeats.mean().item()
        reward = rewards.mean().item()
        logs = {
            "step": round_number,
            "loss": loss,
            "reward": reward,
            "reward_finished": reward_finished,
            "rollout/truncated_checker_score": reward_truncated,
            "finished_pass_rate": finished_pass,
            "zero_advantage_groups": zero_groups,
            "repetition_rate": repetition,
            "completion_length_p95": p95,
            "train/completions": trained,
            "train/optimizer_steps": updates,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "advantage_mean": group_adv.mean().item(),
            "advantage_std": group_adv.std(unbiased=False).item(),
            "entropy": entropy,
            "completion_length": rollout_tokens / count,
            "lrm": lrm,
        }
        if reference is not None and trained:
            logs["reference_kl"] = ref_kl
            logs["kl_penalty"] = args.kl_beta * ref_kl
        timing_logs = summarize_timings(timings)
        rollout_seconds = timing_logs["timing/rollout_max_s"]
        rollout_tok_per_sec = rollout_tokens / rollout_seconds if rollout_seconds > 0 else 0.0
        now = perf_counter()
        round_seconds = now - round_start
        round_start = now
        recent_rounds.append(round_seconds)
        mean_seconds = sum(recent_rounds) / len(recent_rounds)
        eta_seconds = (num_steps - round_number) * mean_seconds
        eta = timedelta(seconds=math.ceil(eta_seconds))
        prompts_per_sec = args.rollout_prompts / round_seconds
        logs.update(timing_logs)
        logs.update({
            "timing/round_s": round_seconds,
            "timing/eta_s": eta_seconds,
            "train/prompts_per_second": prompts_per_sec,
            "rollout/truncated_fraction": truncated / count,
            "rollout/generated_tokens": int(rollout_tokens),
            "rollout/tokens_per_second": rollout_tok_per_sec,
        })
        timing_text = " | ".join(f"{name} time: {timing_logs[f'timing/{name}_max_s']:.3f}s" for name in timings)
        if decode_steps:
            average_decode_batch = decode_tokens / decode_steps
            logs["rollout/average_decode_batch_size"] = average_decode_batch
            timing_text += f" | avg decode batch: {average_decode_batch:.1f}"
        if reference is not None:
            timing_text += f" | ref KL: {ref_kl:.5f}" if trained else " | ref KL: n/a"
        truncated_text = f"{reward_truncated:.4f}" if reward_truncated is not None else "n/a"
        print0(
            f"Round {round_number}/{num_steps} | loss: {loss:.6f} | reward: {reward:.4f} | entropy: {entropy:.4f}"
            f" | truncated score: {truncated_text} | finished pass: {finished_pass:.1%}"
            f" | zero-adv groups: {zero_groups:.1%} | trained: {trained}/{count} | updates: {updates}"
            f" | approx KL: {approx_kl:.5f} | clip: {clip_fraction:.1%}"
            f" | p95: {p95} | repetition: {repetition:.1%}"
            f" | {rollout_tok_per_sec:.1f} rollout tok/s | {timing_text}"
            f" | avg completion: {rollout_tokens / count:.1f} tokens | truncated: {truncated / count:.1%}"
            f" | round: {round_seconds:.2f}s | {prompts_per_sec:.2f} prompts/s | ETA {eta}",
            flush=True,
        )
        if sample is not None:
            for field in ("prompt", "completion", "expected_answer"):
                value = str(sample[field])
                if len(value) > args.sample_max_chars:
                    budget = args.sample_max_chars - 1
                    tail = budget // 2 if field == "completion" else 0
                    value = value[:budget - tail] + "…" + value[len(value) - tail:]
                sample[field] = value
            sample["checker_score"] = checker_scores[0].item()
            sample["reward"] = rewards[0].item()
            sample["used"] = bool(train_mask[0])
            sample["advantage"] = advantages[0].item()
            print0(
                f"Rollout sample | round {round_number} | example {sample['example']} "
                f"| tokens: {sample['completion_tokens']} | expected: {sample['expected_answer']!r} "
                f"| stop: {sample['finish_reason']} | used: {sample['used']} | checker score: {sample['checker_score']:.4f} | reward: {sample['reward']:.4f} | advantage: {sample['advantage']:.4f}\n"
                f"  Prompt: {sample['prompt']!r}\n"
                f"  Completion: {sample['completion']!r}"
            )
            if not use_dummy_wandb:
                logs["rollout/sample"] = wandb.Table(columns=list(sample), data=[list(sample.values())])
        wandb_run.log(logs)

        # Checkpoint numbers count completed rounds.
        if master_process and args.save_every > 0 and (round_number % args.save_every == 0 or round_number == num_steps):
            base_dir = get_base_dir()
            checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", args.save_tag or f"step_{round_number:05d}")
            if use_transformers:
                model.save_pretrained(checkpoint_dir)
                tokenizer.save_pretrained(checkpoint_dir)
            else:
                save_checkpoint(
                    checkpoint_dir, round_number, model.state_dict(), None,
                    {"model_config": meta["model_config"], "step": round_number, "user_config": user_config},
                    tokenizer=tokenizer,
                )
            print(f"✅ Saved model checkpoint to {checkpoint_dir}")
            if args.save_tag:
                prune_checkpoints(checkpoint_dir, args.max_checkpoints)
            else:
                prune_checkpoints(os.path.dirname(checkpoint_dir), args.max_checkpoints, step_directories=True)

    # Log to report
    from nanollm.report import get_report

    get_report().log(section="Chat RL", data=[
        user_config, # CLI args
    ])

    wandb_run.finish() # wandb run finish
    compute_cleanup()


if __name__ == "__main__":
    main()
