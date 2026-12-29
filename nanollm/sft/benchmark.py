"""Disposable packed SFT parity and throughput checks."""

import json
import time

import torch
import torch.distributed as dist

from nanollm.sft.training import backward_update, finish_update, update_batches


def maximum(values):
    if dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return values


@torch.no_grad()
def gradient_errors(model, reference):
    # Stream chunks to avoid materializing full FP32 gradients of both heads.
    stats = torch.zeros(2, 3, device=next(model.parameters()).device, dtype=torch.float64)
    for name, p in model.named_parameters():
        if p.grad is None and name not in reference:
            continue
        if p.grad is None or name not in reference:
            raise RuntimeError(f"Gradient connectivity changed for {name}")
        group = int(name.startswith("lm_head."))
        ref = reference.pop(name).reshape(-1)
        for i, chunk in enumerate(p.grad.reshape(-1).split(1 << 22)):
            start = i * (1 << 22)
            a = ref[start : start + chunk.numel()].float()
            b = chunk.float()
            stats[group] += torch.stack((a.dot(a), b.dot(b), (a - b).square().sum()))
    norm_a, norm_b, delta = stats.unbind(1)
    relative = (delta / norm_a.clamp_min(1e-30)).sqrt()
    cosine = (norm_a + norm_b - delta) / (2 * (norm_a * norm_b).sqrt().clamp_min(1e-30))
    return relative, cosine


def check_projection(model, batches, log):
    """Use the training reduction and compare gradients before clipping or optimizer steps."""
    initial = model.assistant_only_lm_head
    mode = model.training
    model.train()
    log("[parity] Same packed data and weights, dense vs assistant-only Liger")
    try:
        model.zero_grad(set_to_none=True)
        model.assistant_only_lm_head = False
        dense, count = backward_update(model, batches)
        # Keep the original gradient tensors, then allocate new ones on backward.
        reference = {k: p.grad.detach() for k, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        model.assistant_only_lm_head = True
        compact, _ = backward_update(model, batches)
        relative, cosine = gradient_errors(model, reference)
        errors = maximum(torch.cat([relative, 1 - cosine]))
        report = {
            "dense_loss": dense.item(),
            "assistant_loss": compact.item(),
            "targets": count,
            "body_rel_l2": errors[0].item(),
            "head_rel_l2": errors[1].item(),
            "body_cos": 1 - errors[2].item(),
            "head_cos": 1 - errors[3].item(),
        }
        log("SFT_PARITY " + json.dumps(report))
        # BF16 chunk boundaries change when Liger sees fewer rows.
        if (
            not torch.isfinite(errors).all()
            or not torch.isfinite(dense)
            or not torch.isclose(dense, compact, rtol=1e-3, atol=1e-5)
            or (errors[:2] > 0.05).any()
            or (errors[2:] > 0.001).any()
        ):
            raise RuntimeError("SFT projection parity check failed")
    finally:
        model.zero_grad(set_to_none=True)
        model.assistant_only_lm_head = initial
        model.train(mode)


def benchmark_packed(model, optimizer, scaler, args, steps, device, loader, log):
    """Time real data loading, masked loss, backward and optimizer at fixed global tokens."""
    if device.type != "cuda":
        raise ValueError("Packed throughput benchmark requires CUDA")
    model.train()
    torch.cuda.empty_cache()
    log(f"[packed] One warm-up update, then {args.benchmark_steps} timed updates")
    supervised = 0
    for i in range(args.benchmark_steps + 1):
        if i == 1:
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batches = update_batches(loader, steps)
        loss, n = backward_update(model, batches, scaler)
        del batches
        finish_update(model, optimizer, scaler)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite packed benchmark loss")
        if i:
            supervised += n
        log(f"[packed] update {i}/{args.benchmark_steps} loss={loss.item():.6f} targets={n:,}")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    seconds, alloc, reserved = maximum(
        torch.tensor(
            [elapsed, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
            device=device,
            dtype=torch.float64,
        )
    ).tolist()
    tokens = args.total_batch_size * args.benchmark_steps
    report = {
        "batch": args.device_batch_size,
        "accumulation": steps,
        "interval": args.gradient_checkpointing_interval,
        "assistant_only": args.assistant_only_lm_head,
        "seconds": seconds,
        "tokens": tokens,
        "supervised": supervised,
        "tokens_s": round(tokens / seconds),
        "supervised_s": round(supervised / seconds),
        "peak_gib": round(alloc / 2**30, 2),
        "reserved_gib": round(reserved / 2**30, 2),
    }
    log("SFT_RESULT " + json.dumps(report))
