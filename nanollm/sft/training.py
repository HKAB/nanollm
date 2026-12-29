"""SFT update shared by the trainer and the synthetic memory probe."""

import time

import torch
import torch.distributed as dist


def update_batches(loader, steps):
    # The loader reuses GPU buffers on every next(). Hold independent copies
    # for one update so we know its denominator before any backward call.
    batches = []
    for _ in range(steps):
        batch = next(loader)
        if len(batch) == 2:
            batch = (*batch, None, None)
        batches.append(tuple(t.clone() if t is not None else None for t in batch))
        if batch[0].is_cuda and len(batches) < steps:
            # Finish H2D before next() overwrites the pinned staging buffer.
            torch.cuda.current_stream(batch[0].device).synchronize()
    return batches


def backward_update(model, batches, scaler=None):
    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    count = sum((y != -1).sum() for _, y, _, _ in batches)
    if distributed:
        dist.all_reduce(count)
    n = int(count.item())
    if n == 0:
        raise ValueError("No supervised targets in this optimizer update")
    # DistMuonAdamW averages gradients during step(). Compensate exactly once.
    scale = world / n
    total = torch.zeros((), dtype=torch.float32, device=count.device)
    for x, y, cu, pos in batches:
        loss = model(x, y, cu_seqlens=cu, position_ids=pos, loss_reduction="sum")
        total += loss.detach()
        objective = loss * scale
        if scaler is not None:
            objective = scaler.scale(objective)
        objective.backward()
    if distributed:
        dist.all_reduce(total)
    return total / n, n


def finish_update(model, optimizer, scaler=None):
    if scaler is not None:
        scaler.unscale_(optimizer)
    # Independent clipping would reweight ranks before the optimizer averages.
    # A shared upper bound keeps their relative weights and avoids a second
    # all-reduce of every parameter gradient.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([g.detach().norm().float() for g in grads]))
    if dist.is_initialized():
        dist.all_reduce(norm, op=dist.ReduceOp.MAX)
    torch._foreach_mul_(grads, (1.0 / (norm + 1e-6)).clamp(max=1.0))
    if scaler is not None:
        if dist.is_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)


def synthetic_batch(batch, length, segment, vocab, device):
    ids = torch.randint(vocab, (batch, length + 1), device=device)
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    positions = torch.arange(length, device=device).remainder(segment).repeat(batch, 1)
    y = y.masked_fill((positions == segment - 1) | (positions < segment // 4), -1)
    y[:, -1] = -1
    starts = (positions.flatten() == 0).nonzero().flatten().int()
    cu = torch.cat((starts, starts.new_tensor([batch * length])))
    return x, y, cu, positions


def benchmark(model, optimizer, scaler, args, steps, device, log):
    """Disposable in-memory updates only. No checkpoint or dataset writes."""
    if device.type != "cuda":
        raise ValueError("The SFT memory benchmark requires CUDA")
    model.train()
    for segment in (args.max_seq_len, 1024, 64):
        batch = synthetic_batch(
            args.device_batch_size, args.max_seq_len, segment, model.config.vocab_size, device
        )
        for trial in range(args.benchmark_steps + 1):
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            if trial == 1:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
            loss, n = backward_update(model, [batch] * steps, scaler)
            finish_update(model, optimizer, scaler)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite benchmark loss for segment={segment}")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        values = torch.tensor(
            [elapsed, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
            device=device,
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
        seconds, allocated, reserved = values.tolist()
        rate = args.benchmark_steps / seconds
        log(
            f"segment={segment} segments/rank={len(batch[2]) - 1} "
            f"allocated={allocated / 2**30:.2f} GiB reserved={reserved / 2**30:.2f} GiB "
            f"tokens/s={args.total_batch_size * rate:,.0f} supervised/s={n * rate:,.0f}"
        )
