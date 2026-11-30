"""CUDA diagnostics for workloads that first run after the optimizer update."""

from contextlib import contextmanager
import gc

import torch
import torch.distributed as dist

from nanollm.common import print0


def reclaim_cuda_cache(device):
    """Make inactive training allocations available to evaluation."""
    if device.type == "cuda":
        gc.collect()
        torch.cuda.synchronize(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


@contextmanager
def check_cuda_memory(device, phase, adjustment):
    gib = 1024**3
    rank = dist.get_rank() if dist.is_initialized() else 0
    try:
        reclaim_cuda_cache(device)
        free, total = torch.cuda.mem_get_info(device)
        print0(
            f"CUDA memory preflight | {phase} | "
            f"rank 0 free before check: {free / gib:.2f}/{total / gib:.2f} GiB",
            flush=True,
        )
        yield
        torch.cuda.synchronize(device)
    except torch.OutOfMemoryError as exc:
        raise torch.OutOfMemoryError(
            f"CUDA memory preflight failed during {phase} on rank {rank} ({device}). "
            f"{adjustment}\n{exc}"
        ) from exc
