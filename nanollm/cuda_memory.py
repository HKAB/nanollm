"""CUDA allocator helpers used by training and evaluation."""

import gc

import torch


def reclaim_cuda_cache(device):
    """Make inactive training allocations available to evaluation."""
    if device.type == "cuda":
        gc.collect()
        torch.cuda.synchronize(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def sample_cuda_memory(device):
    """Read this process's allocator counters and device-wide free memory."""
    free, total = torch.cuda.mem_get_info(device)
    return {
        "free_bytes": free,
        "total_bytes": total,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
