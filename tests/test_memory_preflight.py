import pytest
import torch

from nanollm import memory_preflight


def test_preflight_oom_reports_phase_and_rank(monkeypatch):
    device = torch.device("cuda:2")
    monkeypatch.setattr(memory_preflight, "reclaim_cuda_cache", lambda device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 80 * 2**30))
    monkeypatch.setattr(memory_preflight.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(memory_preflight.dist, "get_rank", lambda: 2)
    original = torch.OutOfMemoryError("vocabulary projection")

    with pytest.raises(torch.OutOfMemoryError, match=r"sampling on rank 2 \(cuda:2\)") as failure:
        with memory_preflight.check_cuda_memory(device, "sampling", "Reduce sample length."):
            raise original

    assert failure.value.__cause__ is original
