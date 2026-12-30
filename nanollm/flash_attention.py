"""
Unified Flash Attention interface with automatic FA3/SDPA switching.

Exports `flash_attn` module that matches the FA3 API exactly, but falls back
to PyTorch SDPA on non-Hopper GPUs (including Blackwell), MPS, and CPU.

Usage (drop-in replacement for FA3):
    from nanollm.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import inspect
import os
import warnings
import torch
import torch.nn.functional as F

from kernels import get_kernel
from nanollm.common import COMPUTE_DTYPE


# =============================================================================
# Detection: Try to load FA3 on Hopper+ GPUs
# =============================================================================
def _load_flash_attention_3():
    """Try to load Flash Attention 3 (requires Hopper GPU, sm90)."""
    if not torch.cuda.is_available():
        return None, "FA3 requires CUDA"
    try:
        major, minor = torch.cuda.get_device_capability()
        # FA3 kernels are compiled for Hopper (sm90) only
        # Ada (sm89), Blackwell (sm100) need SDPA fallback until FA3 is recompiled
        if (major, minor) != (9, 0):
            return None, f"FA3 kernel requires SM90, detected SM{major}{minor}"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        return get_kernel('varunneal/flash-attention-3').flash_attn_interface, None
    except Exception as exc:
        return None, f"FA3 kernel load failed: {type(exc).__name__}: {exc}"


_fa3, _fa3_reason = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None


def _paged_kv_argument(fn):
    """Return the paged-KV table keyword understood by an FA binding."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    # FA3 calls this ``page_table``. Some FA2 releases used ``block_table``.
    if "page_table" in parameters:
        return "page_table"
    if "block_table" in parameters:
        return "block_table"
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return "page_table"
    return None


_FA3_PAGED_KV_ARGUMENT = (
    _paged_kv_argument(_fa3.flash_attn_with_kvcache) if HAS_FA3 else None
)
_WARNED_ABOUT_FA3_PAGED_KV = False

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl = None


def _resolve_use_fa3():
    """Decide once whether to use FA3, based on availability, override, and dtype."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    if HAS_FA3:
        # FA3 Hopper kernels only support bf16 and fp8; fp16/fp32 must use SDPA fallback
        if COMPUTE_DTYPE == torch.bfloat16:
            return True
        return False
    return False

USE_FA3 = _resolve_use_fa3()


def full_attention_status(device):
    if device.type != "cuda":
        reason = f"FA3 requires CUDA, selected {device.type}"
    elif USE_FA3:
        return "FlashAttention 3 (FA3)"
    elif not HAS_FA3:
        reason = _fa3_reason
    elif COMPUTE_DTYPE != torch.bfloat16:
        reason = f"FA3 disabled for {COMPUTE_DTYPE}, this project selects it for bfloat16"
    else:
        reason = "FA3 disabled by override"
    return f"PyTorch SDPA ({reason})"


def report_training_attention(model, device, *, packed=False):
    """Report native training paths after the model and its options are resolved."""
    from nanollm.common import print0
    from nanollm.models import ling, qwen
    from nanollm.models.inkling import InklingAttention

    modules = {type(m): m for m in model.modules()}
    if InklingAttention in modules:
        backend = "PyTorch SDPA" if modules[InklingAttention].use_sdpa else "tiled PyTorch"
        print0(f"Inkling attention backend: {backend}")
    if qwen.GroupedQueryAttention in modules or ling.MultiLatentAttention in modules:
        print0(f"Full attention backend: {full_attention_status(device)}")
        if packed and not (USE_FA3 and device.type == "cuda"):
            print0("Packed SDPA builds a quadratic mask over all tokens in the microbatch.")
    if ling.KimiDeltaAttention in modules:
        use_fla = ling.HAS_FLA_KDA and device.type == "cuda"
        print0("Ling linear attention backend: " + ("FlashLinearAttention KDA" if use_fla else "PyTorch KDA"))
    if qwen.Qwen3_5GatedDeltaNet in modules:
        use_fla = qwen.HAS_FLA and device.type == "cuda"
        print0("Qwen linear attention backend: " + ("FlashLinearAttention" if use_fla else "PyTorch"))
        if packed and not (use_fla and qwen.HAS_FLA_CONV):
            raise RuntimeError("Packed Qwen SFT requires CUDA and FLA gated_delta_rule and causal_conv1d. "
                               "Install flash-linear-attention in the training environment.")


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    # FA3 availability is process-global, but callers may still deliberately
    # run CPU tensors (for example small correctness tests on a GPU server).
    if USE_FA3 and q.is_cuda:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1), block_table=None):
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our SDPA fallback does the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if USE_FA3 and q.is_cuda and (
        block_table is None or _FA3_PAGED_KV_ARGUMENT is not None
    ):
        kwargs = dict(
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            causal=causal,
            window_size=window_size,
        )
        # Do not pass a table keyword for a dense cache: older FA3 bindings do
        # not declare either name, even when the value would merely be None.
        if block_table is not None:
            kwargs[_FA3_PAGED_KV_ARGUMENT] = block_table
        return _fa3.flash_attn_with_kvcache(q, k_cache, v_cache, **kwargs)

    if USE_FA3 and q.is_cuda and block_table is not None:
        global _WARNED_ABOUT_FA3_PAGED_KV
        if not _WARNED_ABOUT_FA3_PAGED_KV:
            warnings.warn(
                "This FlashAttention binding has no paged-KV table argument; "
                "falling back to the correctness-first SDPA paged-cache path. "
                "Upgrade FlashAttention for fast paged decoding.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_ABOUT_FA3_PAGED_KV = True

    # Paged SDPA fallback. This is deliberately simple and correctness-first;
    # the fast CUDA path consumes the block table directly.
    if block_table is not None:
        rows = []
        page_size = k_cache.size(1)
        for row in range(q.size(0)):
            pos = int(cache_seqlens[row].item())
            num_new = q.size(1)
            for offset in range(num_new):
                logical = pos + offset
                physical = int(block_table[row, logical // page_size].item())
                within = logical % page_size
                if k is not None and v is not None:
                    k_cache[physical, within].copy_(k[row, offset])
                    v_cache[physical, within].copy_(v[row, offset])
            end = pos + num_new
            num_pages = (end + page_size - 1) // page_size
            physical_ids = block_table[row, :num_pages].long()
            k_full = k_cache.index_select(0, physical_ids).flatten(0, 1)[:end]
            v_full = v_cache.index_select(0, physical_ids).flatten(0, 1)[:end]
            q_row = q[row:row + 1].transpose(1, 2)
            k_row = k_full.unsqueeze(0).transpose(1, 2)
            v_row = v_full.unsqueeze(0).transpose(1, 2)
            y = _sdpa_attention(
                q_row,
                k_row,
                v_row,
                window_size,
                q_row.size(1) != k_row.size(1),
            )
            rows.append(y.transpose(1, 2))
        return torch.cat(rows, dim=0)

    # SDPA fallback: manually manage KV cache
    B, T_new, H, D = q.shape
    if not torch.all(cache_seqlens == cache_seqlens[0]):
        # SDPA has no ragged KV-cache primitive. Keep the fallback correct by
        # handling rows independently; CUDA/FA3 takes the vectorized path.
        rows = []
        for row in range(B):
            rows.append(flash_attn_with_kvcache(
                q[row:row + 1],
                k_cache[row:row + 1],
                v_cache[row:row + 1],
                k=None if k is None else k[row:row + 1],
                v=None if v is None else v[row:row + 1],
                cache_seqlens=cache_seqlens[row:row + 1],
                causal=causal,
                window_size=window_size,
            ))
        return torch.cat(rows, dim=0)

    pos = cache_seqlens[0].item()

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_varlen_func(q, k, v, cu_seqlens, max_seqlen):
    """Block-diagonal causal attention for packed (variable-length) sequences.

    Each segment (delimited by cu_seqlens) attends causally only to itself, so
    conversations packed into the same row never attend across boundaries.

    Args:
        q, k, v: Tensors of shape (total_tokens, H, D) — the batch is flattened.
        cu_seqlens: (num_seq + 1,) int32 cumulative segment boundaries (0 .. total_tokens).
        max_seqlen: int, longest segment length.

    Returns:
        Output tensor of shape (total_tokens, H, D).
    """
    if USE_FA3 and q.is_cuda:
        # FA3's C++ interface rejects int64 offsets. PyTorch reductions such as
        # cumsum promote int32 inputs by default, so normalize at this boundary.
        cu_seqlens = cu_seqlens.to(device=q.device, dtype=torch.int32)
        return _fa3.flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            causal=True,
        )

    # SDPA fallback: build an explicit block-diagonal causal mask. O(total^2) memory,
    # only used off-Hopper / on CPU (tests, small runs).
    total = q.size(0)
    device = q.device
    cu = cu_seqlens.to(torch.long)
    seg_id = torch.zeros(total, dtype=torch.long, device=device)
    if cu.numel() > 2:
        seg_id[cu[1:-1]] = 1
    seg_id = torch.cumsum(seg_id, dim=0)                       # segment index per token
    same_seg = seg_id.unsqueeze(1) == seg_id.unsqueeze(0)     # (total, total)
    pos = torch.arange(total, device=device)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)
    mask = same_seg & causal                                  # True = attend

    q_ = q.transpose(0, 1).unsqueeze(0)                       # (1, H, total, D)
    k_ = k.transpose(0, 1).unsqueeze(0)
    v_ = v.transpose(0, 1).unsqueeze(0)
    enable_gqa = q_.size(1) != k_.size(1)
    y = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask, enable_gqa=enable_gqa)
    return y.squeeze(0).transpose(0, 1)                       # (total, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
from types import SimpleNamespace

flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
    flash_attn_varlen_func=flash_attn_varlen_func,
)
