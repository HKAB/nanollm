"""
Qwen3.5 Model implementation
Ported from model.ipynb with nanochat optimizations (COMPUTE_DTYPE, FlashAttention3, Linear casting).
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as gradient_checkpoint

from nanollm.cache import KVCache
from nanollm.common import COMPUTE_DTYPE, get_dist_info, print0
from nanollm.flash_attention import flash_attn
from nanollm.inference import LayerCacheSpec, ModelCacheSpec
from nanollm.optim import DistMuonAdamW, MuonAdamW

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as _fla_fused_recurrent_gated_delta_rule,
    )
    HAS_FLA = True
except ImportError:
    HAS_FLA = False

try:
    from fla.modules.convolution import causal_conv1d as _fla_causal_conv1d
    HAS_FLA_CONV = True
except ImportError:
    _fla_causal_conv1d = None
    HAS_FLA_CONV = False

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    HAS_LIGER_KERNEL = True
    LIGER_KERNEL_IMPORT_ERROR = None
except Exception as exc:
    LigerFusedLinearCrossEntropyLoss = None
    HAS_LIGER_KERNEL = False
    LIGER_KERNEL_IMPORT_ERROR = exc


@dataclass
class Qwen3_5ModelConfig:
    vocab_size: int = 248320
    context_length: int = 4096 # can be large but we cap for memory usually
    emb_dim: int = 1024
    n_heads: int = 8
    n_layers: int = 24
    hidden_dim: int = 3584
    head_dim: int = 256
    qk_norm: bool = True
    n_kv_groups: int = 2
    rope_base: float = 10000000.0
    partial_rotary_factor: float = 0.25
    rms_norm_eps: float = 1e-6
    layer_types: list = None
    linear_num_value_heads: int = 16
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    hidden_act: str = "silu"
    architectures: list = None
    gemma_embedding_dim: int | None = None


class Qwen3_5Cache(KVCache):
    """KV cache plus the recurrent state required by Qwen3.5 GDN layers."""

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers,
                 device, dtype, config):
        super().__init__(
            batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype
        )
        key_dim = config.linear_key_head_dim * config.linear_num_key_heads
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads
        conv_dim = 2 * key_dim + value_dim
        conv_width = config.linear_conv_kernel_dim - 1
        self.linear_conv_states = [
            torch.zeros(batch_size, conv_dim, conv_width, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.linear_recurrent_states = [
            torch.zeros(
                batch_size,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
                device=device,
                dtype=torch.float32,
            )
            for _ in range(num_layers)
        ]

    def reset(self):
        super().reset()
        for state in self.linear_conv_states:
            state.zero_()
        for state in self.linear_recurrent_states:
            state.zero_()

    def copy_row_from(self, other, src_row, dst_row):
        super().copy_row_from(other, src_row, dst_row)
        for dst, src in zip(self.linear_conv_states, other.linear_conv_states):
            dst[dst_row].copy_(src[src_row])
        for dst, src in zip(
            self.linear_recurrent_states, other.linear_recurrent_states
        ):
            dst[dst_row].copy_(src[src_row])

class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward."""
    def forward(self, x):
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(dtype=x.dtype), bias)

class GemmaInputEmbedding(nn.Embedding):
    def __init__(self, vocab_size, embedding_dim, backbone_dim):
        super().__init__(vocab_size, embedding_dim)
        self.projection = (
            Linear(embedding_dim, backbone_dim, bias=False)
            if embedding_dim != backbone_dim else nn.Identity()
        )

    def forward(self, ids):
        return self.projection(super().forward(ids) * (self.embedding_dim ** 0.5))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = Linear(cfg.emb_dim, cfg.hidden_dim, bias=False)
        self.up_proj = Linear(cfg.emb_dim, cfg.hidden_dim, bias=False)
        self.down_proj = Linear(cfg.hidden_dim, cfg.emb_dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(emb_dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    
    def forward(self, x):
        x_norm = self._norm(x.float())
        x_norm = x_norm * (1.0 + self.weight.float())
        return x_norm.to(x.dtype)

class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)

def compute_rope_params(head_dim, theta_base=10_000.0, context_length=4096, partial_rotary_factor=1.0, dtype=torch.float32):
    assert head_dim % 2 == 0, "head_dim must be even for rotary embeddings"
    rotary_dim = int(head_dim * partial_rotary_factor)
    rotary_dim = max(2, rotary_dim - (rotary_dim % 2))
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32)[: rotary_dim // 2] / rotary_dim))
    positions = torch.arange(context_length, dtype=torch.float32)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=-1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos.to(dtype), sin.to(dtype)

def apply_rope_bhsd(x, cos, sin):
    # x shape: (B, num_heads, seq_len, head_dim)
    # cos/sin are either (seq_len, rot_dim) — contiguous positions (default) — or
    # (B, seq_len, rot_dim) — per-token positions for packed/block-diagonal inputs.
    _, _, seq_len, head_dim = x.shape
    rot_dim = cos.shape[-1]
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x1 = x_rot[..., : rot_dim // 2]
    x2 = x_rot[..., rot_dim // 2 :]
    if cos.ndim == 2:
        cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)   # (1, 1, T, rot)
        sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)                              # (B, 1, T, rot)
        sin = sin.unsqueeze(1)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x_rot * cos) + (rotated * sin)
    x_out = torch.cat([x_rotated, x_pass], dim=-1)
    return x_out.to(x.dtype)

class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.d_in = cfg.emb_dim
        self.num_heads = cfg.n_heads
        self.num_kv_groups = cfg.n_kv_groups
        self.group_size = self.num_heads // self.num_kv_groups
        self.head_dim = cfg.head_dim if cfg.head_dim else self.d_in // self.num_heads
        self.d_out = self.num_heads * self.head_dim
        self.layer_idx = layer_idx

        # In Qwen3.5 full attention, q_proj outputs d_out * 2 because of the context gate
        self.q_proj = Linear(self.d_in, self.d_out * 2, bias=False)
        self.k_proj = Linear(self.d_in, self.num_kv_groups * self.head_dim, bias=False)
        self.v_proj = Linear(self.d_in, self.num_kv_groups * self.head_dim, bias=False)
        self.o_proj = Linear(self.d_out, self.d_in, bias=False)

        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None, cu_seqlens=None, max_seqlen=None):
        b, num_tokens, _ = x.shape

        q_and_gate = self.q_proj(x)
        q_and_gate = q_and_gate.view(b, num_tokens, self.num_heads, 2 * self.head_dim)
        queries, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(b, num_tokens, self.d_out)

        keys = self.k_proj(x)
        values = self.v_proj(x)

        queries = queries.transpose(1, 2)  # (b, num_heads, num_tokens, head_dim)
        keys_new = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values_new = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)

        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys_new = self.k_norm(keys_new)

        # RoPE
        queries = apply_rope_bhsd(queries, cos, sin)
        keys_new = apply_rope_bhsd(keys_new, cos, sin)

        # Transpose for FA3: (b, num_tokens, num_heads, head_dim)
        queries = queries.transpose(1, 2)
        keys_new = keys_new.transpose(1, 2)
        values_new = values_new.transpose(1, 2)

        if cu_seqlens is not None:
            # Packed block-diagonal attention. During inference the physical batch
            # is one while the cache has one logical row per packed sequence.
            H, D = queries.shape[2], queries.shape[3]
            q_flat = queries.reshape(b * num_tokens, H, D)
            k_flat = keys_new.reshape(b * num_tokens, keys_new.shape[2], D)
            v_flat = values_new.reshape(b * num_tokens, values_new.shape[2], D)
            context = flash_attn.flash_attn_varlen_func(q_flat, k_flat, v_flat, cu_seqlens, max_seqlen)
            context = context.reshape(b, num_tokens, H, D)
            if cache is not None:
                lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                if lengths.numel() != cache.batch_size:
                    raise ValueError("packed sequence count must match cache batch size")
                if getattr(cache, "is_paged", False):
                    cache.store_packed_kv(
                        self.layer_idx, k_flat, v_flat, cu_seqlens
                    )
                else:
                    k_cache, v_cache = cache.get_layer_cache(self.layer_idx)
                    cache_rows = torch.repeat_interleave(
                        torch.arange(cache.batch_size, device=x.device), lengths
                    )
                    flat_positions = torch.arange(b * num_tokens, device=x.device)
                    cache_positions = flat_positions - torch.repeat_interleave(
                        cu_seqlens[:-1], lengths
                    )
                    k_cache[cache_rows, cache_positions] = k_flat
                    v_cache[cache_rows, cache_positions] = v_flat
                next_cache = cache
            else:
                next_cache = None
        elif cache is None:
            # Training: causal attention with FA3
            context = flash_attn.flash_attn_func(queries, keys_new, values_new, causal=True)
            next_cache = None
        else:
            # Inference: with KV cache
            k_cache, v_cache = cache.get_layer_cache(self.layer_idx)
            context = flash_attn.flash_attn_with_kvcache(
                queries, k_cache, v_cache,
                k=keys_new, v=values_new,
                cache_seqlens=cache.cache_seqlens,
                block_table=(
                    cache.block_tables if getattr(cache, "is_paged", False)
                    else None
                ),
                causal=True
            )
            next_cache = cache

        context = context.contiguous().reshape(b, num_tokens, self.d_out)
        context = context * torch.sigmoid(gate)
        out = self.o_proj(context)
        return out, next_cache

def torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len :]) 
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias=bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
    out = out.to(hidden_states.dtype)
    return out

def l2norm(x, dim=-1, eps=1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm

def fla_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None):
    out, state = _fla_chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return out, state

def fla_fused_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    out, state = _fla_fused_recurrent_gated_delta_rule(
        query, key, value, g=g, beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return out, state

def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None):
    assert cu_seqlens is None, (
        "Packed/block-diagonal SFT requires FlashLinearAttention (fla) for cu_seqlens "
        "support; the pure-PyTorch gated-delta-rule fallback cannot reset state at "
        "segment boundaries. Install fla or disable --pretokenized."
    )
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - (sequence_length % chunk_size)) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, device=value.device, dtype=value.dtype) if initial_state is None else initial_state.to(value.dtype)
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=value.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (last_recurrent_state * g[:, :, i, -1, None, None].exp() + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new)

    if not output_final_state:
        last_recurrent_state = None

    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state

def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(value)
    last_recurrent_state = torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value) if initial_state is None else initial_state.to(value)

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2) # O(value_head_dim²)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + (k_t.unsqueeze(-1) * delta.unsqueeze(-2)) # 2*O(value_head_dim²)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2) # O(value_head_dim²)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state

class Qwen3_5GatedDeltaNet(nn.Module):
    # Note: Unoptimized PyTorch Implementation!
    # In the future, you can replace the delta rule functions with custom CUDA kernels (like FlashLinearAttention)
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.emb_dim
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1
        ).to(dtype=COMPUTE_DTYPE)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = Linear(self.value_dim, self.hidden_size, bias=False)

        self.causal_conv1d_update = torch_causal_conv1d_update
        if HAS_FLA:
            self.chunk_gated_delta_rule = fla_chunk_gated_delta_rule
            self.recurrent_gated_delta_rule = fla_fused_recurrent_gated_delta_rule
        else:
            self.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            self.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
        if layer_idx == 0:
            backend = "FlashLinearAttention (fla)" if HAS_FLA else "pure PyTorch (fla not installed)"
            print0(f"Linear attention backend: {backend}")

        self.in_proj_qkv = Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden_states, mask=None, cos=None, sin=None, start_pos=0, cache=None, cu_seqlens=None, max_seqlen=None):
        batch_size, seq_len, _ = hidden_states.shape
        use_precomputed_states = (cache is not None and getattr(cache, 'has_previous_state', False) and seq_len == 1)
        chunk_rule = (
            self.chunk_gated_delta_rule
            if hidden_states.is_cuda else torch_chunk_gated_delta_rule
        )
        recurrent_rule = (
            self.recurrent_gated_delta_rule
            if hidden_states.is_cuda else torch_recurrent_gated_delta_rule
        )

        conv_state, recurrent_state = None, None
        if cache is not None:
            conv_state = cache.linear_conv_states[self.layer_idx]
            recurrent_state = cache.linear_recurrent_states[self.layer_idx]

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Keep master weights in their stored dtype and convolve in activation dtype.
        conv_weight = self.conv1d.weight.to(mixed_qkv.dtype)
        conv_bias = self.conv1d.bias
        if conv_bias is not None:
            conv_bias = conv_bias.to(mixed_qkv.dtype)

        if cu_seqlens is not None:
            if not HAS_FLA_CONV:
                raise RuntimeError(
                    "Exact packed Qwen GDN prefill requires FLA causal_conv1d"
                )
            packed_qkv = mixed_qkv.transpose(1, 2).reshape(
                1, batch_size * seq_len, self.conv_dim
            )
            packed_qkv, final_conv_state = _fla_causal_conv1d(
                x=packed_qkv,
                weight=conv_weight.squeeze(1),
                bias=conv_bias,
                activation=self.activation,
                output_final_state=cache is not None,
                cu_seqlens=cu_seqlens.to(torch.long),
            )
            mixed_qkv = packed_qkv.reshape(
                batch_size, seq_len, self.conv_dim
            ).transpose(1, 2)
            if cache is not None:
                target = cache.linear_conv_states[self.layer_idx]
                target.copy_(final_conv_state[:, :, -target.shape[-1]:])
        elif use_precomputed_states:
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv, conv_state, conv_weight.squeeze(1), conv_bias, self.activation,
            )
        else:
            if cache is not None:
                state_width = conv_state.shape[-1]
                new_conv_state = F.pad(
                    mixed_qkv, (state_width - mixed_qkv.shape[-1], 0)
                )
                conv_state.copy_(new_conv_state)
            mixed_qkv = F.conv1d(
                mixed_qkv, conv_weight, conv_bias,
                padding=self.conv1d.padding, groups=self.conv1d.groups,
            )
            mixed_qkv = F.silu(mixed_qkv[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if cu_seqlens is not None:
            # FLA treats the physical batch-one tensor as N logical sequences and
            # returns one final recurrent state for every cu_seqlens segment.
            q = query.reshape(1, batch_size * seq_len, *query.shape[2:])
            k = key.reshape(1, batch_size * seq_len, *key.shape[2:])
            v = value.reshape(1, batch_size * seq_len, *value.shape[2:])
            g_f = g.reshape(1, batch_size * seq_len, *g.shape[2:])
            beta_f = beta.reshape(1, batch_size * seq_len, *beta.shape[2:])
            core_attn_out, last_recurrent_state = chunk_rule(
                q, k, v, g=g_f, beta=beta_f, initial_state=None,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens.to(torch.long),
            )
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, *core_attn_out.shape[2:])
        elif not use_precomputed_states:
            core_attn_out, last_recurrent_state = chunk_rule(
                query, key, value, g=g, beta=beta, initial_state=None, output_final_state=cache is not None, use_qk_l2norm_in_kernel=True
            )
        else:
            core_attn_out, last_recurrent_state = recurrent_rule(
                query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=cache is not None, use_qk_l2norm_in_kernel=True
            )

        if cache is not None and last_recurrent_state is not None:
            cache.linear_recurrent_states[self.layer_idx].copy_(last_recurrent_state)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        return self.out_proj(core_attn_out), cache

class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_type, layer_idx):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "full_attention":
            self.self_attn = GroupedQueryAttention(cfg, layer_idx)
        elif layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(cfg, layer_idx)
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

        self.mlp = FeedForward(cfg)
        self.input_layernorm = RMSNorm(cfg.emb_dim, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.emb_dim, eps=cfg.rms_norm_eps)

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None, cu_seqlens=None, max_seqlen=None):
        shortcut = x
        x = self.input_layernorm(x)
        token_mixer = self.self_attn if self.layer_type == "full_attention" else self.linear_attn
        x, next_cache = token_mixer(x, mask=mask, cos=cos, sin=sin, start_pos=start_pos, cache=cache,
                                    cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        x = x + shortcut

        shortcut = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = x + shortcut
        return x, next_cache

class Qwen3_5Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        embedding = (
            nn.Embedding(config.vocab_size, config.emb_dim)
            if config.gemma_embedding_dim is None
            else GemmaInputEmbedding(config.vocab_size, config.gemma_embedding_dim, config.emb_dim)
        )
        self.transformer = nn.ModuleDict({
            "wte": embedding,
            "h": nn.ModuleList([TransformerBlock(config, config.layer_types[i], i) for i in range(config.n_layers)]),
        })
        self.final_norm = RMSNorm(config.emb_dim, eps=config.rms_norm_eps)
        self.lm_head = Linear(config.emb_dim, config.vocab_size, bias=False)

        cos, sin = compute_rope_params(
            head_dim=config.head_dim,
            theta_base=config.rope_base,
            context_length=config.context_length,
            partial_rotary_factor=config.partial_rotary_factor,
            dtype=COMPUTE_DTYPE,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.use_gradient_checkpointing = False
        self.gradient_checkpointing_interval = 1
        self.logit_softcap = 0.0  # set via model.logit_softcap = N after load
        self.assistant_only_lm_head = False
        self.linear_cross_entropy_backend = "torch"
        self.liger_linear_cross_entropy = None
        self.trace_fused_loss = False

        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)

    def set_linear_cross_entropy_backend(self, backend, softcap=0.0):
        """Configure the optional fused training loss without changing inference."""
        if backend not in {"auto", "torch", "liger"}:
            raise ValueError("linear cross entropy backend must be auto, torch, or liger")
        if backend == "auto":
            backend = (
                "liger"
                if HAS_LIGER_KERNEL and self.get_device().type == "cuda"
                else "torch"
            )
        if backend == "liger" and not HAS_LIGER_KERNEL:
            raise ImportError(
                "Liger Kernel is required for --linear-cross-entropy-backend=liger. "
                "Install it with `pip install liger-kernel`."
            ) from LIGER_KERNEL_IMPORT_ERROR

        self.linear_cross_entropy_backend = backend
        self.logit_softcap = softcap
        self.liger_linear_cross_entropy = None
        if backend == "liger":
            softcap = softcap if softcap > 0 else None
            self.liger_linear_cross_entropy = nn.ModuleDict({
                reduction: LigerFusedLinearCrossEntropyLoss(
                    ignore_index=-1,
                    reduction=reduction,
                    softcap=softcap,
                )
                for reduction in ("mean", "sum", "none")
            })
        print0(f"Qwen linear cross entropy backend: {backend}")

    @torch.no_grad()
    def prepare_for_checkpoint_load(self):
        """Restore nonpersistent rotary buffers after loading from meta."""
        with torch.device(self.cos.device):
            cos, sin = compute_rope_params(
                head_dim=self.config.head_dim,
                theta_base=self.config.rope_base,
                context_length=self.config.context_length,
                partial_rotary_factor=self.config.partial_rotary_factor,
                dtype=self.cos.dtype,
            )
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def enable_gradient_checkpointing(self):
        self.use_gradient_checkpointing = True

    def set_gradient_checkpointing_interval(self, interval):
        """Checkpoint every Nth transformer block, starting at block zero."""
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError("gradient checkpointing interval must be a positive integer")
        self.gradient_checkpointing_interval = interval

    def get_device(self):
        return self.transformer.wte.weight.device

    def supports_packed_prefill(self):
        """Whether exact packed inference kernels are usable on this device."""
        return HAS_FLA and HAS_FLA_CONV and self.get_device().type == "cuda"

    def create_kv_cache(self, batch_size, seq_len, dtype):
        """Allocate this model's inference state behind the generic cache API."""
        return Qwen3_5Cache(
            batch_size=batch_size,
            num_heads=self.config.n_kv_groups,
            seq_len=seq_len,
            head_dim=self.config.head_dim,
            num_layers=self.config.n_layers,
            device=self.get_device(),
            dtype=dtype,
            config=self.config,
        )

    def get_inference_cache_spec(self):
        """Describe heterogeneous state without choosing a runtime layout."""
        key_dim = self.config.linear_key_head_dim * self.config.linear_num_key_heads
        value_dim = self.config.linear_value_head_dim * self.config.linear_num_value_heads
        conv_dim = 2 * key_dim + value_dim
        layers = []
        for layer_idx, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                layers.append(LayerCacheSpec(
                    layer_idx=layer_idx,
                    kind="paged_kv",
                    num_kv_heads=self.config.n_kv_groups,
                    key_head_dim=self.config.head_dim,
                    value_head_dim=self.config.head_dim,
                ))
            elif layer_type == "linear_attention":
                layers.append(LayerCacheSpec(
                    layer_idx=layer_idx,
                    kind="recurrent",
                    recurrent_shape=(
                        self.config.linear_num_value_heads,
                        self.config.linear_key_head_dim,
                        self.config.linear_value_head_dim,
                    ),
                    recurrent_dtype=torch.float32,
                    convolution_shapes=((
                        conv_dim,
                        self.config.linear_conv_kernel_dim - 1,
                    ),),
                ))
            else:
                raise ValueError(f"unsupported inference layer type: {layer_type}")
        return ModelCacheSpec(tuple(layers), activation_dtype=COMPUTE_DTYPE)

    def estimate_flops(self, global_batch_size, seq_len):
        # Estimation from: https://docs.nvidia.com/nemo/automodel/0.4.0/_modules/nemo_automodel/components/utils/flops_utils.html#qwen3_5_flops
        attention_heads = self.config.n_heads
        head_dim = self.config.head_dim
        query_groups = self.config.n_kv_groups

        hs = self.config.emb_dim
        query_projection_to_hidden_size_ratio = (head_dim * attention_heads) / hs
        # --- Standard (full) attention flops per layer ---
        # Qwen3.5 uses gated attention: Q proj outputs 2x (query + gate), applied as sigmoid(gate)*attn
        
        causal_self_attn = True
        q_gate_multiplier = 2
        full_attn_per_layer = (
            6
            * global_batch_size
            * hs
            * hs
            * query_projection_to_hidden_size_ratio
            * (
                (query_groups / attention_heads * 2 + q_gate_multiplier)  # QKV gemm (Q is 2x with gate)
                                                                          # K, V the hidden size is divided 
                                                                          # by attention_heads, because of 
                                                                          # grouped query, multiply by query_groups,
                                                                          # *2 by Key and Value
                + (seq_len / hs * 2 * (0.5 if causal_self_attn else 1))   # attention BMM (seq_len**2 * head_dim, cancel 
                                                                          # out 1 hs; *2 for QK and AV
                + 1                                                       # output proj gemm
            )
        )

        # --- GDN (linear attention) flops per layer ---
        qk_dim = self.config.linear_key_head_dim * self.config.linear_num_key_heads
        v_dim = self.config.linear_value_head_dim * self.config.linear_num_value_heads
        linear_num_value_heads = self.config.linear_num_value_heads
        linear_conv_kernel_dim = self.config.linear_conv_kernel_dim
        linear_value_head_dim = self.config.linear_value_head_dim

        gdn_attn_per_layer = (
            6
            * global_batch_size
            *
            (
                hs * (2 * qk_dim + 2 * v_dim + 2 * linear_num_value_heads) # Cost for: in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
                + linear_conv_kernel_dim * (2 * qk_dim + v_dim) # cost for conv1d
                + linear_num_value_heads * (linear_value_head_dim**2) * 4 # Cost noted in recurrent gated delta rule implementation above
                + hs * v_dim # output projection
            )
        )

        # Total attention flops
        num_full_attn_layers = sum(1 for t in self.config.layer_types if t == "full_attention")
        num_gdn_layers = sum(1 for t in self.config.layer_types if t == "linear_attention")
        # Both estimates above are per query position across the batch. The
        # sequence length inside the attention BMM counts keys per query.
        attention_flops = seq_len * (
            full_attn_per_layer * num_full_attn_layers + gdn_attn_per_layer * num_gdn_layers
        )

        # Dense MLP
        layers = self.config.n_layers
        gated_linear_multiplier = 2  # SwiGLU: gate + up projections
        ffn_hs = self.config.hidden_dim
        mlp_flops = 6 * global_batch_size * layers * seq_len * hs * (1 + gated_linear_multiplier) * ffn_hs # calculation of FeedForward (silu is negligible compared to the linear layers)

        # --- Vocab flops ---
        vocab_size = self.config.vocab_size
        vocab_flops = 6 * global_batch_size * seq_len * hs * vocab_size
        # --- MTP flops ---
        # mtp_num_layers = self.config.mtp_num_hidden_layers
        # mtp_flops = 0
        # We didn't implement MTP in this version, but if we did, the main additional cost would be:
        # if mtp_num_layers > 0:
        #     # Embedding projection per MTP layer: 2*hs -> hs
        #     mtp_flops += 6 * global_batch_size * seq_len * hs * 2 * hs * mtp_num_layers
        #     # MTP layers reuse the last transformer layer pattern (assumed full attention)
        #     mtp_flops += full_attn_per_layer * mtp_num_layers
        #     # For dense model
        #     # MTP MLP (same as main model's last layer)
        #     mtp_mlp_per_layer = 6 * global_batch_size * seq_len * hs * (1 + gated_linear_multiplier) * ffn_hs
        #     mtp_flops += mtp_mlp_per_layer * mtp_num_layers
        #     # Vocab projection per MTP layer
        #     mtp_flops += 6 * global_batch_size * seq_len * hs * vocab_size * mtp_num_layers

        return attention_flops + mlp_flops + vocab_flops

        
    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        lm_head = self.lm_head.weight.numel() if hasattr(self, 'lm_head') else wte
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.final_norm.weight.numel()
        return {
            'wte': wte,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': sum(p.numel() for p in self.parameters()),
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5, use_muon=True, state_offload=False):
        # Based on nanochat optimization setup
        model_dim = self.config.emb_dim
        ddp, rank, local_rank, world_size = get_dist_info()

        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())

        # All other params (transformer blocks and final norm)
        other_params = list(self.transformer.h.parameters()) + list(self.final_norm.parameters())

        matrix_params = [p for p in other_params if p.ndim == 2]
        nd_params = [p for p in other_params if p.ndim > 2] # For qwen3.5, these are mostly the conv1d weights in the linear attention blocks
        scalar_params = [p for p in other_params if p.ndim < 2]

        dmodel_lr_scale = (model_dim / 1024) ** -0.5

        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=scalar_params, lr=scalar_lr * dmodel_lr_scale, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=nd_params, lr=matrix_lr * dmodel_lr_scale, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay),
        ]
        if use_muon:
            for shape in sorted({p.shape for p in matrix_params}):
                group_params = [p for p in matrix_params if p.shape == shape]
                param_groups.append(dict(
                    kind='muon', params=group_params, lr=matrix_lr,
                    momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
                ))
        else:
            param_groups.append(dict(
                kind='adamw', params=matrix_params, lr=matrix_lr,
                betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay,
            ))

        Factory = DistMuonAdamW if ddp else MuonAdamW
        optimizer = Factory(param_groups, state_offload=state_offload)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    @torch.no_grad()
    def init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, (nn.Linear, Linear)):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif hasattr(m, 'dt_bias'):
                # DeltaNet specific
                if hasattr(m.dt_bias, 'data'):
                    torch.nn.init.zeros_(m.dt_bias)
                if hasattr(m, 'A_log'):
                    torch.nn.init.normal_(m.A_log, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                cu_seqlens=None, position_ids=None, logit_positions=None,
                return_hidden_states=False, hidden_states_only=False):
        """Run the model and optionally project only selected positions.

        ``logit_positions`` does not constrain generation: it only avoids the
        expensive vocabulary projection for prompt positions whose logits the
        caller will discard. Pass an integer for one shared position or a
        ``(B,)`` tensor for one position per batch row.
        ``hidden_states_only`` returns the normalized states before projection.
        """
        B, T = idx.size()
        if targets is not None and hidden_states_only:
            raise ValueError("hidden_states_only cannot be used when targets are provided")
        if targets is not None and logit_positions is not None:
            raise ValueError("logit_positions cannot be used when targets are provided")
        if kv_cache is None or position_ids is not None:
            T0 = 0
        else:
            T0 = kv_cache.get_pos()
        if position_ids is not None:
            # Packed/block-diagonal: per-token RoPE positions that reset per segment.
            cos_sin = (self.cos[position_ids], self.sin[position_ids])
        else:
            cos_sin = (self.cos[T0:T0+T], self.sin[T0:T0+T])

        # Longest segment length, needed by FA3 varlen (CPU sync; SFT runs uncompiled).
        max_seqlen = None
        if cu_seqlens is not None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)

        checkpoint_blocks = self.use_gradient_checkpointing and self.training and kv_cache is None
        for layer_idx, block in enumerate(self.transformer.h):
            if checkpoint_blocks and layer_idx % self.gradient_checkpointing_interval == 0:
                x, _ = gradient_checkpoint(
                    block, x, None, cos_sin[0], cos_sin[1], T0, None, cu_seqlens, max_seqlen,
                    use_reentrant=False,
                )
            else:
                x, _ = block(x, mask=None, cos=cos_sin[0], sin=cos_sin[1], start_pos=T0, cache=kv_cache,
                             cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)

        if kv_cache is not None and cu_seqlens is not None:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(
                device=kv_cache.cache_seqlens.device,
                dtype=kv_cache.cache_seqlens.dtype,
            )
            if lengths.shape != kv_cache.cache_seqlens.shape:
                raise ValueError("packed sequence count must match cache batch size")
            kv_cache.cache_seqlens.copy_(lengths)
            kv_cache.has_previous_state = True
        elif kv_cache is not None:
            # Advance once per model call, independent of which layer type is last.
            kv_cache.advance(T)
        
        x = self.final_norm(x)
        if logit_positions is not None:
            if cu_seqlens is not None and B == 1 and not isinstance(logit_positions, int):
                x = x[0, logit_positions].unsqueeze(1)
            elif isinstance(logit_positions, int):
                x = x[:, logit_positions, :].unsqueeze(1)
            else:
                if logit_positions.shape != (B,):
                    raise ValueError("logit_positions must have shape (batch_size,)")
                batch_indices = torch.arange(B, device=x.device)
                x = x[batch_indices, logit_positions].unsqueeze(1)
        if hidden_states_only:
            return x
        if targets is not None and self.linear_cross_entropy_backend == "liger":
            if loss_reduction not in self.liger_linear_cross_entropy:
                raise ValueError("loss_reduction must be mean, sum, or none")
            hidden_2d = x.reshape(-1, x.shape[-1])
            # The fused loss calls F.linear directly, whereas our ordinary
            # Linear wrapper converts its weight to the activation dtype.
            head_weight = self.lm_head.weight.to(dtype=hidden_2d.dtype)
            return self._fused_linear_cross_entropy(
                head_weight,
                hidden_2d,
                targets.reshape(-1),
                loss_reduction,
            )

        hidden_states = x
        logits = self.project_logits(hidden_states)
        
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        if return_hidden_states:
            return logits, hidden_states
        return logits

    @torch.compiler.disable
    def _fused_linear_cross_entropy(self, head_weight, hidden_states, targets, reduction):
        # Liger reads the valid-token count with Tensor.item() inside its fused op.
        with torch.cuda.nvtx.range("model/liger_loss") if self.trace_fused_loss else nullcontext():
            loss_fn = self.liger_linear_cross_entropy[reduction]
            if not self.assistant_only_lm_head:
                return loss_fn(head_weight, hidden_states, targets)

            # Targets have already been shifted. Keep full attention and gather
            # only at the output layer. Autograd scatters gradients back to x.
            positions = (targets != -1).nonzero(as_tuple=True)[0]
            if positions.numel() == targets.numel():
                return loss_fn(head_weight, hidden_states, targets)
            if positions.numel() == 0:
                # Keep both gradients connected for ranks with no local labels.
                if reduction == "mean":
                    return loss_fn(head_weight, hidden_states, targets)
                zero = hidden_states[:0].float().sum() + head_weight[:0].float().sum()
                return zero.expand_as(targets) if reduction == "none" else zero
            loss = loss_fn(head_weight, hidden_states.index_select(0, positions),
                           targets.index_select(0, positions))
            if reduction == "none":
                return loss.new_zeros(targets.shape).index_copy(0, positions, loss)
            return loss

    def profiling_modules(self):
        yield self.transformer.wte, "model/embedding"
        for block in self.transformer.h:
            if block.layer_type == "full_attention":
                yield block.self_attn, "model/full_attention"
            else:
                yield block.linear_attn, "model/gated_deltanet"
            yield block.mlp, "model/mlp"

    def project_logits(self, hidden_states):
        """Apply the model-specific output transformation."""
        logits = self.lm_head(hidden_states)
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits
