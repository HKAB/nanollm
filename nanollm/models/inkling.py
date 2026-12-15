"""Text-only Inkling 2 Loop with configurable sparse experts."""

from dataclasses import dataclass, field
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from nanollm.common import COMPUTE_DTYPE
from .ling import Ling3Model, Linear, RMSNorm


INKLING_ARCHITECTURE = "InklingMoeForCausalLM"


@dataclass
class InklingConfig:
    vocab_size: int = 200058
    context_length: int = 2048
    emb_dim: int = 1024
    n_layers: int = 16
    n_heads: int = 8
    n_kv_groups: int = 2
    head_dim: int = 128
    num_experts: int = 48
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 896
    block_size: int = 4
    core_start: int = 4
    core_end: int = 12
    num_passes: int = 3
    loop_gate_rank: int = 64
    sliding_window: int = 1024
    conv_kernel_size: int = 4
    d_rel: int = 16
    rel_extent: int = 1024
    rms_norm_eps: float = 1e-6
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    log_scaling_floor: int = 8192
    log_scaling_alpha: float = 0.1
    route_scale: float | None = None
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    logit_softcap: float = 30.0
    architectures: list[str] = field(default_factory=lambda: [INKLING_ARCHITECTURE])

    def __post_init__(self):
        sizes = (self.vocab_size, self.context_length, self.emb_dim, self.n_layers, self.n_heads,
                 self.n_kv_groups, self.head_dim, self.moe_intermediate_size, self.block_size,
                 self.num_passes, self.loop_gate_rank, self.sliding_window, self.conv_kernel_size,
                 self.d_rel, self.rel_extent, self.log_scaling_floor)
        if min(sizes) < 1:
            raise ValueError("Inkling sizes must be positive")
        if not 0 < self.core_start < self.core_end < self.n_layers or any(
            i % self.block_size for i in (self.core_start, self.core_end, self.n_layers)
        ):
            raise ValueError("Inkling requires block-aligned prelude, core and coda")
        if self.n_heads % self.n_kv_groups:
            raise ValueError("Query heads must be a multiple of KV heads")
        if not 1 <= self.num_experts_per_tok < self.num_experts:
            raise ValueError("Inkling requires sparse top-k expert routing")
        if min(self.qk_clip, self.rel_clip, self.mlp_gate_softcap, self.mlp_up_softcap) <= 0:
            raise ValueError("Inkling clipping and MLP softcaps must be positive")
        if self.route_scale is not None and self.route_scale <= 0:
            raise ValueError("Inkling route scale must be positive")
        if self.architectures != [INKLING_ARCHITECTURE]:
            raise ValueError("Invalid Inkling MoE architecture name")

    @property
    def execution_depth(self):
        return self.n_layers + (self.num_passes - 1) * (self.core_end - self.core_start)


def rms(x):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)


def clip(x, limit):
    return x * (limit / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)


def mix_residuals(queries, partial, completed):
    states = rms(torch.stack((*completed, partial), dim=-2))
    scores = (queries.float() @ states.transpose(-1, -2)) / sqrt(states.shape[-1])
    return (scores.softmax(dim=-1) @ states).to(partial.dtype)


class MessageGate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.down = Linear(2 * cfg.emb_dim, cfg.loop_gate_rank, bias=False)
        self.forget = Linear(cfg.loop_gate_rank, cfg.emb_dim, bias=False)
        self.message = Linear(cfg.loop_gate_rank, cfg.emb_dim, bias=False)

    def forward(self, x, message):
        hidden = self.down(torch.cat((rms(x), rms(message)), dim=-1))
        return ((1 - self.forget(hidden).tanh()) * x + self.message(hidden).tanh() * message).to(x.dtype)


class ShortConvolution(nn.Module):
    def __init__(self, channels, kernel, *, hidden_size=None, heads=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, kernel))
        self.dynamic = Linear(hidden_size, heads * kernel, bias=False) if heads is not None else None
        self.heads = heads

    def forward(self, x, segments, source=None):
        channels, kernel = self.weight.shape
        if self.dynamic is None and segments is None:
            convolved = F.conv1d(
                x.float().transpose(1, 2), self.weight.float().unsqueeze(1),
                padding=kernel - 1, groups=channels,
            )[..., :x.size(1)].transpose(1, 2)
            return ((x + convolved) / sqrt(kernel + 1)).to(x.dtype)
        windows = F.pad(x.float(), (0, 0, kernel - 1, 0)).unfold(1, kernel, 1)
        if segments is not None:
            past = F.pad(segments, (kernel - 1, 0), value=-1).unfold(1, kernel, 1)
            windows = windows * (past == segments[..., None]).unsqueeze(-2)
        if self.dynamic is None:
            convolved = (windows * self.weight.float()).sum(dim=-1)
            return ((x + convolved) / sqrt(kernel + 1)).to(x.dtype)
        windows = windows.unflatten(-2, (self.heads, channels // self.heads)).flip(-1)
        static = self.weight.float().unflatten(0, (self.heads, channels // self.heads))
        dynamic = self.dynamic(source).float().unflatten(-1, (self.heads, kernel)).unsqueeze(-2)
        convolved = (windows * (static + dynamic)).sum(dim=-1).flatten(-2)
        return ((x + convolved) / sqrt(2 * kernel + 1)).to(x.dtype)


class InklingAttention(nn.Module):
    def __init__(self, cfg, local):
        super().__init__()
        self.cfg = cfg
        self.use_sdpa = False
        self.local = local
        width = cfg.n_heads * cfg.head_dim
        kv = cfg.n_kv_groups * cfg.head_dim
        self.q_proj = Linear(cfg.emb_dim, width, bias=False)
        self.k_proj = Linear(cfg.emb_dim, kv, bias=False)
        self.v_proj = Linear(cfg.emb_dim, kv, bias=False)
        self.o_proj = Linear(width, cfg.emb_dim, bias=False)
        self.output_gate = Linear(cfg.emb_dim, width, bias=False)
        self.sink_proj = Linear(cfg.emb_dim, cfg.n_heads, bias=False)
        self.rel_proj = Linear(cfg.emb_dim, cfg.n_heads * cfg.d_rel, bias=False)
        self.rel_basis = nn.Parameter(torch.empty(cfg.d_rel, cfg.sliding_window if local else cfg.rel_extent))
        self.q_scale = nn.Parameter(torch.ones(cfg.n_heads, cfg.head_dim))
        self.rel_scale = nn.Parameter(torch.ones(cfg.n_heads, cfg.d_rel))
        dynamic = {} if local else dict(hidden_size=cfg.emb_dim, heads=cfg.n_kv_groups)
        self.k_conv = ShortConvolution(kv, cfg.conv_kernel_size, **dynamic)
        self.v_conv = ShortConvolution(kv, cfg.conv_kernel_size, **dynamic)

    def forward(self, q_input, k_input, v_input, positions, segments):
        cfg = self.cfg
        q = self.q_proj(q_input).unflatten(-1, (cfg.n_heads, cfg.head_dim))
        k = self.k_conv(self.k_proj(k_input), segments, k_input).unflatten(-1, (cfg.n_kv_groups, cfg.head_dim))
        v = self.v_conv(self.v_proj(v_input), segments, v_input).unflatten(-1, (cfg.n_kv_groups, cfg.head_dim))
        rel = self.rel_proj(q_input).unflatten(-1, (cfg.n_heads, cfg.d_rel))
        q = clip(q.float() * self.q_scale, cfg.qk_clip)
        rel = clip(rel.float() * self.rel_scale, cfg.rel_clip)
        if not self.local:
            scale = 1 + cfg.log_scaling_alpha * ((positions + 1).float() / cfg.log_scaling_floor).clamp_min(1).log()
            q = q * scale[..., None, None]
            rel = rel * scale[..., None, None]
        q = q.to(q_input.dtype).transpose(1, 2)
        groups = cfg.n_heads // cfg.n_kv_groups
        k = clip(k.float(), cfg.qk_clip).to(q.dtype).transpose(1, 2).repeat_interleave(groups, dim=1)
        v = rms(v).to(q.dtype).transpose(1, 2).repeat_interleave(groups, dim=1)
        rel = (rel.to(q.dtype) @ self.rel_basis.to(q.dtype)).transpose(1, 2)
        sinks = self.sink_proj(q_input).transpose(1, 2).unsqueeze(-1)

        attend = self._attend_sdpa if self.use_sdpa else self._attend
        out = attend(q, k, v, rel, sinks, segments)
        return self.o_proj((out.float() * self.output_gate(q_input).float().sigmoid()).to(out.dtype))

    @torch.compiler.disable
    def _attend_sdpa(self, q, k, v, rel, sinks, segments):
        # A zero key/value with the sink logit as bias contributes only to the
        # softmax denominator. Keep relative bias differentiable for training.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        length = q.size(2)
        offsets = torch.arange(length, device=q.device)
        chunks = []
        # Bound bias storage per call for longer contexts and narrow windows.
        tile = min(1024, self.cfg.sliding_window) if self.local else 1024
        backend = SDPBackend.EFFICIENT_ATTENTION if q.is_cuda else SDPBackend.MATH
        with sdpa_kernel(backend):
            for start in range(0, length, tile):
                end = min(start + tile, length)
                left = max(0, start - self.cfg.sliding_window + 1) if self.local else 0
                distance = offsets[start:end, None] - offsets[None, left:end]
                extent = rel.size(-1)
                indices = distance.clamp(0, extent - 1).expand(*q.shape[:2], -1, -1)
                bias = rel[:, :, start:end].gather(-1, indices).masked_fill(distance >= extent, 0)
                keep = distance >= 0
                if self.local:
                    keep = keep & (distance < self.cfg.sliding_window)
                if segments is not None:
                    keep = keep & (segments[:, None, start:end, None] == segments[:, None, None, left:end])
                bias = torch.cat((bias.masked_fill(~keep, -torch.inf), sinks[:, :, start:end]), -1)
                # Efficient SDPA requires aligned row strides for a trainable bias.
                width = bias.size(-1)
                bias = F.pad(bias, (0, -width % 16))[..., :width]
                chunks.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], F.pad(k[:, :, left:end], (0, 0, 0, 1)),
                    F.pad(v[:, :, left:end], (0, 0, 0, 1)), attn_mask=bias,
                ))
        return torch.cat(chunks, dim=2).transpose(1, 2).flatten(-2)

    @torch.compiler.disable
    def _attend(self, q, k, v, rel, sinks, segments):
        # Keep signed distance indexing outside Inductor's symbolic stride simplifier.
        # Limit the score tile size and the keys seen by sliding layers.
        cfg = self.cfg
        length = q.size(2)
        offsets = torch.arange(length, device=q.device)
        chunks = []
        for start in range(0, length, 128):
            end = min(start + 128, length)
            left = max(0, start - cfg.sliding_window + 1) if self.local else 0
            distance = offsets[start:end, None] - offsets[None, left:end]
            extent = rel.shape[-1]
            bias = rel[:, :, start:end, :].gather(
                -1, distance.clamp(0, extent - 1).expand(q.size(0), cfg.n_heads, -1, -1)
            ).masked_fill((distance < 0) | (distance >= extent), 0)
            keep = distance >= 0
            if self.local:
                keep = keep & (distance < cfg.sliding_window)
            if segments is not None:
                same = segments[:, start:end, None] == segments[:, None, left:end]
                keep = keep & same.unsqueeze(1)
            scores = q[:, :, start:end] @ k[:, :, left:end].transpose(-1, -2)
            scores = (scores / sqrt(cfg.head_dim) + bias).masked_fill(~keep, -torch.inf)
            probs = torch.cat((scores, sinks[:, :, start:end]), dim=-1).softmax(-1, dtype=torch.float32)
            chunks.append(probs[..., :-1].to(q.dtype) @ v[:, :, left:end])
        return torch.cat(chunks, dim=2).transpose(1, 2).flatten(-2)


class InklingMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.grouped_mm = None
        self.gate = Linear(cfg.emb_dim, cfg.num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        self.gate_up_proj = nn.Parameter(torch.empty(cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.emb_dim))
        self.down_proj = nn.Parameter(torch.empty(cfg.num_experts, cfg.emb_dim, cfg.moe_intermediate_size))

    def forward(self, x):
        flat = x.flatten(0, 1)
        scores = F.linear(flat.float(), self.gate.weight.float()).sigmoid()
        indices = (scores + self.expert_bias).topk(self.cfg.num_experts_per_tok, dim=-1, sorted=False).indices
        weights = scores.gather(-1, indices)
        scale = self.cfg.route_scale or self.cfg.num_experts_per_tok
        weights = scale * weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        if self.grouped_mm is not None:
            result = self._forward_grouped(flat, indices, weights)
        else:
            result = self._forward_torch(flat, indices, weights)
        return result.reshape_as(x)

    def _activate(self, gate_up):
        gate, up = gate_up.float().chunk(2, dim=-1)
        gate_cap, up_cap = self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap
        return (gate_cap * (gate / gate_cap).tanh() * gate.sigmoid() *
                up_cap * (up / up_cap).tanh()).to(gate_up.dtype)

    @torch.compiler.disable
    def _project_grouped(self, inputs, weight, offsets):
        # Keep the variable-size expert GEMM opaque. Routing, the softcapped
        # activation and the weighted merge can still fuse under torch.compile.
        return self.grouped_mm(inputs, weight.to(inputs.dtype).transpose(1, 2), offs=offsets)

    def _forward_grouped(self, flat, indices, weights):
        # Like Ling's grouped path, permute once and run one GEMM per projection.
        # Sort flattened (token, route slot) pairs so repeated expert IDs form groups.
        expert_ids = indices.flatten()
        order = expert_ids.argsort()
        rows = order // indices.size(-1)
        counts = expert_ids.new_zeros(self.cfg.num_experts, dtype=torch.int32)
        counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids, dtype=torch.int32))
        offsets = counts.cumsum(0, dtype=torch.int32)
        inputs = flat.index_select(0, rows)
        gate_up = self._project_grouped(inputs, self.gate_up_proj, offsets)
        out = self._project_grouped(self._activate(gate_up), self.down_proj, offsets)
        combined = torch.zeros_like(flat, dtype=torch.float32)
        combined.index_add_(0, rows, out.float() * weights.flatten()[order, None])
        return combined.to(flat.dtype)

    @torch.compiler.disable
    def _forward_torch(self, flat, indices, weights):
        result = torch.zeros_like(flat, dtype=torch.float32)
        for expert, (gate_up_weight, down_weight) in enumerate(zip(
            self.gate_up_proj.unbind(), self.down_proj.unbind()
        )):
            rows, slots = torch.where(indices == expert)
            if rows.numel() == 0:
                continue
            hidden = self._activate(F.linear(flat[rows], gate_up_weight.to(flat.dtype)))
            out = F.linear(hidden, down_weight.to(flat.dtype))
            result.index_add_(0, rows, out.float() * weights[rows, slots, None])
        return result.to(flat.dtype)


class InklingBlock(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.boundary = layer_idx % cfg.block_size == 0
        self.local = (layer_idx + 1) % cfg.block_size != 0
        self.attn = InklingAttention(cfg, self.local)
        self.mlp = InklingMoE(cfg)
        self.attn_conv = ShortConvolution(cfg.emb_dim, cfg.conv_kernel_size)
        self.mlp_conv = ShortConvolution(cfg.emb_dim, cfg.conv_kernel_size)
        norm_count = 1 if self.local else 3
        self.attention_query = nn.Parameter(torch.zeros(norm_count, cfg.emb_dim)) if layer_idx else None
        self.mlp_query = nn.Parameter(torch.zeros(1, cfg.emb_dim))
        self.attn_norms = nn.ModuleList(RMSNorm(cfg.emb_dim, eps=cfg.rms_norm_eps) for _ in range(norm_count))
        self.mlp_norm = RMSNorm(cfg.emb_dim, eps=cfg.rms_norm_eps)
        if cfg.core_start <= layer_idx < cfg.core_end:
            self.message_gates = nn.ModuleList(MessageGate(cfg) for _ in range(4))

    def forward(self, x, completed, positions, segments, message_queries=None, previous=None):
        messages = None if previous is None else mix_residuals(message_queries, previous[-1], previous[:-1]).unbind(-2)
        states = (x,) if self.attention_query is None else mix_residuals(self.attention_query, x, completed).unbind(-2)
        states = states * 3 if len(states) == 1 else states
        if messages is not None:
            states = tuple(gate(state, msg) for gate, state, msg in zip(self.message_gates, states, messages))
        inputs = tuple(self.attn_norms[0 if self.local else i](state) for i, state in enumerate(states))
        update = self.attn_conv(self.attn(*inputs, positions, segments), segments)
        if self.boundary:
            completed = (*completed, x)
            x = update
        else:
            x = x.float() + update.float()
        mlp_input = mix_residuals(self.mlp_query, x, completed).squeeze(-2)
        if messages is not None:
            mlp_input = self.message_gates[3](mlp_input, messages[3])
        mlp_input = self.mlp_norm(mlp_input).to(update.dtype)
        mlp_update = self.mlp_conv(self.mlp(mlp_input), segments)
        return (x.float() + mlp_update.float()).to(update.dtype), completed


class InklingModel(nn.Module):
    # Same embedding/head/body parameter groups as Ling, including 3D expert banks.
    setup_optimizer = Ling3Model.setup_optimizer
    enable_gradient_checkpointing = Ling3Model.enable_gradient_checkpointing
    set_gradient_checkpointing_interval = Ling3Model.set_gradient_checkpointing_interval

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.emb_dim),
            "h": nn.ModuleList(InklingBlock(config, i) for i in range(config.n_layers)),
        })
        self.final_norm = RMSNorm(config.emb_dim, eps=config.rms_norm_eps)
        self.final_norm.register_parameter("residual_query", nn.Parameter(torch.zeros(1, config.emb_dim)))
        # Store core-only parameters with the blocks for optimizer grouping.
        for block in self.transformer.h[config.core_start:config.core_end]:
            block.register_parameter("message_queries", nn.Parameter(torch.zeros(4, config.emb_dim)))
        # The optimizer groups the layers and final norm, so keep the embedding norm there.
        self.transformer.h[0].embedding_norm = RMSNorm(config.emb_dim, eps=config.rms_norm_eps)
        self.lm_head = Linear(config.emb_dim, config.vocab_size, bias=False)
        self.logit_softcap = config.logit_softcap
        self.linear_cross_entropy_backend = "torch"
        self.use_gradient_checkpointing = False
        self.gradient_checkpointing_interval = 1
        self.gradient_checkpointing_count = 1

    @torch.no_grad()
    def init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding, ShortConvolution)):
                module.weight.normal_(std=0.02)
            if isinstance(module, RMSNorm):
                module.weight.fill_(1)
            if isinstance(module, InklingAttention):
                module.rel_basis.normal_(std=0.02)
                module.q_scale.fill_(1)
                module.rel_scale.fill_(1)
            if isinstance(module, InklingMoE):
                module.gate_up_proj.normal_(std=0.02)
                module.down_proj.normal_(std=0.02)
                module.expert_bias.zero_()
        # Modules are visited before their children, so zero the gate outputs after linear initialization.
        for block in self.transformer.h:
            for name in ("attention_query", "mlp_query", "message_queries"):
                query = getattr(block, name, None)
                if query is not None:
                    query.zero_()
            for gate in getattr(block, "message_gates", ()):
                gate.forget.weight.zero_()
                gate.message.weight.zero_()
        self.final_norm.residual_query.zero_()

    def set_moe_backend(self, backend):
        if backend not in ("auto", "torch", "grouped_mm"):
            raise ValueError("Inkling MoE backend must be auto, torch or grouped_mm")
        grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
        device = self.get_device()
        supported = (
            grouped_mm is not None and device.type == "cuda" and COMPUTE_DTYPE == torch.bfloat16
            and torch.cuda.get_device_capability(device)[0] >= 9
            and self.config.emb_dim % 8 == 0 and self.config.moe_intermediate_size % 8 == 0
        )
        if backend == "grouped_mm" and not supported:
            raise ValueError("Inkling grouped_mm requires a Hopper-or-newer CUDA GPU, BF16, grouped GEMM support, and widths divisible by 8")
        use_grouped = supported and backend != "torch"
        for block in self.transformer.h:
            block.mlp.grouped_mm = grouped_mm if use_grouped else None
        return "grouped_mm" if use_grouped else "torch"

    def set_linear_cross_entropy_backend(self, backend, softcap=0.0):
        Ling3Model.set_linear_cross_entropy_backend(self, backend, softcap or self.config.logit_softcap)

    def profiling_modules(self):
        yield self.transformer.wte, "model/embedding"
        for block in self.transformer.h:
            yield block.attn, "model/local_attention" if block.local else "model/global_attention"
            yield block.mlp, "model/sparse_moe"
            yield block.attn_conv, "model/post_attention_conv"
            yield block.mlp_conv, "model/post_mlp_conv"

    def get_device(self):
        return self.transformer.wte.weight.device

    def num_scaling_params(self):
        cfg = self.config
        total = sum(p.numel() for p in self.parameters())
        expert = 3 * cfg.emb_dim * cfg.moe_intermediate_size
        active = total - cfg.n_layers * (cfg.num_experts - cfg.num_experts_per_tok) * expert
        core = self.transformer.h[cfg.core_start:cfg.core_end]
        active_core = sum(p.numel() for block in core for p in block.parameters())
        active_core -= len(core) * (cfg.num_experts - cfg.num_experts_per_tok) * expert
        message_params = sum(
            block.message_queries.numel() + sum(p.numel() for p in block.message_gates.parameters())
            for block in core
        )
        # The first visit has no previous-pass message.
        if cfg.num_passes == 1:
            active -= message_params
            loop_adjusted = active
        else:
            loop_adjusted = active + (cfg.num_passes - 1) * active_core - message_params
        return dict(total=total, active=active, loop_adjusted_active=loop_adjusted)

    def estimate_flops(self, global_batch_size, seq_len):
        cfg = self.config
        counts = self.num_scaling_params()
        global_visits = cfg.execution_depth // cfg.block_size
        window = min(seq_len, cfg.sliding_window)
        local_mean = window * (1 - (window - 1) / (2 * seq_len))
        attended = global_visits * (seq_len + 1) / 2 + (cfg.execution_depth - global_visits) * local_mean
        weights = counts["loop_adjusted_active"] - self.transformer.wte.weight.numel()
        return 6 * global_batch_size * seq_len * (weights + 2 * cfg.n_heads * cfg.head_dim * attended)

    def project_logits(self, hidden_states):
        logits = self.lm_head(hidden_states)
        if self.logit_softcap > 0:
            return self.logit_softcap * (logits / self.logit_softcap).tanh()
        return logits

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean", cu_seqlens=None,
                position_ids=None, logit_positions=None, return_hidden_states=False, hidden_states_only=False):
        if kv_cache is not None:
            raise ValueError("Inkling currently uses uncached inference")
        if targets is not None and (hidden_states_only or logit_positions is not None):
            raise ValueError("Training loss requires all logit positions")
        cfg = self.config
        batch, length = idx.shape
        if length > cfg.context_length:
            raise ValueError("Inkling input exceeds configured context length")
        offsets = torch.arange(length, device=idx.device)
        segments = None
        if cu_seqlens is not None:
            flat_offsets = torch.arange(batch * length, device=idx.device)
            ends = cu_seqlens[1:].to(device=idx.device, dtype=flat_offsets.dtype)
            flat_segments = torch.searchsorted(ends, flat_offsets, right=True)
            segments = flat_segments.reshape(batch, length)
            if position_ids is None:
                position_ids = (flat_offsets - cu_seqlens.to(idx.device)[flat_segments]).reshape(batch, length)
        positions = offsets.unsqueeze(0) if position_ids is None else position_ids
        blocks = self.transformer.h
        x = blocks[0].embedding_norm(self.transformer.wte(idx).to(COMPUTE_DTYPE))

        def run_layers(first, end, state, completed, visit, previous=None):
            for layer_idx in range(first, end):
                block = blocks[layer_idx]
                queries = block.message_queries if previous is not None else None
                args = (state, completed, positions, segments, queries, previous)
                if self.use_gradient_checkpointing and self.training and visit % self.gradient_checkpointing_interval < self.gradient_checkpointing_count:
                    state, completed = checkpoint(block, *args, use_reentrant=False)
                else:
                    state, completed = block(*args)
                visit += 1
            return state, completed, visit

        prelude, prelude_blocks, visit = run_layers(0, cfg.core_start, x, (), 0)
        x, completed, visit = run_layers(cfg.core_start, cfg.core_end, prelude, prelude_blocks, visit)
        for _ in range(1, cfg.num_passes):
            previous = (*completed[len(prelude_blocks) + 1:], x)
            x, completed, visit = run_layers(cfg.core_start, cfg.core_end, prelude, prelude_blocks, visit, previous)
        x, completed, _ = run_layers(cfg.core_end, cfg.n_layers, x, completed, visit)
        x = self.final_norm(mix_residuals(self.final_norm.residual_query, x, completed).squeeze(-2))
        if logit_positions is not None:
            if isinstance(logit_positions, int):
                x = x[:, logit_positions].unsqueeze(1)
            elif cu_seqlens is not None and batch == 1:
                x = x[0, logit_positions].unsqueeze(1)
            else:
                x = x[torch.arange(batch, device=idx.device), logit_positions].unsqueeze(1)
        if hidden_states_only:
            return x
        if targets is not None and self.linear_cross_entropy_backend == "liger":
            return self.liger_linear_cross_entropy[loss_reduction](
                self.lm_head.weight.to(x.dtype), x.flatten(0, 1), targets.reshape(-1),
            )
        logits = self.project_logits(x)
        if targets is not None:
            return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-1, reduction=loss_reduction)
        return (logits, x) if return_hidden_states else logits
