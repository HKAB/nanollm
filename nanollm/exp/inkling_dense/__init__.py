"""Single-GPU Inkling MoE-to-dense experiments."""

from dataclasses import dataclass

import torch
from torch import nn

from nanollm.models.inkling import InklingModel, InklingMoE, Linear


@dataclass(frozen=True)
class Recipe:
    experts: int
    diverse: bool
    refit: bool


RECIPES = {
    "D1": Recipe(4, False, False),
    "D2": Recipe(4, True, False),
    "D3": Recipe(4, True, True),
    "D4": Recipe(3, True, True),
    "D5": Recipe(6, True, True),
}


class DenseMLP(nn.Module):
    # Preserve Inkling's softcapped gated activation and [all gates, all ups] layout.
    _activate = InklingMoE._activate

    def __init__(self, cfg, width):
        super().__init__()
        self.cfg = cfg
        self.gate_up_proj = Linear(cfg.emb_dim, 2 * width, bias=False)
        self.down_proj = Linear(width, cfg.emb_dim, bias=False)

    def forward(self, x):
        return self.down_proj(self._activate(self.gate_up_proj(x)))


class DenseInkling(InklingModel):
    """Keep the entire teacher backbone. Only the FFNs and their accounting change."""

    def __init__(self, cfg, experts):
        # Construct on meta so the teacher's sparse banks never allocate real storage.
        with torch.device("meta"):
            super().__init__(cfg)
            self.ffn_width = cfg.moe_intermediate_size * experts
            for block in self.transformer.h:
                block.mlp = DenseMLP(cfg, self.ffn_width)
                block.attn.use_sdpa = True

    def num_scaling_params(self):
        total = sum(p.numel() for p in self.parameters())
        cfg = self.config
        core = self.transformer.h[cfg.core_start:cfg.core_end]
        repeated = sum(p.numel() for p in core.parameters())
        messages = sum(b.message_queries.numel() + sum(p.numel() for p in b.message_gates.parameters())
                       for b in core)
        return dict(total=total, active=total if cfg.num_passes > 1 else total - messages,
                    loop_adjusted_active=total + (cfg.num_passes - 1) * repeated - messages)
