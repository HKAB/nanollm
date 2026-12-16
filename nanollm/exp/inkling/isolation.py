"""Factorial ablation of the E7 residual, attention and expert cuts."""

import csv
from dataclasses import replace

import torch

from . import ROUND5


def combinations(source, target, plan):
    """Restore entire axes without re-ranking any of the retained channels."""
    device = plan["hidden"].device
    full_hidden = torch.arange(source.emb_dim, device=device)
    full_groups = torch.arange(source.n_kv_groups, device=device)
    full_neurons = torch.arange(source.moe_intermediate_size, device=device).expand(source.num_experts, -1)
    control = replace(target, emb_dim=source.emb_dim, n_heads=source.n_heads, n_kv_groups=source.n_kv_groups,
                      moe_intermediate_size=source.moe_intermediate_size)
    # If e.g. loop rank differs, measure that common change separately from the three cuts.
    methods = ROUND5 if control == source else {"Control": "", **ROUND5}
    for method, cuts in methods.items():
        cfg = replace(target,
                      emb_dim=target.emb_dim if "H" in cuts else source.emb_dim,
                      n_heads=target.n_heads if "A" in cuts else source.n_heads,
                      n_kv_groups=target.n_kv_groups if "A" in cuts else source.n_kv_groups,
                      moe_intermediate_size=(target if "M" in cuts else source).moe_intermediate_size)
        layers = [dict(experts=layer["experts"],
                       groups=layer["groups"] if "A" in cuts else full_groups,
                       neurons=layer["neurons"] if "M" in cuts else full_neurons)
                  for layer in plan["layers"]]
        yield method, cfg, dict(hidden=plan["hidden"] if "H" in cuts else full_hidden, layers=layers)


def effects(rows, output):
    """Average marginal BPT penalties over all six orders of applying three cuts."""
    gaps = {ROUND5.get(row["method"], ""): row["gap_bpt"] for row in rows}
    gaps.setdefault("", 0.0)
    def marginal(cut, others):
        return gaps["".join(k for k in "HAM" if k in others + cut)] - gaps[others]

    with (output / "effects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cut", "alone_bpt", "added_last_bpt", "shapley_bpt"))
        for cut, name in zip("HAM", ("residual width", "attention heads", "expert width")):
            others = "HAM".replace(cut, "")
            first, last = marginal(cut, ""), marginal(cut, others)
            average = (first + last) / 3 + sum(marginal(cut, k) for k in others) / 6
            writer.writerow((name, first, last, average))
            print(f"{name:16} | alone {first:+.4f} | added last {last:+.4f} | average {average:+.4f} BPT")
