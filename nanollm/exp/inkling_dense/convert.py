"""Select and concatenate whole experts, optionally recovering the teacher MoE output."""

import torch
import torch.nn.functional as F

from nanollm.exp.inkling.reconstruct import ridge


@torch.no_grad()
def capture(teacher, batches, steps):
    # Retain only FFN input/output pairs on the host. Shared blocks pool all visits.
    traces = [[] for _ in teacher.transformer.h]
    handles = []

    def observe(trace):
        def hook(module, args, output):
            trace.append((args[0].flatten(0, 1).cpu(), output.flatten(0, 1).cpu()))
        return hook

    try:
        for block, trace in zip(teacher.transformer.h, traces):
            handles.append(block.mlp.register_forward_hook(observe(trace)))
        for _ in range(steps):
            x, _ = next(batches)
            teacher(x, hidden_states_only=True)
    finally:
        for handle in handles:
            handle.remove()
    return traces


def router_weights(mlp, x):
    scores = F.linear(x.float(), mlp.gate.weight.float()).sigmoid()
    k = mlp.cfg.num_experts_per_tok
    ids = (scores + mlp.expert_bias).topk(k, sorted=False).indices
    selected = scores.gather(1, ids)
    scale = mlp.cfg.route_scale or k
    weights = scale * selected / (selected.sum(1, keepdim=True) + 1e-20)
    return torch.zeros_like(scores).scatter_(1, ids, weights)


def select(weights, count, diverse):
    if not 0 < count <= weights.size(1):
        raise ValueError("Invalid number of experts to concatenate")
    frequency = (weights > 0).sum(0)
    if not diverse:
        return frequency.argsort(descending=True, stable=True)[:count]
    # Greedy pivoted Cholesky on the routing Gram matrix. Penalize experts
    # whose token coverage is already explained by previously selected ones.
    gram = (weights.T @ weights).double()
    chosen = []
    for _ in range(count):
        diagonal = gram.diagonal().clone()
        diagonal[chosen] = -1
        idx = int(diagonal.argmax())
        chosen.append(idx)
        column = gram[:, idx] / diagonal[idx].clamp_min(1e-12).sqrt()
        gram -= column[:, None] * column[None, :]
    return torch.tensor(chosen, device=weights.device)


@torch.no_grad()
def convert_layer(mlp, trace, recipe):
    device = mlp.gate.weight.device
    x, y = (torch.cat(group).to(device) for group in zip(*trace))
    routes = router_weights(mlp, x)
    ids = select(routes, recipe.experts, recipe.diverse)
    gate, up = mlp.gate_up_proj[ids].chunk(2, dim=1)
    gate_up = torch.cat((gate.flatten(0, 1), up.flatten(0, 1)))
    # Approximate each selected expert's conditional contribution by one scalar.
    selected = routes[:, ids]
    scale = selected.sum(0) / (selected > 0).sum(0).clamp_min(1)
    down = (mlp.down_proj[ids].float() * scale[:, None, None]).transpose(0, 1).flatten(1)
    if recipe.refit:
        z = mlp._activate(F.linear(x, gate_up.to(x.dtype)))
        down = ridge(z, y, down.T, damping=0.1).T
    if not torch.isfinite(down).all():
        raise ValueError("Non-finite dense weights")
    return gate_up.cpu().contiguous(), down.cpu().contiguous(), ids.tolist()


def convert(teacher, traces, recipe):
    weights, selections = {}, []
    for i, (block, trace) in enumerate(zip(teacher.transformer.h, traces, strict=True)):
        gate_up, down, ids = convert_layer(block.mlp, trace, recipe)
        weights[f"transformer.h.{i}.mlp.gate_up_proj.weight"] = gate_up
        weights[f"transformer.h.{i}.mlp.down_proj.weight"] = down
        selections.append(ids)
    return weights, selections
