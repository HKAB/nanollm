"""One-shot, train-split-only reconstruction for the fixed E7 pruning plan."""

from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn.functional as F


def pooled(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def ridge(x, y, prior, damping=0.05):
    """Fit Y ≈ X B, regularizing B towards the sliced map. Supports expert batches."""
    x, y = x.float(), y.float()
    xt = x.transpose(-1, -2)
    gram = pooled(xt @ x)
    rhs = pooled(xt @ y)
    diag = gram.diagonal(dim1=-2, dim2=-1)
    penalty = damping * diag.mean(-1, keepdim=True).clamp_min(1e-8)
    diag.add_(penalty)
    rhs.add_(penalty.unsqueeze(-1) * prior)
    return torch.linalg.solve(gram, rhs)


def selector(indices, width):
    result = torch.zeros(*indices.shape, width, device=indices.device)
    return result.scatter_(-1, indices.unsqueeze(-1), 1.0)


def recover(features, ids):
    return ridge(features.index_select(-1, ids), features, selector(ids, features.size(-1)))


@torch.no_grad()
def capture(teacher, tokens):
    """Offload one 8K batch per rank. Concatenate visits of each shared layer."""
    traces = [defaultdict(list) for _ in teacher.transformer.h]
    handles = []

    def hook(trace, keys):
        def save(module, inputs):
            for key, value in zip(keys, inputs):
                trace[key].append(value.flatten(0, 1).cpu())
        return save

    try:
        for block, trace in zip(teacher.transformer.h, traces):
            keys = ("q",) if block.local else ("q", "k", "v")
            handles.append(block.attn.register_forward_pre_hook(hook(trace, keys)))
            handles.append(block.attn.o_proj.register_forward_pre_hook(hook(trace, ("out",))))
            handles.append(block.mlp.register_forward_pre_hook(hook(trace, ("mlp",))))
        final = teacher(tokens, hidden_states_only=True).flatten(0, 1)
    finally:
        for handle in handles:
            handle.remove()
    return traces, final


def features(trace, key, device):
    return torch.cat(trace[key]).to(device)


def expand(ids, width):
    return (ids[:, None] * width + torch.arange(width, device=ids.device)).flatten()


def head_indices(cfg, selection):
    heads = expand(selection["groups"], cfg.n_heads // cfg.n_kv_groups)
    return heads, expand(heads, cfg.head_dim), expand(selection["groups"], cfg.head_dim)


@torch.no_grad()
def repair_inputs(student, teacher, plan, traces):
    """Fold predicted missing residual coordinates into all attention and MoE reads."""
    hidden = plan["hidden"]
    cfg = teacher.config
    for dst, src, selection, trace in zip(student.transformer.h, teacher.transformer.h, plan["layers"], traces):
        heads, q, kv = head_indices(cfg, selection)
        a, b = dst.attn, src.attn
        basis = recover(features(trace, "q", hidden.device), hidden)
        for name, rows in (("q_proj", q), ("output_gate", q), ("sink_proj", heads),
                           ("rel_proj", expand(heads, cfg.d_rel))):
            getattr(a, name).weight.copy_(getattr(b, name).weight[rows].float() @ basis.T)
        for key in ("k", "v"):
            if not src.local:
                basis = recover(features(trace, key, hidden.device), hidden)
                rows = expand(selection["groups"], cfg.conv_kernel_size)
                dynamic = getattr(b, key + "_conv").dynamic
                getattr(a, key + "_conv").dynamic.weight.copy_(dynamic.weight[rows].float() @ basis.T)
            getattr(a, key + "_proj").weight.copy_(getattr(b, key + "_proj").weight[kv].float() @ basis.T)
        basis = recover(features(trace, "mlp", hidden.device), hidden)
        experts = selection["experts"]
        dst.mlp.gate.weight.copy_(src.mlp.gate.weight[experts].float() @ basis.T)
        for start in range(0, len(experts), 8):
            batch = slice(start, start + 8)
            neurons = selection["neurons"][batch]
            paired = torch.cat((neurons, neurons + cfg.moe_intermediate_size), 1)
            weights = src.mlp.gate_up_proj[experts[batch, None], paired]
            dst.mlp.gate_up_proj[batch].copy_(weights.float() @ basis.T)


def routed_samples(mlp, x, cap=512):
    """Pack up to cap teacher-routed samples per expert, zero-padding rare experts."""
    scores = F.linear(x.float(), mlp.gate.weight.float()).sigmoid() + mlp.expert_bias
    k = mlp.cfg.num_experts_per_tok
    ids = scores.topk(k, sorted=False).indices.flatten()
    # Deterministically spread a bounded sample across the sequence and all loop visits.
    generator = torch.Generator(device=x.device).manual_seed(42)
    perm = torch.randperm(ids.numel(), device=x.device, generator=generator)
    order = perm[ids[perm].argsort(stable=True)]
    counts = torch.zeros(scores.size(1), device=x.device, dtype=torch.long)
    counts.scatter_add_(0, ids, torch.ones_like(ids))
    slots = torch.arange(min(cap, x.size(0)), device=x.device)
    offsets = (counts.cumsum(0) - counts)[:, None] + slots
    rows = order[offsets.clamp_max(order.numel() - 1)] // k
    return rows, slots < counts[:, None]


@torch.no_grad()
def repair_outputs(student, teacher, plan, traces, *, actual):
    """Recover omitted heads and neurons, keeping the teacher's per-expert targets."""
    hidden = plan["hidden"]
    for dst, src, selection, trace in zip(student.transformer.h, teacher.transformer.h, plan["layers"], traces):
        _, q, _ = head_indices(teacher.config, selection)
        basis = recover(features(trace, "out", hidden.device), q)
        dst.attn.o_proj.weight.copy_(src.attn.o_proj.weight[hidden].float() @ basis.T)
        x = features(trace, "mlp", hidden.device)
        rows, valid = routed_samples(src.mlp, x)
        experts = selection["experts"]
        for start in range(0, len(experts), 8):
            batch = slice(start, start + 8)
            ids = experts[batch]
            neurons = selection["neurons"][batch]
            samples = x[rows[ids]] * valid[ids].unsqueeze(-1)
            full = src.mlp._activate(samples @ src.mlp.gate_up_proj[ids].to(x.dtype).transpose(1, 2))
            if actual:
                reduced = samples.index_select(2, hidden)
                kept = dst.mlp._activate(reduced @ dst.mlp.gate_up_proj[batch].to(x.dtype).transpose(1, 2))
            else:
                kept = full.gather(2, neurons[:, None, :].expand(-1, full.size(1), -1))
            basis = ridge(kept, full, selector(neurons, full.size(2)))
            down = src.mlp.down_proj[ids].index_select(1, hidden)
            dst.mlp.down_proj[batch].copy_(down.float() @ basis.transpose(1, 2))


@torch.no_grad()
def repair_head(student, teacher, plan, tokens, final):
    """Map actual student final states back to teacher space, folding into the LM head."""
    states = student(tokens, hidden_states_only=True).flatten(0, 1)
    basis = ridge(states, final, selector(plan["hidden"], final.size(1)))
    for dst, src in zip(student.lm_head.weight.split(4096), teacher.lm_head.weight.split(4096)):
        dst.copy_(src.float() @ basis.T)


def variants(student, teacher, plan, tokens):
    """Yield the same mutable model after each intervention, in dependency order."""
    yield "E7"
    traces, final = capture(teacher, tokens)
    original = student.lm_head.weight.detach().cpu().clone()
    with torch.no_grad():
        repair_head(student, teacher, plan, tokens, final)
    yield "E18"
    with torch.no_grad():
        student.lm_head.weight.copy_(original)
    repair_inputs(student, teacher, plan, traces)
    yield "E19"
    for actual, method, with_head in ((False, "E20", "E21"), (True, "E22", "E23")):
        repair_outputs(student, teacher, plan, traces, actual=actual)
        yield method
        repair_head(student, teacher, plan, tokens, final)
        yield with_head
        with torch.no_grad():
            student.lm_head.weight.copy_(original)
