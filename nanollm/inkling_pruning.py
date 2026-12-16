"""Rank channels on the native text decoder, then transfer consistent submatrices."""

import random
from functools import partial

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.utils import parametrize

from nanollm.common import print0
from nanollm.dataloader import pretrain_loader


def scores(weight):
    """L2 per input channel and per residual output, including the expert axis."""
    squares = weight.float().square()
    return squares.sum(-2).sqrt(), squares.sum(-1).reshape(-1, weight.size(-2)).sum(0).sqrt()


class VisitScores(nn.Module):
    """Observe gradients before the shared leaf accumulates them across passes."""

    def __init__(self, weight, visits):
        super().__init__()
        self.visits = visits
        self.calls = 0
        self.channels = weight.new_zeros((visits + 1, *weight.shape[:-2], weight.size(-1)), dtype=torch.float32)
        self.hidden = weight.new_zeros((visits + 1, weight.size(-2)), dtype=torch.float32)
        weight.requires_grad_(True)
        self.handle = weight.register_post_accumulate_grad_hook(self.accumulated)

    @torch.no_grad()
    def add(self, slot, weight, grad):
        channels, hidden = scores(weight.float() * grad.float())
        self.channels[slot].add_(channels)
        self.hidden[slot].add_(hidden)

    def accumulated(self, weight):
        # Slot zero is the ordinary shared-weight Taylor score (E2).
        self.add(0, weight, weight.grad)
        weight.grad = None

    def forward(self, weight):
        view = weight.view_as(weight)
        if torch.is_grad_enabled():
            slot = 1 + self.calls % self.visits
            self.calls += 1
            view.register_hook(lambda grad: self.add(slot, weight, grad))
        return view


def instrument(model):
    observers = []
    cfg = model.config
    for i, block in enumerate(model.transformer.h):
        visits = cfg.num_passes if cfg.core_start <= i < cfg.core_end else 1
        for module, name in ((block.mlp, "down_proj"), (block.attn.o_proj, "weight")):
            observer = VisitScores(getattr(module, name), visits)
            parametrize.register_parametrization(module, name, observer, unsafe=True)
            observers.append((module, name, observer))
    return observers


def normalize(x):
    return x / x.mean().clamp_min(1e-30)


def loop_score(values):
    # Normalize each pass over the layer so later passes can protect specialists.
    return torch.stack([normalize(v) for v in values[1:]]).amax(0)


def calibration_batches(dataset, device, length, rank):
    # Select one reproducible span from each consecutive 8K training sequence.
    rng = random.Random(42 + rank)
    for x, y in pretrain_loader(1, 8192, "train", dataset, device=device):
        start = rng.randrange(8192 - length + 1)
        yield x[:, start:start + length], y[:, start:start + length]


def calibrate(model, batches, steps):
    observers = instrument(model)
    for step in range(steps):
        x, _ = next(batches)
        logits = model(x).float()
        # Detached, renormalized top-8 Base targets against full student softmax.
        # The frozen reference and unpruned student share a forward pass.
        values, ids = logits.detach().topk(8, dim=-1)
        log_probs = logits.log_softmax(-1).gather(-1, ids)
        loss = -(values.softmax(-1) * log_probs).sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite calibration loss")
        loss.backward()
        del logits, log_probs, loss
        if step == 0 or (step + 1) % 8 == 0:
            print0(f"Calibration batch {step + 1}/{steps}", flush=True)

    sensitivity, loop = [], []
    for module, name, observer in observers:
        if observer.calls != steps * observer.visits:
            raise RuntimeError(f"Unexpected number of visits for {name}: {observer.calls}")
        for value in (observer.channels, observer.hidden):
            if dist.is_initialized():
                dist.all_reduce(value)
            if not torch.isfinite(value).all() or (value.flatten(1).sum(1) == 0).any():
                raise ValueError(f"Invalid calibration scores for {name}")
        sensitivity.append((observer.channels[0], observer.hidden[0]))
        loop.append((loop_score(observer.channels), loop_score(observer.hidden)))
        observer.handle.remove()
        parametrize.remove_parametrizations(module, name, leave_parametrized=False)
    return sensitivity, loop


def keep(values, count):
    return values.argsort(dim=-1, descending=True, stable=True)[..., :count].sort().values


@torch.no_grad()
def make_plan(cfg, student, layer_scores):
    residual = []
    layers = []
    for (neurons, mlp_hidden), (heads, attn_hidden) in layer_scores:
        residual.extend((normalize(mlp_hidden), normalize(attn_hidden)))
        groups = heads.reshape(cfg.n_kv_groups, -1).mean(-1)
        experts = keep(neurons.sum(-1), student.num_experts)
        layers.append(dict(
            groups=keep(groups, student.n_kv_groups),
            experts=experts,
            neurons=keep(neurons[experts], student.moe_intermediate_size),
        ))
    return dict(hidden=keep(torch.stack(residual).mean(0), student.emb_dim), layers=layers)


@torch.no_grad()
def transfer(student, teacher, plan, *, stream_experts=False):
    """One residual basis across all layers, with layer-local GQA groups and experts."""
    cfg = teacher.config
    hidden = plan["hidden"]

    def rows(ids, size):
        return (ids[:, None] * size + torch.arange(size, device=ids.device)).flatten()

    def project(dst, src, outputs, inputs):
        dst.weight.copy_(src.weight.index_select(0, outputs).index_select(1, inputs))

    for dst, src in ((student.transformer.wte, teacher.transformer.wte), (student.lm_head, teacher.lm_head)):
        dst.weight.copy_(src.weight.index_select(1, hidden))
    student.final_norm.weight.copy_(teacher.final_norm.weight[hidden])
    student.final_norm.residual_query.copy_(teacher.final_norm.residual_query[:, hidden])
    for i, (dst, src) in enumerate(zip(student.transformer.h, teacher.transformer.h)):
        selected = plan["layers"][i]
        groups = selected["groups"]
        heads = rows(groups, cfg.n_heads // cfg.n_kv_groups)
        q = rows(heads, cfg.head_dim)
        kv = rows(groups, cfg.head_dim)
        a, b = dst.attn, src.attn
        project(a.q_proj, b.q_proj, q, hidden)
        project(a.output_gate, b.output_gate, q, hidden)
        project(a.o_proj, b.o_proj, hidden, q)
        project(a.k_proj, b.k_proj, kv, hidden)
        project(a.v_proj, b.v_proj, kv, hidden)
        project(a.sink_proj, b.sink_proj, heads, hidden)
        project(a.rel_proj, b.rel_proj, rows(heads, cfg.d_rel), hidden)
        a.q_scale.copy_(b.q_scale[heads])
        a.rel_scale.copy_(b.rel_scale[heads])
        a.rel_basis.copy_(b.rel_basis[:, :a.rel_basis.size(1)])
        for target, source in ((a.k_conv, b.k_conv), (a.v_conv, b.v_conv)):
            target.weight.copy_(source.weight[kv])
            if target.dynamic is not None:
                project(target.dynamic, source.dynamic, rows(groups, cfg.conv_kernel_size), hidden)
        for name in ("attn_conv", "mlp_conv", "embedding_norm", "mlp_norm"):
            if hasattr(dst, name):
                getattr(dst, name).weight.copy_(getattr(src, name).weight[hidden])
        for target, source in zip(dst.attn_norms, src.attn_norms):
            target.weight.copy_(source.weight[hidden])
        for name in ("attention_query", "mlp_query", "message_queries"):
            if getattr(dst, name, None) is not None:
                getattr(dst, name).copy_(getattr(src, name)[:, hidden])
        if hasattr(dst, "message_gates"):
            rank = torch.arange(student.config.loop_gate_rank, device=hidden.device)
            for target, source in zip(dst.message_gates, src.message_gates):
                project(target.down, source.down, rank, torch.cat((hidden, hidden + cfg.emb_dim)))
                project(target.forget, source.forget, hidden, rank)
                project(target.message, source.message, hidden, rank)
        experts = selected["experts"]
        project(dst.mlp.gate, src.mlp.gate, experts, hidden)
        dst.mlp.expert_bias.copy_(src.mlp.expert_bias[experts])
        if stream_experts:
            # Diagnostic layers share scratch storage. Refill it on every loop visit.
            dst.mlp.register_forward_pre_hook(partial(_copy_experts, src.mlp, selected, hidden))
        else:
            _copy_experts(src.mlp, selected, hidden, dst.mlp)


@torch.no_grad()
def _copy_experts(src, selected, hidden, dst, inputs=None):
    experts = selected["experts"]
    for start in range(0, len(experts), 8):
        batch = slice(start, start + 8)
        ids = experts[batch, None]
        neurons = selected["neurons"][batch]
        paired = torch.cat((neurons, neurons + src.cfg.moe_intermediate_size), dim=1)
        dst.gate_up_proj[batch].copy_(src.gate_up_proj[ids, paired].index_select(2, hidden))
        down = src.down_proj.transpose(1, 2)[ids, neurons]
        dst.down_proj[batch].copy_(down.index_select(2, hidden).transpose(1, 2))
