"""Matched Inkling-2-Mini-Base pretraining experiments."""

import csv
import hashlib
import math
from pathlib import Path

import torch
import torch.distributed as dist

from nanollm.inkling_init import initialize_from_inkling_mini, inkling_mini_student_config

METHODS = {
    "E0": "Prefix",
    "E1": "Magnitude",
    "E2": "Sensitivity",
    "E3": "Loop-aware",
    "E4": "Loop-aware hybrid",
    "E5": "Random hybrid",
}


# Residual width, GQA groups (three queries each), experts, top-k, expert width.
ROUND2 = {
    "E2":  (1024, 3, 128, 8, 256),
    "E6":  (1280, 3, 128, 8, 192),
    "E7":  (1536, 4, 128, 8, 160),
    "E8":  (1536, 4, 64, 4, 320),
    "E9":  (1280, 3, 64, 4, 384),
    "E10": (1024, 3, 64, 4, 512),
    "E11": (1024, 3, 128, 4, 256),
}
ALL_METHODS = {**METHODS, **dict.fromkeys(ROUND2, "Sensitivity")}


def student_config(method, length=8192):
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown experiment {method}")
    params = dict(context_length=length)
    if method in ROUND2:
        width, groups, experts, k, intermediate = ROUND2[method]
        params.update(emb_dim=width, n_heads=groups * 3, n_kv_groups=groups, num_experts=experts,
                      num_experts_per_tok=k, moe_intermediate_size=intermediate)
    elif method in ("E4", "E5"):
        params.update(num_experts=64, num_experts_per_tok=4, moe_intermediate_size=512)
    return inkling_mini_student_config(params)


def initialize_student(model, method, directory, snapshot):
    from safetensors.torch import load_model

    if not dist.is_initialized() or dist.get_rank() == 0:
        if method == "E0":
            initialize_from_inkling_mini(model, snapshot)
        elif method == "E5":
            model.init_weights()
        else:
            if method == "E11":
                method = "E2"  # Same tensors, different routing at runtime.
            load_model(model, str(Path(directory) / f"{method}.safetensors"), strict=True)
    if dist.is_initialized():
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)


@torch.no_grad()
def validation_loss(model, batches, steps):
    """Accumulate FP32 cross-entropy in chunks and fingerprint the actual held-out stream."""
    totals = torch.zeros(2, dtype=torch.float64, device=model.get_device())
    digest = hashlib.sha256()
    for _ in range(steps):
        x, y = next(batches)
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
        states = model(x, hidden_states_only=True).flatten(0, 1)
        for chunk, labels in zip(states.split(512), y.flatten().split(512)):
            logits = model.project_logits(chunk).float()
            totals[0] += torch.nn.functional.cross_entropy(logits, labels, ignore_index=-1, reduction="sum")
            totals[1] += (labels >= 0).sum()
    fingerprints = [digest.hexdigest()]
    if dist.is_initialized():
        dist.all_reduce(totals)
        fingerprints = [None] * dist.get_world_size()
        dist.all_gather_object(fingerprints, digest.hexdigest())
    fingerprint = hashlib.sha256("".join(fingerprints).encode()).hexdigest()
    nll, count = totals.tolist()
    if count == 0 or not math.isfinite(nll):
        raise ValueError("Empty validation set or non-finite validation loss")
    return nll / count / math.log(2), int(count), fingerprint


def record_validation(directory, method, step, tokens, bpt, eval_tokens, fingerprint, throughput, peak):
    reference = Path(directory) / "validation.sha256"
    if reference.exists():
        if reference.read_text().strip() != fingerprint:
            raise ValueError("Validation tokens changed within the experiment. Use a new output directory.")
    else:
        reference.write_text(fingerprint + "\n")
    path = Path(directory) / f"{method}.csv"
    with path.open("w" if step == 0 else "a", newline="") as stream:
        writer = csv.writer(stream)
        if step == 0:
            writer.writerow(("method", "step", "tokens", "eval_tokens", "bits_per_token", "nll_nats",
                             "perplexity", "tokens_per_second_after_warmup", "peak_gib"))
        writer.writerow((method, step, tokens, eval_tokens, bpt, bpt * math.log(2), 2 ** bpt, throughput, peak))
