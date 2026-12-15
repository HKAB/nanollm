"""One distributed calibration pass for E1–E4. No optimizer or validation data."""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.nn.utils import parametrize

from nanollm.common import compute_cleanup, compute_init, print0
from nanollm.dataloader import pretrain_loader
from nanollm.inkling_init import initialize_from_inkling_mini, inkling_mini_student_config
from nanollm.models.inkling import InklingModel
from . import student_config
from .pruning import instrument, loop_score, make_plan, scores, transfer


def load_teacher(snapshot, device, rank):
    source = json.loads((snapshot / "config.json").read_text())["text_config"]
    cfg = inkling_mini_student_config(dict(
        emb_dim=source["hidden_size"], n_heads=source["num_attention_heads"],
        n_kv_groups=source["num_key_value_heads"], moe_intermediate_size=source["intermediate_size"],
        loop_gate_rank=source["loop_config"]["gate_rank"], sliding_window=source["sliding_window_size"],
        rel_extent=source["rel_extent"], context_length=8192,
    ))
    with torch.device("meta"):
        model = InklingModel(cfg)
        for block in model.transformer.h:
            # Keep large expert banks in compute precision without allocating FP32 copies.
            block.mlp.gate_up_proj = torch.nn.Parameter(block.mlp.gate_up_proj.bfloat16())
            block.mlp.down_proj = torch.nn.Parameter(block.mlp.down_proj.bfloat16())
            block.attn.use_sdpa = True
    model.to_empty(device=device)
    if rank == 0:
        initialize_from_inkling_mini(model, snapshot)
    if dist.is_initialized():
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    model.set_moe_backend("grouped_mm")
    return model.eval().requires_grad_(False)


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


@torch.no_grad()
def export_students(model, sensitivity, loop, output):
    magnitude = []
    for block in model.transformer.h:
        magnitude.extend((scores(block.mlp.down_proj), scores(block.attn.o_proj.weight)))
    for method, importance in (("E1", magnitude), ("E2", sensitivity), ("E3", loop), ("E4", loop)):
        cfg = student_config(method)
        plan = make_plan(model.config, cfg, zip(importance[::2], importance[1::2]))
        torch.save(plan, output / f"{method}.indices.pt")
        with torch.device("meta"):
            student = InklingModel(cfg)
        student.to_empty(device="cpu")
        transfer(student, model, plan)
        temp = output / f"{method}.tmp"
        save_file(student.state_dict(), temp)
        temp.replace(output / f"{method}.safetensors")
        del student
        print0(f"Prepared {method}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--length", type=int, default=128)
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.length <= 8192:
        parser.error("Use positive calibration steps and a length in [1, 8192]")
    _, rank, _, world, device = compute_init("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    print0(f"Calibrating on {args.steps * args.length * world:,} training tokens", flush=True)
    model = load_teacher(args.snapshot, device, rank)
    batches = calibration_batches(args.dataset, device, args.length, rank)
    sensitivity, loop = calibrate(model, batches, args.steps)
    if rank == 0:
        export_students(model, sensitivity, loop, args.output)
    compute_cleanup()


if __name__ == "__main__":
    main()
