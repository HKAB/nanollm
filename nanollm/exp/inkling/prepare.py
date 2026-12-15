"""Evaluate the frozen Base decoder, then calibrate on training spans only."""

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
from . import ROUND2, record_validation, student_config, validation_loss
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
def export_students(model, sensitivity, loop, output, round_id=1):
    if round_id == 2:
        # E11 loads the identical E2 checkpoint.
        plans = {method: sensitivity for method in ROUND2 if method != "E11"}
    else:
        magnitude = []
        for block in model.transformer.h:
            magnitude.extend((scores(block.mlp.down_proj), scores(block.attn.o_proj.weight)))
        plans = dict(E1=magnitude, E2=sensitivity, E3=loop, E4=loop)
    for method, importance in plans.items():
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


@torch.no_grad()
def evaluate_base(model, dataset, output, device, rank, world, tokens):
    if tokens <= 0 or tokens % (8192 * world):
        raise ValueError("Base evaluation requires whole distributed 8K batches")
    batches = pretrain_loader(1, 8192, "val", dataset, device=device)
    bpt, count, fingerprint = validation_loss(model, batches, tokens // (8192 * world))
    if rank == 0:
        record_validation(output, "Base", 0, 0, bpt, count, fingerprint, None, None)
        print0(f"Unpruned Base | {count:,} validation tokens | BPT {bpt:.5f} | PPL {2 ** bpt:.5g}", flush=True)
        # Run the same short prefix separately so the optional HF comparison
        # does not need 8K logits or two full models in GPU memory.
        x, y = next(pretrain_loader(1, 8192, "val", dataset, device=device))
        x, y = x[:, :128].clone(), y[:, :128].clone()
        if not torch.equal(x[:, 1:], y[:, :-1]):
            raise ValueError("Validation labels are not shifted by one token")
        save_file(dict(x=x.cpu(), y=y.cpu(), logits=model(x).float().cpu()), output / "probe.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--eval-tokens", type=int)
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args()
    if args.teacher_only and not args.eval_tokens:
        parser.error("--teacher-only requires --eval-tokens")
    if args.steps < 1 or not 1 <= args.length <= 8192:
        parser.error("Use positive calibration steps and a length in [1, 8192]")
    _, rank, _, world, device = compute_init("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_teacher(args.snapshot, device, rank)
    if args.eval_tokens is not None:
        evaluate_base(model, args.dataset, args.output, device, rank, world, args.eval_tokens)
    if args.teacher_only:
        compute_cleanup()
        return
    print0(f"Calibrating on {args.steps * args.length * world:,} training tokens", flush=True)
    batches = calibration_batches(args.dataset, device, args.length, rank)
    sensitivity, loop = calibrate(model, batches, args.steps)
    if rank == 0:
        export_students(model, sensitivity, loop, args.output, args.round)
    compute_cleanup()


if __name__ == "__main__":
    main()
