"""Evaluate the frozen Base decoder, then calibrate on training spans only."""

import argparse
import csv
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
from . import ALL_METHODS, ROUND2, ROUND3, ROUND5, ROUND6, ROUNDS, record_validation, student_config, validation_loss
from .pruning import instrument, loop_score, make_plan, scores, transfer


def load_teacher(snapshot, device, rank):
    source = json.loads((snapshot / "config.json").read_text())["text_config"]
    cfg = inkling_mini_student_config(dict(
        emb_dim=source["hidden_size"], n_heads=source["num_attention_heads"],
        n_kv_groups=source["num_key_value_heads"], moe_intermediate_size=source["intermediate_size"],
        loop_gate_rank=source["loop_config"]["gate_rank"], sliding_window=source["sliding_window_size"],
        rel_extent=source["rel_extent"], context_length=8192,
    ))
    model = evaluation_model(cfg, device)
    if rank == 0:
        initialize_from_inkling_mini(model, snapshot)
    if dist.is_initialized():
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    return model


def evaluation_model(cfg, device, *, stream_experts=False):
    with torch.device("meta"):
        model = InklingModel(cfg)
        for block in model.transformer.h:
            # Keep large expert banks in compute precision without allocating FP32 copies.
            if torch.device(device).type == "cuda":
                block.mlp.gate_up_proj = torch.nn.Parameter(block.mlp.gate_up_proj.bfloat16())
                block.mlp.down_proj = torch.nn.Parameter(block.mlp.down_proj.bfloat16())
            block.attn.use_sdpa = True
        if stream_experts:
            for block in model.transformer.h[1:]:
                block.mlp.gate_up_proj = block.mlp.down_proj = None
    model.to_empty(device=device)
    if stream_experts:
        # Distinct parameters for logical counts, one backing store for evaluation.
        bank = model.transformer.h[0].mlp
        for block in model.transformer.h[1:]:
            block.mlp.gate_up_proj = torch.nn.Parameter(bank.gate_up_proj.detach(), requires_grad=False)
            block.mlp.down_proj = torch.nn.Parameter(bank.down_proj.detach(), requires_grad=False)
    model.set_moe_backend("grouped_mm" if torch.device(device).type == "cuda" else "torch")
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
        export_student(model, method, plan, output)


@torch.no_grad()
def export_student(model, method, plan, output):
    cfg = student_config(method)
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


def candidates(model, sensitivity, dataset, device, round_id):
    if round_id == 5:
        from .isolation import combinations
        for method, cfg, plan in combinations(model.config, student_config("E7"), sensitivity):
            student = evaluation_model(cfg, device, stream_experts=True)
            transfer(student, model, plan, stream_experts=True)
            yield method, student, plan
            del student
        return
    if round_id == 4:
        from .reconstruct import variants
        cfg = student_config("E7")
        plan = make_plan(model.config, cfg, zip(sensitivity[::2], sensitivity[1::2]))
        student = evaluation_model(cfg, device)
        transfer(student, model, plan)
        tokens, _ = next(pretrain_loader(1, 8192, "train", dataset, device=device))
        for method in variants(student, model, plan, tokens):
            yield method, student, plan
        return
    methods = ROUND6 if round_id == 6 else ROUND3
    for method in methods:
        cfg = student_config(method)
        if cfg.emb_dim > model.config.emb_dim or cfg.n_kv_groups > model.config.n_kv_groups:
            raise ValueError(f"{method} exceeds Base dimensions. Check the teacher snapshot.")
        plan = make_plan(model.config, cfg, zip(sensitivity[::2], sensitivity[1::2]))
        student = evaluation_model(cfg, device)
        transfer(student, model, plan)
        yield method, student, plan
        del student


@torch.no_grad()
def screen(model, sensitivity, dataset, output, device, rank, world, tokens, round_id=3):
    if tokens <= 0 or tokens % (8192 * world):
        raise ValueError("Screening requires whole distributed 8K batches")
    with (output / "Base.csv").open() as stream:
        base = next(csv.DictReader(stream))
    rows = []
    for method, student, plan in candidates(model, sensitivity, dataset, device, round_id):
        cfg = student.config
        counts = student.num_scaling_params()
        batches = pretrain_loader(1, 8192, "val", dataset, device=device)
        steps = tokens // (8192 * world)
        comparison = {}
        if round_id >= 4:
            bpt, count, fingerprint, comparison = validation_loss(student, batches, steps, teacher=model)
        else:
            bpt, count, fingerprint = validation_loss(student, batches, steps)
        if int(base["eval_tokens"]) != count:
            raise ValueError("Base and student validation budgets differ")
        if rank == 0:
            record_validation(output, method + ".initial", 0, 0, bpt, count, fingerprint, None, None)
            if round_id == 4:
                # Save the exact evaluated weights. Loading into FP32 CPT parameters
                # promotes the frozen BF16 banks without recomputing any fits.
                temp = output / f"{method}.tmp"
                save_file({k: v.cpu() for k, v in student.state_dict().items()}, temp)
                temp.replace(output / f"{method}.safetensors")
                if method == "E7":
                    torch.save(plan, output / "E7.indices.pt")
            elif round_id in (3, 6) or method == "E7":
                torch.save(plan, output / f"{method}.indices.pt")
            if round_id == 6:
                comparison.update(experts=cfg.num_experts, top_k=cfg.num_experts_per_tok,
                                  estimated_train_flops_per_token=student.estimate_flops(1, 8192) / 8192)
            label = ROUND5.get(method, "Full axes") if round_id == 5 else ALL_METHODS[method]
            rows.append(dict(method=method, initialization=label, **comparison,
                             hidden=cfg.emb_dim, query_heads=cfg.n_heads,
                             expert_width=cfg.moe_intermediate_size, **counts, initial_ppl=2 ** bpt,
                             base_ppl=float(base["perplexity"]), gap_bpt=bpt - float(base["bits_per_token"])))
            rows.sort(key=lambda row: row["gap_bpt"])
            with (output / "screen.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print0(f"{method} | initial PPL {2 ** bpt:.5g} | {counts['active']:,} active", flush=True)
        del student
        if round_id == 4 and dist.is_initialized():
            dist.barrier()
    if rank == 0:
        if round_id == 5:
            from .isolation import effects
            effects(rows, output)
        print0("Ranked by initial perplexity")
        for row in rows:
            print0(f"{row['method']:4} PPL {row['initial_ppl']:10.4f} | Base gap {row['gap_bpt']:.4f} bits/token")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--round", type=int, choices=ROUNDS, default=1)
    parser.add_argument("--eval-tokens", type=int)
    parser.add_argument("--screen-tokens", type=int)
    parser.add_argument("--plan-from", type=Path)
    parser.add_argument("--export", nargs="+", choices=ROUND3.keys() | ROUND6.keys())
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args()
    if (args.round >= 3) != bool(args.screen_tokens or args.export) or (args.screen_tokens and args.export):
        parser.error("Screening rounds require --screen-tokens or --export")
    if args.plan_from and args.round != 5:
        parser.error("Only round 5 can reuse the E7 plan")
    if args.export and (args.round not in (3, 6) or not set(args.export) <= ROUNDS[args.round].keys()):
        parser.error("Select methods from the corresponding round 3 or 6 screen for export")
    if args.teacher_only and not args.eval_tokens:
        parser.error("--teacher-only requires --eval-tokens")
    if args.steps < 1 or not 1 <= args.length <= 8192:
        parser.error("Use positive calibration steps and a length in [1, 8192]")
    _, rank, _, world, device = compute_init("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_teacher(args.snapshot, device, rank)
    if args.export:
        if rank == 0:
            for method in args.export:
                plan = torch.load(args.output / f"{method}.indices.pt", weights_only=True, map_location=device)
                export_student(model, method, plan, args.output)
        compute_cleanup()
        return
    if args.eval_tokens is not None:
        evaluate_base(model, args.dataset, args.output, device, rank, world, args.eval_tokens)
    if args.teacher_only:
        compute_cleanup()
        return
    if args.plan_from:
        sensitivity = torch.load(args.plan_from / "E7.indices.pt", map_location=device, weights_only=True)
    else:
        print0(f"Calibrating on {args.steps * args.length * world:,} training tokens", flush=True)
        batches = calibration_batches(args.dataset, device, args.length, rank)
        sensitivity, loop = calibrate(model, batches, args.steps)
        if args.round == 5:
            sensitivity = make_plan(model.config, student_config("E7"), zip(sensitivity[::2], sensitivity[1::2]))
    if args.screen_tokens:
        if dist.is_initialized():
            dist.barrier()
        screen(model, sensitivity, args.dataset, args.output, device, rank, world, args.screen_tokens, args.round)
    elif rank == 0:
        export_students(model, sensitivity, loop, args.output, args.round)
    compute_cleanup()


if __name__ == "__main__":
    main()
