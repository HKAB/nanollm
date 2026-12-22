"""Convert Inkling-2-Mini-Base and compare dense students on one GPU."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from nanollm.common import COMPUTE_DTYPE
from nanollm.dataloader import _partition_files, _row_iter
from nanollm.exp.inkling import student_config, validation_loss
from nanollm.inkling_init import load_teacher
from nanollm.models.inkling import InklingConfig, InklingModel
from . import DenseInkling, RECIPES
from .convert import capture, convert


METHODS = [*RECIPES, "D6", "E25"]


def recipe_id(method):
    return "D3" if method == "D6" else method


def batches(root, split, length, device, skip=0):
    # Preserve the 8-rank partition, including round-robin validation across ranks.
    train, val, per_rank = _partition_files(root, 8, 42)
    paths = [val[r::8] for r in range(8)] if split == "val" else [train[:per_rank]]
    streams = [_row_iter(files, length + 1) for files in paths]
    for _ in range(skip):
        next(streams[0])
    while True:
        for stream in streams:
            row, _ = next(stream)
            ids = torch.tensor(row, dtype=torch.long, device=device).unsqueeze(0)
            yield ids[:, :-1], ids[:, 1:]


def save_weights(state, path):
    temporary = path.with_suffix(".tmp")
    save_file(state, temporary)
    temporary.replace(path)


def prepare(args, methods):
    out = args.output
    teacher = load_teacher(args.snapshot, "cuda", 0)
    (out / "teacher.json").write_text(json.dumps(asdict(teacher.config), indent=2))
    if not (out / "backbone.safetensors").exists():
        backbone = {k: v.cpu().contiguous() for k, v in teacher.state_dict().items() if ".mlp." not in k}
        save_weights(backbone, out / "backbone.safetensors")
        del backbone
    traces = capture(teacher, batches(args.dataset, "train", args.length, "cuda"), args.calibration_steps)
    for method in methods:
        print(f"Converting {method} from {args.calibration_steps * args.length:,} training tokens", flush=True)
        state, selections = convert(teacher, traces, RECIPES[method])
        (out / f"{method}.experts.json").write_text(json.dumps(selections))
        save_weights(state, out / f"{method}.safetensors")
        del state


def load_student(out, method, length, e25, device):
    if method == "E25":
        with torch.device("meta"):
            model = InklingModel(student_config(method, length))
        state = load_file(e25)
    else:
        cfg = InklingConfig(**json.loads((out / "teacher.json").read_text()))
        recipe = recipe_id(method)
        if method == "D6":
            # Pair the exact D3 FFNs with E25's pruned attention and loop backbone.
            base = student_config("E25", length)
            cfg = InklingConfig(**{**asdict(base), "moe_intermediate_size": cfg.moe_intermediate_size})
            with safe_open(e25, framework="pt", device="cpu") as source:
                state = {k: source.get_tensor(k) for k in source.keys() if ".mlp." not in k}
        else:
            state = load_file(out / "backbone.safetensors")
        model = DenseInkling(cfg, RECIPES[recipe].experts)
        state.update(load_file(out / f"{recipe}.safetensors"))
    model.to_empty(device=device)
    model.load_state_dict(state, strict=True)
    for block in model.transformer.h:
        block.attn.use_sdpa = True
    if method == "E25":
        model.set_moe_backend("grouped_mm" if torch.device(device).type == "cuda" else "torch")
    return model


def evaluate(model, args, device):
    model.eval()
    stream = batches(args.dataset, "val", args.length, device)
    bpt, count, fingerprint = validation_loss(model, stream, args.eval_steps)
    reference = args.output / "validation.sha256"
    if reference.exists() and reference.read_text().strip() != fingerprint:
        raise ValueError("Validation stream changed. Use a fresh output directory.")
    reference.write_text(fingerprint + "\n")
    return bpt, count


def benchmark(args, method, device="cuda"):
    torch.manual_seed(42)
    model = load_student(args.output, method, args.length, args.e25, device)
    counts = model.num_scaling_params()
    bpt, count = evaluate(model, args, device)
    result = dict(method=method, query_heads=model.config.n_heads,
                  ffn_width=getattr(model, "ffn_width", model.config.moe_intermediate_size),
                  estimated_flops_per_token=model.estimate_flops(1, args.length) / args.length, **counts,
                  eval_tokens=count, initial_bpt=bpt, initial_ppl=2 ** bpt)
    print(f"{method} | {counts['total']:,} parameters | initial PPL {2 ** bpt:.4f}", flush=True)
    if not args.steps:
        return result

    cuda = torch.device(device).type == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    model.train()
    model.enable_gradient_checkpointing()
    train = torch.compile(model, dynamic=False) if args.compile else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=cuda, foreach=False)
    stream = batches(args.dataset, "train", args.length, device, skip=args.calibration_steps)
    durations = []
    digest = hashlib.sha256()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sync()
    for step in range(args.steps):
        start = time.perf_counter()
        x, y = next(stream)
        lr = args.lr * min(1, (step + 1) / args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = train(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sync()
        dt = time.perf_counter() - start
        digest.update(x.cpu().numpy().tobytes())
        digest.update(y.cpu().numpy().tobytes())
        if not math.isfinite(loss.item()):
            raise ValueError(f"{method} non-finite loss at step {step}")
        if step >= args.warmup:
            durations.append(dt)
        if step == 0 or (step + 1) % 10 == 0:
            print(f"{method} step {step+1}/{args.steps} | loss {loss.item():.4f} | {dt:.3f}s", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    del optimizer, train
    model.zero_grad(set_to_none=True)
    final, _ = evaluate(model, args, device)
    result.update(final_bpt=final, final_ppl=2 ** final, train_tokens=args.steps * args.length,
                  tok_per_sec=args.length / statistics.mean(durations),
                  median_step_ms=1000 * statistics.median(durations), peak_gib=peak,
                  train_sha256=digest.hexdigest())
    return result


def report(out, methods, steps):
    rows = []
    for method in methods:
        path = out / f"{method}-{steps}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    if len({r.get("train_sha256") for r in rows}) > 1:
        raise ValueError("Training streams differ")
    metric = "final_ppl" if steps else "initial_ppl"
    rows.sort(key=lambda row: row[metric])
    if steps:
        for row in rows:
            row["pareto"] = not any(
                other["final_ppl"] <= row["final_ppl"] and other["tok_per_sec"] >= row["tok_per_sec"]
                and (other["final_ppl"] < row["final_ppl"] or other["tok_per_sec"] > row["tok_per_sec"])
                for other in rows
            )
    with (out / ("ranking.csv" if steps else "screen.csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        line = f"{row['method']:4} initial PPL {row['initial_ppl']:10.3f}"
        if steps:
            line += f" | final {row['final_ppl']:10.3f} | {row['tok_per_sec']:,.0f} tok/s"
            if row["pareto"]:
                line += " *"
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--e25", type=Path, default=Path(os.getenv("INKLING_INIT_WEIGHTS",
                                                                 ".cache/inkling-round6/E25.safetensors")))
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--calibration-steps", type=int, default=2)
    parser.add_argument("--eval-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30, help="Total updates including warmup, 0 for validation only")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--prepare", nargs="+", choices=RECIPES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.length <= 8192 or min(args.calibration_steps, args.eval_steps, args.warmup) < 1:
        parser.error("Use length 1–8192 and positive calibration, validation and warmup counts")
    if args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("Use a positive finite learning rate")
    if args.steps and args.steps <= args.warmup:
        parser.error("--steps must exceed --warmup, or use 0 for validation only")
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available() or COMPUTE_DTYPE != torch.bfloat16:
        parser.error("Run with python on one BF16 CUDA GPU")
    for key in ("DATASET_ROOT", "INKLING_TEACHER_PATH"):
        if not os.getenv(key):
            parser.error(f"Set {key}")
    args.dataset = Path(os.environ["DATASET_ROOT"]).resolve(strict=True)
    args.snapshot = Path(os.environ["INKLING_TEACHER_PATH"]).resolve(strict=True)
    args.e25 = args.e25.resolve()
    methods = list(dict.fromkeys(args.methods or RECIPES))
    if not args.methods and args.e25.is_file():
        methods.extend(("D6", "E25"))
    if {"D6", "E25"}.intersection(methods) and not args.e25.is_file():
        parser.error("Supply the Round 6 starting E25.safetensors via --e25")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(dataset=str(args.dataset), snapshot=str(args.snapshot), length=args.length,
                    calibration_steps=args.calibration_steps, eval_steps=args.eval_steps,
                    lr=args.lr, warmup=args.warmup, compile=args.compile, e25=str(args.e25))
    manifest = out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("Settings changed. Choose a fresh output directory.")
    if args.prepare:
        prepare(args, args.prepare)
        return
    if args.worker:
        row = benchmark(args, args.worker)
        dest = out / f"{args.worker}-{args.steps}.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(row, indent=2))
        temp.replace(dest)
        return
    manifest.write_text(json.dumps(settings, indent=2))
    required = dict.fromkeys(recipe_id(m) for m in methods if m != "E25")
    missing = [m for m in required if not (out / f"{m}.safetensors").exists()]
    if missing:
        subprocess.run([sys.executable, "-m", __package__ + ".run", *sys.argv[1:],
                        "--prepare", *missing], check=True)
    # Fresh processes isolate GPU allocator state and in-process compiler caches.
    for method in methods:
        if not (out / f"{method}-{args.steps}.json").exists():
            subprocess.run([sys.executable, "-m", __package__ + ".run", *sys.argv[1:],
                            "--worker", method], check=True)
        report(out, methods, args.steps)


if __name__ == "__main__":
    main()
