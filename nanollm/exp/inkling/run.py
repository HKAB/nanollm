"""Run the matched sweep from the repository root, reusing completed runs on retry."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from . import METHODS
from .plot import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true",
                        help="Screen all methods at 65,536 tokens/update for 200 updates on eight GPUs")
    parser.add_argument("--steps", type=int, help="Override the preset update count")
    parser.add_argument("--calibration-steps", type=int, default=64)
    parser.add_argument("--calibration-length", type=int, default=128)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 200 if args.quick else 191
    if min(args.steps, args.calibration_steps, args.calibration_length) < 1 or args.calibration_length > 8192:
        parser.error("Positive steps and calibration length up to 8192 required")
    output = args.output.resolve()
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    for key in ("DATASET_ROOT", "INKLING_TEACHER_PATH"):
        if not env.get(key):
            parser.error(f"Set {key}")
        env[key] = str(Path(env[key]).resolve(strict=True))
    snapshot = Path(env["INKLING_TEACHER_PATH"])
    if not any((snapshot / name).is_file() for name in ("model.safetensors.index.json", "model.safetensors")):
        parser.error("Expected an Inkling-2-Mini-Base safetensors snapshot")
    if "models--thinkingmachines--Inkling-2-Mini" in snapshot.parts:
        parser.error("Point INKLING_TEACHER_PATH to Inkling-2-Mini-Base for this sweep")
    world = int(env.get("NPROC_PER_NODE", "8"))
    sequences = 8 if args.quick else 64
    if world < 1 or sequences % world:
        parser.error(f"NPROC_PER_NODE must divide {sequences}")
    batch_tokens = sequences * 8192
    eval_every, eval_tokens = (25, 262144) if args.quick else (19, 1048576)
    env.update(MAX_SEQ_LEN="8192", DEVICE_BATCH_SIZE="1", GRAD_ACCUM_STEPS=str(sequences // world),
               NUM_ITERATIONS=str(args.steps), RESUME_FROM_STEP="-1", PYTORCH_ALLOC_CONF="expandable_segments:True")
    settings = dict(snapshot=env["INKLING_TEACHER_PATH"], dataset=env["DATASET_ROOT"], world=world,
                    steps=args.steps, calibration_steps=args.calibration_steps,
                    calibration_length=args.calibration_length, tokens_per_update=batch_tokens)
    if args.quick:
        settings.update(quick=True, eval_every=eval_every, eval_tokens=eval_tokens)
    env["NPROC_PER_NODE"] = str(world)
    manifest = output / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("Settings differ from the previous sweep. Use a new output directory.")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(settings, indent=2))
    print(f"{args.steps * batch_tokens:,} tokens per method, {world} GPUs, 8192 context", flush=True)

    def run(command, marker):
        if marker.exists():
            print(f"Already completed {marker.stem}", flush=True)
            return
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=root, env=env, check=True)
            marker.touch()

    if any(method in ("E1", "E2", "E3", "E4") for method in args.methods):
        run(["torchrun", "--standalone", f"--nproc-per-node={world}", "-m", "nanollm.exp.inkling.prepare",
             settings["snapshot"], settings["dataset"], str(output),
             "--steps", str(args.calibration_steps), "--length", str(args.calibration_length)],
            output / "prepare.done")
    for method in args.methods:
        env["MODEL_TAG"] = f"inkling-{output.name}-{method}"
        run(["bash", "bash/pretrain/inkling2/pretrain.sh", "--inkling-experiment-dir", str(output),
             "--inkling-experiment", method, "--eval-every", str(eval_every), "--eval-tokens", str(eval_tokens),
             "--save-every", "-1", "--warmup-steps", str(min(20, args.steps)),
             "--wandb-tags", f"inkling2,pretrain,{method}"], output / f"{method}.done")
        if not args.dry_run:
            report(output)


if __name__ == "__main__":
    main()
