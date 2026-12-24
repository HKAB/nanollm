#!/usr/bin/env bash
# Option B, 8 x H100. Repeat the same command to resume after interruption.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
DATASET_ROOT="${DATASET_ROOT:-/mnt/data/users/truongnp5/final_clean_data/midtrain_b/train}"
tag=qwen-ma-2b-midtrain-b
end=58953

# Read the original snapshot paths from the checkpoint. Ignore interrupted
# saves whose torch archives are missing their zip central directory.
settings=$(python3 - "$NANOLLM_CACHE_DIR/base_checkpoints" "$tag" "$DATASET_ROOT" <<'PY'
import json
import os
import sys
import zipfile
from pathlib import Path

base, tag, data = map(Path, sys.argv[1:])
source = base / "qwen-ma-2b"
dest = base / tag
if source.resolve() == dest.resolve():
    sys.exit("Refusing to write to the base checkpoint directory")
manifest = json.loads((data / "manifest.json").read_text())
if (manifest["world_size"], manifest["seed"], manifest["train_tokens"]) != (8, 42, 7536640000):
    sys.exit("Expected the Option B training manifest")
if len(list(data.rglob("*.parquet"))) != 408:
    sys.exit("Expected 400 train and 8 validation shards")

def complete(folder, step):
    files = [folder / f"model_{step:06}.pt"]
    files.extend(folder / f"optim_{step:06}_rank{i}.pt" for i in range(8))
    return all(zipfile.is_zipfile(p) for p in files)

for meta in sorted(dest.glob("meta_*.json"), reverse=True):
    step = int(meta.stem.split("_")[1])
    if not complete(dest, step):
        continue
    config = json.loads(meta.read_text())["user_config"]
    if Path(config["dataset_root"]).resolve() != data.resolve():
        sys.exit("Mid-training checkpoint belongs to a different dataset")
    break
else:
    step = 51800
    if not complete(source, step):
        sys.exit(f"Missing or incomplete model/optimizer shards in {source} at {step}")
    config = json.loads((source / "meta_051800.json").read_text())["user_config"]

print(step)
for env, key in [("QWEN_MODEL_PATH","pretrained_model_path"), ("GEMMA_TOKENIZER_PATH","gemma_tokenizer_path")]:
    path = Path(os.environ.get(env) or config[key])
    if not path.is_dir():
        sys.exit(f"Missing {path}. Set {env} to the matching snapshot.")
    print(path.resolve())
PY
)
mapfile -t values <<< "$settings"
step=${values[0]}
if (( step >= end )); then
    echo "Mid-training already complete at step $step"
    exit 0
fi
stage=()
if (( step == 51800 )); then
    stage=(--stage-from-tag qwen-ma-2b)
fi

# 7,552 cooldown steps over the global schedule match the previous LR
# multiplier at 51,800 (0.9525) and decay to 0.10 without a new warmup.
echo "Option B: $step -> $end, $((end-step)) updates remaining, output $tag"
cmd=(torchrun --standalone --nproc-per-node=8 -m scripts.base_train --
    --run "$tag" --model-tag "$tag" --resume-from-step "$step" "${stage[@]}"
    --wandb-project nanollm --wandb-tags "qwen-ma,2B,midtrain,8xh100,7.5B"
    --pretrained-model-path "${values[1]}" --gemma-tokenizer-path "${values[2]}"
    --dataset-root "$DATASET_ROOT" --num-iterations "$end"
    --max-seq-len 8192 --device-batch-size 2 --total-batch-size 1048576
    --embedding-lr 1e-5 --unembedding-lr 3e-5 --matrix-lr 3e-5 --scalar-lr 3e-5
    --warmup-steps 0 --warmdown-ratio 0.1281 --final-lr-frac 0.1
    --optimizer muon --weight-decay 0.1 --linear-cross-entropy-backend torch
    --gradient-checkpointing --gradient-checkpointing-interval 4
    --eval-every 500 --eval-tokens 1048576
    --core-metric-every 2000 --core-metric-max-per-task 1000
    --sample-every 0 --save-every 100 --max-checkpoints 5
    "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    echo
    exit 0
fi
exec "${cmd[@]}"
