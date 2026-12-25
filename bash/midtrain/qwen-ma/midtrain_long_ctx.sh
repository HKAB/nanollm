#!/usr/bin/env bash
# 32K recovery from Option B. PROBE=1 runs four updates under a separate tag.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
root="${DATASET_ROOT:-/mnt/data/users/truongnp5/final_clean_data/long_ctx_32k/train}"
source_tag=qwen-ma-2b-midtrain-b
tag=qwen-ma-2b-long-32k
start=58953
if [[ ${PROBE:-0} == 1 ]]; then tag+=-probe; fi

settings=$(python3 - "$NANOLLM_CACHE_DIR/base_checkpoints" "$source_tag" "$tag" "$root" "$start" <<'PY'
import json
import os
import sys
import zipfile
from pathlib import Path

base,source,tag,data = map(Path,sys.argv[1:5])
start = int(sys.argv[5])
manifest = json.loads((data/"manifest.json").read_text())
steps = manifest["steps"]
if (manifest["seed"],manifest["world_size"],manifest["row_length"]) != (42,8,32769):
    sys.exit("Need the aligned 32K dataset from scripts.long_context")
if steps < 20 or steps > 960 or steps%20 or manifest["train_tokens"] != steps*1048576:
    sys.exit("Invalid dataset size")
if len(list(data.rglob("*.parquet"))) != 8*(steps//20+1):
    sys.exit("Incomplete 32K dataset")
if (base/tag).resolve()==(base/source).resolve():
    sys.exit("Cannot overwrite the source checkpoint")
if tag.name.endswith("-probe"):
    steps = 4
end = start + steps

def complete(folder,step):
    return zipfile.is_zipfile(folder/f"model_{step:06}.pt") and all(
        zipfile.is_zipfile(folder/f"optim_{step:06}_rank{i}.pt") for i in range(8))

for path in sorted((base/tag).glob("meta_*.json"),reverse=True):
    step = int(path.stem.split("_")[1])
    if not complete(base/tag,step):
        continue
    cfg = json.loads(path.read_text())["user_config"]
    if Path(cfg["dataset_root"]).resolve()!=data.resolve() or cfg["num_iterations"]!=end:
        sys.exit("Existing run has a different dataset or schedule")
    break
else:
    step = start
    if not complete(base/source,start):
        sys.exit(f"Wait for the complete {source} checkpoint at {start}")
    cfg = json.loads((base/source/f"meta_{step:06}.json").read_text())["user_config"]
print(step)
print(end)
# Existing trainer computes the multiplier against the global step.
# 0.05 + (1-0.05)*steps/(19*steps) = 0.10 at the handoff.
print(19*steps/end)
for env,key in [("QWEN_MODEL_PATH","pretrained_model_path"),("GEMMA_TOKENIZER_PATH","gemma_tokenizer_path")]:
    p = Path(os.getenv(env) or cfg[key])
    if not p.is_dir():
        sys.exit(f"Set {env} to the matching snapshot")
    print(p.resolve())
PY
)
mapfile -t values <<< "$settings"
step=${values[0]}
end=${values[1]}
if (( step >= end )); then echo "$tag already complete at step $step"; exit 0; fi
extra=()
if (( step == start )); then extra+=(--stage-from-tag "$source_tag"); fi
if [[ ${COMPILE:-0} != 1 ]]; then extra+=(--no-compile); fi
if [[ ${OFFLOAD:-0} == 1 ]]; then extra+=(--optimizer-state-offload); fi
cmd=(torchrun --standalone --nproc-per-node=8 -m scripts.base_train --
    --run "$tag" --model-tag "$tag" --resume-from-step "$step" "${extra[@]}"
    --wandb-project nanollm --wandb-tags "qwen-ma,2B,long-context,32k,8xh100"
    --pretrained-model-path "${values[3]}" --gemma-tokenizer-path "${values[4]}"
    --dataset-root "$root" --num-iterations "$end"
    --max-seq-len 32768 --device-batch-size 1 --total-batch-size 1048576
    --embedding-lr 1e-5 --unembedding-lr 3e-5 --matrix-lr 3e-5 --scalar-lr 3e-5
    --warmup-steps 0 --warmdown-ratio "${values[2]}" --final-lr-frac 0.05
    --optimizer muon --weight-decay 0.1 --linear-cross-entropy-backend liger
    --gradient-checkpointing --gradient-checkpointing-interval 1
    --eval-every 100 --eval-tokens 1048576 --core-metric-every -1 --sample-every -1
    --save-every 50 --max-checkpoints 3 "$@")
echo "$tag: $step -> $end, $((end-step)) updates remaining"
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
exec "${cmd[@]}"
