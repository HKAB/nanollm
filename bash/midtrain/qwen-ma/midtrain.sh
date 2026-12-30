#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH}"
: "${GEMMA_TOKENIZER_PATH:?Set GEMMA_TOKENIZER_PATH}"
: "${DATASET_ROOT:?Set DATASET_ROOT}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"

tag=${MODEL_TAG:-qwen-ma-2b-midtrain-b}
end=${END_STEP:-58953}
# The stock pretraining launcher saves its final checkpoint at 57220.
start=${START_STEP:-57220}
source_tag=${SOURCE_TAG:-qwen-ma-2b}
step=$(python3 -m nanollm.stage "$source_tag" "$tag" "$start" "${NPROC_PER_NODE:-8}")
if (( step >= end )); then
    echo "Mid-training already complete at step $step"
    exit 0
fi
stage=()
if (( step == start )); then
    stage=(--stage-from-tag "$source_tag")
fi

cmd=(torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.base_train --
    --run "$tag" --model-tag "$tag" --resume-from-step "$step" "${stage[@]}"
    --wandb-project nanollm --wandb-tags "qwen-ma,2B,midtrain,8xh100,7.5B"
    --pretrained-model-path "$QWEN_MODEL_PATH" --gemma-tokenizer-path "$GEMMA_TOKENIZER_PATH"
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
