#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_TAG:?Set MODEL_TAG to the base checkpoint tag}"
: "${DATASET_ROOT:?Set DATASET_ROOT to packed SFT shards}"
: "${STEPS:?Set STEPS to the number of optimizer updates}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.chat_sft -- \
    --run "${RUN:-qwen-ma-sft}" \
    --model-tag "$MODEL_TAG" \
    --dataset-root "$DATASET_ROOT" \
    --num-iterations "$STEPS" \
    --max-seq-len 32768 \
    --device-batch-size 1 \
    --total-batch-size 524288 \
    --gradient-checkpointing --gradient-checkpointing-interval "${GC_INTERVAL:-1}" \
    --linear-cross-entropy-backend liger \
    --scalar-lr 3e-5 \
    --eval-every 100 --eval-tokens 1048576 \
    --direct-core-every 100 --direct-core-max-per-task 1000 \
    "$@"
