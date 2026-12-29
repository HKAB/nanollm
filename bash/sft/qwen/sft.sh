#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_TAG:?Set MODEL_TAG}"
: "${DATASET_ROOT:?Set DATASET_ROOT}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.chat_sft -- \
    --run qwen_0.8B_sft \
    --model-tag "$MODEL_TAG" \
    --load-optimizer 1 \
    --no-compile \
    --dataset-root "$DATASET_ROOT" \
    --max-seq-len 8192 \
    --num-iterations 3000 \
    --device-batch-size 2 \
    --total-batch-size 262144 \
    --embedding-lr 1e-5 \
    --unembedding-lr 1e-5 \
    --matrix-lr 1e-5 \
    --init-lr-frac 1.0 \
    --warmup-ratio 0.03 \
    --warmdown-ratio 0.6 \
    --final-lr-frac 0.05 \
    --eval-every 200 \
    --eval-tokens 1048576 \
    --save-every 500 \
    --sample-every 500 \
    --sample-max-tokens 64 \
    --chatcore-every -1 \
    "$@"
