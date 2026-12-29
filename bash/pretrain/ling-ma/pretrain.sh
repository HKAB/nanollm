#!/usr/bin/env bash
set -euo pipefail

: "${LING_MODEL_PATH:?Set LING_MODEL_PATH}"
: "${GEMMA_TOKENIZER_PATH:?Set GEMMA_TOKENIZER_PATH}"
: "${DATASET_ROOT:?Set DATASET_ROOT}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.base_train -- \
    --run ling-ma-tiny \
    --model-tag ling-ma-tiny \
    --wandb-project nanollm \
    --wandb-tags "ling-ma,tiny,pretrain" \
    --gradient-checkpointing \
    --moe-bias-update-rate 1e-3 \
    --no-compile \
    --pretrained-model-path "$LING_MODEL_PATH" \
    --gemma-tokenizer-path "$GEMMA_TOKENIZER_PATH" \
    --dataset-root "$DATASET_ROOT" \
    --max-seq-len 8192 \
    --num-iterations 57220 \
    --device-batch-size 2 \
    --total-batch-size 1048576 \
    --embedding-lr 5e-5 \
    --unembedding-lr 5e-5 \
    --matrix-lr 5e-5 \
    --scalar-lr 5e-5 \
    --warmdown-ratio 0.1 \
    --warmup-steps 2000 \
    --optimizer muon \
    --weight-decay 0.1 \
    --final-lr-frac 0.1 \
    --eval-every 1000 \
    --eval-tokens 1048576 \
    --core-metric-every 1000 \
    --core-metric-max-per-task 1000 \
    --sample-every 1000 \
    --save-every 5000 \
    "$@"
