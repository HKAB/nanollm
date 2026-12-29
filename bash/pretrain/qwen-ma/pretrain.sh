#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH}"
: "${GEMMA_TOKENIZER_PATH:?Set GEMMA_TOKENIZER_PATH}"
: "${DATASET_ROOT:?Set DATASET_ROOT}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.base_train -- \
    --run qwen-ma-2b \
    --model-tag qwen-ma-2b \
    --wandb-project nanollm \
    --wandb-tags "qwen-ma,2B,pretrain,8xh100,60B" \
    --pretrained-model-path "$QWEN_MODEL_PATH" \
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
    --linear-cross-entropy-backend liger \
    --weight-decay 0.1 \
    --final-lr-frac 0.1 \
    --eval-every 10 \
    --eval-tokens 1048576 \
    --core-metric-every 10 \
    --core-metric-max-per-task 1000 \
    --sample-every 10 \
    --save-every 5000 \
    "$@"
