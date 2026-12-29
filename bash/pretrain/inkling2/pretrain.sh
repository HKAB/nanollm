#!/usr/bin/env bash
set -euo pipefail

: "${DATASET_ROOT:?Set DATASET_ROOT to the Inkling-tokenized parquet dataset}"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
NUM_ITERATIONS="${NUM_ITERATIONS:-200}"
MODEL_TAG="${MODEL_TAG:-inkling_moe}"
RESUME_FROM_STEP="${RESUME_FROM_STEP:--1}"

for name in NPROC_PER_NODE MAX_SEQ_LEN DEVICE_BATCH_SIZE GRAD_ACCUM_STEPS NUM_ITERATIONS; do
    if [[ ! ${!name} =~ ^[1-9][0-9]*$ ]]; then
        printf '%s must be a positive integer\n' "$name" >&2
        exit 2
    fi
done
microbatch_tokens=$((NPROC_PER_NODE * MAX_SEQ_LEN * DEVICE_BATCH_SIZE))
total_batch_size=$((microbatch_tokens * GRAD_ACCUM_STEPS))
eval_tokens=$((microbatch_tokens * 16))

if [[ "$RESUME_FROM_STEP" == -1 ]]; then
    : "${INKLING_TOKENIZER:?Set INKLING_TOKENIZER to the Inkling tokenizer directory or HF repository}"
    model_args=(--inkling-tokenizer "$INKLING_TOKENIZER")
elif [[ "$RESUME_FROM_STEP" =~ ^(0|[1-9][0-9]*)$ ]]; then
    model_args=(--resume-from-step "$RESUME_FROM_STEP")
else
    printf 'RESUME_FROM_STEP must be -1 or a nonnegative integer\n' >&2
    exit 2
fi

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"

exec torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" -m scripts.base_train -- \
    --run "$MODEL_TAG" \
    --model-tag "$MODEL_TAG" \
    --wandb-project nanollm \
    --wandb-tags "inkling2,moe,pretrain" \
    --inkling "${model_args[@]}" \
    --dataset-root "$DATASET_ROOT" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --num-iterations "$NUM_ITERATIONS" \
    --device-batch-size "$DEVICE_BATCH_SIZE" \
    --total-batch-size "$total_batch_size" \
    --embedding-lr 1e-5 \
    --unembedding-lr 5e-5 \
    --matrix-lr 5e-5 \
    --scalar-lr 5e-5 \
    --warmdown-ratio 0.1 \
    --warmup-steps 20 \
    --optimizer muon \
    --gradient-checkpointing \
    --inkling-sdpa \
    --moe-backend grouped_mm \
    --linear-cross-entropy-backend torch \
    --weight-decay 0.1 \
    --final-lr-frac 0.1 \
    --eval-every 50 \
    --eval-tokens "$eval_tokens" \
    --core-metric-every -1 \
    --sample-every -1 \
    --save-every 100 \
    --wandb-only-metrics \
    "$@"
