#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_TAG:?Set MODEL_TAG to the student checkpoint tag}"
: "${PROMPT_FILE:?Set PROMPT_FILE to prepared JSONL or Parquet prompts}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"

format=raw
if [[ -n ${TEACHER:-} ]]; then
    format=chat
    teacher=(--teacher-vllm-url "$TEACHER"
             --teacher-tokenizer "${TEACHER_TOKENIZER:?Set the teacher tokenizer path}")
elif [[ -n ${TEACHER_HF_MODEL:-} ]]; then
    teacher=(--teacher-hf-model "$TEACHER_HF_MODEL" --teacher-hf-backend transformers)
else
    teacher=(--teacher-model-tag "${TEACHER_MODEL_TAG:?Set TEACHER, TEACHER_HF_MODEL or TEACHER_MODEL_TAG}"
             --teacher-model-source "${TEACHER_MODEL_SOURCE:-sft}")
fi

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-4}" -m scripts.chat_opd -- \
    --model-source "${MODEL_SOURCE:-sft}" \
    --model-tag "$MODEL_TAG" \
    "${teacher[@]}" \
    --prompt-format "$format" \
    --prompt-file "$PROMPT_FILE" \
    --prompt-column "${PROMPT_COLUMN:-prompt}" \
    --rollout-prompts 16 \
    --max-seq-len 2048 \
    --max-steps 100 \
    --save-tag "${SAVE_TAG:-qwen-ma-opd-$(date +%Y%m%d-%H%M%S)}" \
    --save-every 25 --max-checkpoints 3 \
    "$@"
