#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_TAG:?Set MODEL_TAG to the student checkpoint tag}"
if [[ -n ${IFBENCH_ROOT:-} ]]; then
    export PYTHONPATH="$IFBENCH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    DATASET_ROOT="${DATASET_ROOT:-$IFBENCH_ROOT/data/vi_rl_core_improved}"
fi
: "${DATASET_ROOT:?Set IFBENCH_ROOT or supply DATASET_ROOT with IFBench installed}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.chat_rl_grpo -- \
    --task ifbench \
    --dataset-root "$DATASET_ROOT" \
    --model-source "${MODEL_SOURCE:-opd}" \
    --model-tag "$MODEL_TAG" \
    --run "${RUN_NAME:-qwen-ma-ifbench-grpo}" \
    --ratio-level token \
    --rollout-prompts 16 --num-samples 8 \
    --rollout-batch-size 16 --minibatch-size 16 --device-batch-size 1 \
    --max-new-tokens 512 \
    --lr 1e-6 \
    --eval-every 100 --eval-examples 64 \
    --save-tag "${SAVE_TAG:-qwen-ma-grpo-$(date +%Y%m%d-%H%M%S)}" \
    --save-every 100 --max-checkpoints 3 \
    "$@"
