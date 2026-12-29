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

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-4}" -m scripts.chat_rl_grpo -- \
    --task ifbench \
    --dataset-root "$DATASET_ROOT" \
    --model-source "${MODEL_SOURCE:-opd}" \
    --model-tag "$MODEL_TAG" \
    --run "${RUN_NAME:-qwen-ma-ifbench-grpo}" \
    --ratio-level token \
    --rollout-prompts 128 --num-samples 8 \
    --rollout-batch-size 128 --minibatch-size 64 --device-batch-size 2 \
    --max-new-tokens 1024 \
    --lr 5e-7 --kl-beta 0.01 \
    --eval-every 20 --eval-examples 128 \
    --save-tag "${SAVE_TAG:-qwen-ma-grpo-$(date +%Y%m%d-%H%M%S)}" \
    --save-every 25 --max-checkpoints 3 \
    "$@"
