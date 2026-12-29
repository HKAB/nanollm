#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export HF_HOME="${HF_HOME:-/mnt/data/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
if [[ -x "$PWD/.venv/bin/torchrun" ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"
export WANDB_MODE="${WANDB_MODE:-offline}"
gpus=${GPUS:-8}
mode=${1:?Specify benchmark or train}
shift
case "$mode" in
    benchmark)
        flags=(--benchmark-steps "${STEPS:-2}" --load-optimizer 0
            --total-batch-size "$((gpus * 32768 * 2))"
            --direct-core-every 1 --direct-core-max-per-task 4) ;;
    train)
        flags=(--dataset-root "${DATASET_ROOT:-/mnt/data/users/truongnp5/sft_bilingual_v1}"
            --num-iterations "${STEPS:?Set STEPS to the number of optimizer updates}"
            --total-batch-size 524288 --eval-every 100 --eval-tokens 1048576
            --direct-core-every 100 --direct-core-max-per-task 1000
            --run "${RUN:-qwen-ma-sft}") ;;
    *) echo "Use benchmark or train" >&2; exit 2 ;;
esac
exec torchrun --standalone --nproc-per-node="$gpus" -m scripts.chat_sft -- \
    --model-tag qwen-ma-2b-long-32k-gc2 --model-step 59913 \
    --pretokenized --max-seq-len 32768 --device-batch-size 1 \
    --gradient-checkpointing --gradient-checkpointing-interval "${GC_INTERVAL:-1}" \
    --linear-cross-entropy-backend liger --scalar-lr 3e-5 \
    "${flags[@]}" "$@"
