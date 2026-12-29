#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH}"
: "${GEMMA_TOKENIZER_PATH:?Set GEMMA_TOKENIZER_PATH}"
: "${DATASET_ROOT:?Set DATASET_ROOT}"

export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-HKAB/nanollm-core}"

source_tag=${SOURCE_TAG:-qwen-ma-2b-midtrain-b}
tag=${MODEL_TAG:-qwen-ma-2b-long-32k-gc2}
step=${START_STEP:-58953}
steps=${STEPS:-960}
if [[ ${PROBE:-0} == 1 ]]; then
    tag+=-probe
    steps=4
fi
end=$((step + steps))
# Match the 0.10 handoff multiplier while decaying to 0.05.
warmdown=$(python3 -c 'import sys; print(19 * int(sys.argv[1]) / int(sys.argv[2]))' "$steps" "$end")
python3 -m nanollm.stage "$source_tag" "$tag" "$step" "${NPROC_PER_NODE:-8}" --fresh

extra=(--stage-from-tag "$source_tag")
if [[ ${COMPILE:-0} != 1 ]]; then extra+=(--no-compile); fi
if [[ ${OFFLOAD:-0} == 1 ]]; then extra+=(--optimizer-state-offload); fi
cmd=(torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" -m scripts.base_train --
    --run "$tag" --model-tag "$tag" --resume-from-step "$step" "${extra[@]}"
    --wandb-project nanollm --wandb-tags "qwen-ma,2B,long-context,32k,8xh100"
    --pretrained-model-path "$QWEN_MODEL_PATH" --gemma-tokenizer-path "$GEMMA_TOKENIZER_PATH"
    --dataset-root "$DATASET_ROOT" --num-iterations "$end"
    --max-seq-len 32768 --device-batch-size 4 --total-batch-size 1048576
    --embedding-lr 1e-5 --unembedding-lr 3e-5 --matrix-lr 3e-5 --scalar-lr 3e-5
    --warmup-steps 0 --warmdown-ratio "$warmdown" --final-lr-frac 0.05
    --optimizer muon --weight-decay 0.1 --linear-cross-entropy-backend liger
    --gradient-checkpointing --gradient-checkpointing-interval 2
    --eval-every 100 --eval-tokens 1048576 --core-metric-every -1 --sample-every -1
    --save-every 50 --max-checkpoints 3 "$@")
echo "$tag: $step -> $end, $((end-step)) updates remaining"
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
exec "${cmd[@]}"
