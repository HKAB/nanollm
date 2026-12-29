#!/usr/bin/env bash
# Run inside the student GPU allocation. Gemma runs on a separate server.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export NANOLLM_CACHE_DIR="${NANOLLM_CACHE_DIR:-$PWD/.cache/nanollm}"
export HF_HOME="${HF_HOME:-/mnt/data/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$NANOLLM_CACHE_DIR/opd_datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
: "${TEACHER:?Set TEACHER to the remote vLLM URL}"
source_model=sft
step=${SFT_STEP:-4250}
if [[ -n ${OPD_TAG:-} ]]; then
    source_model=opd
    step=${OPD_STEP:?Set OPD_STEP with OPD_TAG for a new stage}
fi
[[ "$step" =~ ^[0-9]+$ ]] || { echo "Invalid SFT_STEP" >&2; exit 2; }
step=$((10#$step))
printf -v tag "step_%05d" "$step"
tag=${OPD_TAG:-$tag}
printf -v checkpoint "%s/chat%s_checkpoints/%s/model_%06d.pt" "$NANOLLM_CACHE_DIR" "$source_model" "$tag" "$step"
[[ -f "$checkpoint" ]] || { echo "Missing $checkpoint. Check the selected source tag and step." >&2; exit 2; }
tokenizer=${TEACHER_TOKENIZER:-/mnt/data/huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475}
gpus=${GPUS:-4}
case "${1:-train}" in
    smoke)
        shift
        flags=(--prompt-file bash/opd/qwen-ma/smoke.jsonl --rollout-prompts "$gpus"
               --max-steps 1 --max-new-tokens 32 --save-every 0) ;;
    train)
        if (( $# )); then shift; fi
        : "${PROMPT_FILE:?Set PROMPT_FILE to the training JSONL or parquet file}"
        flags=(--prompt-file "$PROMPT_FILE" --prompt-column "${PROMPT_COLUMN:-prompt}"
               --rollout-prompts "${PROMPTS:-16}" --max-steps "${STEPS:-100}"
               --max-new-tokens "${MAX_NEW_TOKENS:-128}" --save-every "${SAVE_EVERY:-25}"
               --save-tag "${SAVE_TAG:-qwen-ma-gemma4-$tag-$(date +%Y%m%d-%H%M%S)}" --max-checkpoints 3) ;;
    *) echo "Use smoke or train" >&2; exit 2 ;;
esac
echo "Launching $gpus student ranks from $checkpoint"
exec "${PYTHON:-.venv/bin/python}" -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
    -m scripts.chat_opd --device-type cuda --model-source "$source_model" --model-tag "$tag" --model-step "$step" \
    --teacher-vllm-url "$TEACHER" --teacher-served-model "${TEACHER_MODEL:-gemma-4-31B-it}" \
    --teacher-tokenizer "$tokenizer" --teacher-batch-size 4 --objective sparse-jsd \
    --max-seq-len 2048 --rollout-batch-size 4 --device-batch-size 1 --lr "${LR:-1e-6}" \
    "${flags[@]}" "$@"
