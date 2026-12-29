#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
mode=${1:-mixed}
if (( $# )); then shift; fi
case "$mode" in
    mixed) seq=6144; gen=256; batch=2; flags=() ;;
    long) seq=16384; gen=256; batch=1; flags=(--gradient-checkpointing) ;;
    thinking) echo "Gemma OPD is direct-answer only. Thinking replay is disabled." >&2; exit 2 ;;
    *) echo "Use mixed or long" >&2; exit 2 ;;
esac
export PROMPT_FILE="${POOL:-/mnt/data/users/truongnp5/opd_prompts_v3}/$mode.jsonl"
export PROMPT_COLUMN=messages
export MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-$gen}
export SAVE_TAG=${SAVE_TAG:-opd-$mode-$(date +%Y%m%d-%H%M%S)}
echo "OPD mode=$mode data=$PROMPT_FILE save=$SAVE_TAG"
exec bash bash/opd/qwen-ma/vllm.sh train --max-seq-len "$seq" --rollout-batch-size "$batch" \
    --teacher-batch-size "$batch" "${flags[@]}" "$@"
