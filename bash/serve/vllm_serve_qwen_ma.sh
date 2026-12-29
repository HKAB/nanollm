#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the exported Qwen-MA directory}"

exec vllm serve "$MODEL_PATH" \
    --served-model-name "${MODEL_NAME:-qwen-ma}" \
    --port "${PORT:-8032}" \
    --language-model-only \
    --max-model-len 32768 \
    --max-num-seqs 16 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.7 \
    --no-enable-prefix-caching --enforce-eager \
    --chat-template-content-format string \
    "$@"
