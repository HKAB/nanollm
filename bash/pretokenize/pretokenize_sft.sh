#!/usr/bin/env bash
set -euo pipefail

# Store one extra token for next-token targets.
exec python -m scripts.pretokenize --mode sft --seq-len 8193 "$@"
