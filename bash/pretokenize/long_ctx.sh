#!/usr/bin/env bash
# Uses Option B's original Gemma-tokenized VI corpus, plus streaming English sources.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NANOLLM_CORE_DATASET="${NANOLLM_CORE_DATASET:-hkab/nanollm-core}"
exec python3 -m scripts.long_context "$@"
