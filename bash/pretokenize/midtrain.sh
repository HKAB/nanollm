#!/usr/bin/env bash
# Run from the training checkout with its Python environment activated.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root="${MIDTRAIN_ROOT:-/mnt/data/users/truongnp5/final_clean_data/midtrain_public_v1}"
action="${1:-all}"
case "$action" in
    download|tokenize|all) ;;
    *) echo "Usage: bash $0 [download|tokenize|all]" >&2; exit 2 ;;
esac
if [[ "$action" != tokenize ]]; then
    python -m scripts.download_midtrain --out "$root/jsonl" \
        --mib "${MIB:-4096}" --workers "${WORKERS:-8}" --seed "${SEED:-42}"
fi
if [[ "$action" != download ]]; then
    [[ -s "$root/jsonl/complete.json" ]] || { echo "Incomplete download" >&2; exit 1; }
    # pretokenize.sh forwards trailing arguments to argparse, overriding its defaults.
    bash bash/pretokenize/pretokenize.sh \
        --input-dir "$root/jsonl/*.jsonl" \
        --output-dir "$root/parquet" \
        --leakage-index "$root/leakage.json" \
        --cpu-count "${CPUS:-16}"
    python - "$root/parquet" <<'PYTHON'
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
with sqlite3.connect((root.resolve() / "chunk_state.db").as_uri() + "?mode=ro", uri=True) as db:
    states = dict(db.execute("SELECT status, COUNT(*) FROM chunks GROUP BY status"))
if set(states) != {"DONE"} or not any(root.glob("*.parquet")):
    raise SystemExit(f"Check {root}/pipeline.log, incomplete tokenization: {states}")
print(f"Tokenization complete: {states}, output in {root}")
PYTHON
fi
