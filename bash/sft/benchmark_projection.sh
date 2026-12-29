#!/usr/bin/env bash
# Run from an allocated shell. Each case reloads the original checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
export GPUS=${GPUS:-4} STEPS=${STEPS:-5}
export PYTHONUNBUFFERED=1
dataset=${DATASET_ROOT:-/mnt/data/users/truongnp5/sft_bilingual_v1}
out=${BENCH_DIR:-$PWD/.cache/sft-projection/$(date +%Y%m%d-%H%M%S)-$$}
mkdir -p "$out"
echo "Results: $out"
batch_tokens=${BATCH_TOKENS:-524288}
python_bin=python
if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
"$python_bin" - "$GPUS" <<'PY'
import sys, torch
visible = torch.cuda.device_count()
if visible < int(sys.argv[1]):
    sys.exit(f"Need {sys.argv[1]} visible GPUs, found {visible}. Run inside your original allocation shell.")
PY
run_case() {
    local name=$1 batch=$2 gc=$3
    shift 3
    echo "[$name] batch=$batch GC interval=$gc global=$batch_tokens steps=$STEPS"
    if GC_INTERVAL="$gc" bash bash/sft/qwen_ma.sh benchmark \
        --benchmark-packed --dataset-root "$dataset" --direct-core-every -1 \
        --device-batch-size "$batch" --total-batch-size "$batch_tokens" "$@" \
        2>&1 | tee "$out/$name.log"; then
        grep '^SFT_RESULT ' "$out/$name.log" >> "$out/results.log"
    elif [[ $name != dense_b1 ]] && grep -qiE 'CUDA out of memory|torch.OutOfMemoryError' "$out/$name.log"; then
        echo "[$name] OOM, skipping this configuration"
    else
        echo "[$name] failed. See $out/$name.log" >&2
        exit 1
    fi
}
run_case dense_b1 1 1 --check-projection
run_case assistant_b1 1 1 --assistant-only-lm-head
run_case dense_b2 2 1
run_case assistant_b2 2 1 --assistant-only-lm-head
if [[ ${TRY_B4:-0} == 1 ]]; then run_case assistant_b4 4 1 --assistant-only-lm-head; fi
if [[ ${TRY_GC2:-0} == 1 ]]; then run_case assistant_b1_gc2 1 2 --assistant-only-lm-head; fi
"$python_bin" - "$out/results.log" <<'PY'
import json,sys
rows = [json.loads(line.split(" ",1)[1]) for line in open(sys.argv[1])]
if len({(r["tokens"],r["supervised"]) for r in rows}) != 1:
    sys.exit("Timed token counts differed. Inspect the logs before comparing.")
print("projection  batch  GC  accum    tok/s    supervised/s  peak GiB  reserved GiB  vs baseline")
for r in rows:
    print(f"{'assistant' if r['assistant_only'] else 'dense':10} {r['batch']:5} {r['interval']:3} {r['accumulation']:6}"
          f" {r['tokens_s']:9,} {r['supervised_s']:15,} {r['peak_gib']:9.2f} {r['reserved_gib']:13.2f}"
          f" {r['tokens_s']/rows[0]['tokens_s']:11.2f}x")
PY
