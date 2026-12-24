#!/usr/bin/env bash
# Rebuild in a new sibling of midtrain_public_v1 on the training filesystem.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root="${1:?Supply a new output directory under final_clean_data}"
root="$(realpath -m "$root")"
mkdir "$root"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python -m scripts.option_b_extra "$root"
python scripts/option_b_stem.py "$root" \
    /mnt/data/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/tokenizer.json
for source in rqa mcq math code; do
    dest=extra
    if [[ "$source" == code ]]; then dest=code_extra; fi
    bash bash/pretokenize/pretokenize.sh \
        --input-dir "$root/jsonl/$source.jsonl" --output-dir "$root/$dest" \
        --leakage-index "$root/$source-leakage.json" --cpu-count 16 --write-threshold 1000
done
python scripts/option_b_mix.py "$root"
