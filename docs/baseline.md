# Measuring training speed

The [front-page baseline](../README.md#speed-baseline) measures how fast the trainer processes packed tokens, including the optimizer update. It excludes data preparation, evaluation, generation, and checkpoint writes. For SFT this counts all input positions, including prompts and padding. Only assistant replies contribute to the training loss.

## Reference run

One NVIDIA H100 80 GB HBM3 trained Qwen3.5-0.8B-Base in BF16 on [revision e1c52ea](https://github.com/HKAB/nanollm/commit/e1c52ea757ba803070d2906022abac55a01a8643). The environment used Python 3.10, PyTorch 2.9.1+cu128, FlashAttention 3, Flash Linear Attention 0.5.0, and Liger 0.8.2. Model compilation was disabled. Optimizer kernels compiled separately.

Each stage ran 60 updates of two 2,048-token sequences. We discarded the first 10 updates to let kernels warm up. The remaining 50 updates processed 204,800 tokens per stage. Throughput is that total divided by the sum of the logged update times.

| Stage | Timed updates | Time | Tokens/s |
| --- | ---: | ---: | ---: |
| Continued pretraining | 50 | 23.825 s | 8,596 |
| Packed supervised fine-tuning | 50 | 23.111 s | 8,862 |

See the [per-update timings](baseline.csv) for all 60 updates, including warmup. This is one run on one GPU. Expect variation across hardware, software versions, and batches. A faster run alone says nothing about answer quality.

## Repeat the run

Start in the repository root with the [training environment](README.md#install) active. Use Bash and one GPU. Set `QWEN_MODEL_PATH` to a local [base snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68). Export `PRETRAIN_FILE` and `SFT_FILE` to the downloaded Parquet files linked below.

- [Vietnamese Wikipedia](https://huggingface.co/datasets/hkab/open-vietnamese-pretrain/blob/04b718935bfe286ccc1a2bb469a4c3bee2ce6275/data/vi_wiki/vi-finewiki-082025-00000.parquet) supplies the first 8,192 documents.
- [UltraData](https://huggingface.co/datasets/hkab/open-vietnamese-sft/blob/e123b9aa53b4673eae3ff978721cad5581a2f2b2/data/ultradata/train-00000.parquet) supplies the first 2,048 conversations.

The reference run used local copies of these releases. Splitting alternating rows into two files gives the loader separate shards for training and validation. Keep the packed files unchanged when comparing code changes.

```bash
set -euo pipefail
export NPROC_PER_NODE=1 MODEL_TAG=baseline OMP_NUM_THREADS=4 WANDB_MODE=disabled
mkdir -p .cache
NANOLLM_CACHE_DIR="$(mktemp -d "$PWD/.cache/baseline.XXXXXX")"
export NANOLLM_CACHE_DIR
d="$NANOLLM_CACHE_DIR"
python - <<'PY'
import os
from pathlib import Path
import orjson
import pyarrow.parquet as pq

out = Path(os.environ["NANOLLM_CACHE_DIR"])
for mode, source, count, field in [
    ("base", "PRETRAIN_FILE", 8192, "text"),
    ("sft", "SFT_FILE", 2048, "messages"),
]:
    file = pq.ParquetFile(os.environ[source])
    rows = next(file.iter_batches(batch_size=count, columns=[field])).to_pylist()
    assert len(rows) == count and all(field in row for row in rows)
    for i in range(2):
        with (out / f"{mode}{i}.jsonl").open("wb") as stream:
            for row in rows[i::2]:
                stream.write(orjson.dumps(row) + b"\n")
PY

bash bash/pretokenize/pretokenize.sh --input-dir "$d/base*.jsonl" \
    --output-dir "$d/base" --cpu-count 1 --chunk-size 2048 --tokenizer "$QWEN_MODEL_PATH"
bash bash/pretokenize/pretokenize_sft.sh --input-dir "$d/sft*.jsonl" \
    --output-dir "$d/sft" --cpu-count 1 --seq-len 2049 --tokenizer "$QWEN_MODEL_PATH"
```

Run both stages in the same shell. SFT starts from the final pretraining checkpoint and restores its optimizer state.

```bash
args=(--run dummy --no-compile --num-iterations 60 --max-seq-len 2048
      --device-batch-size 2 --total-batch-size 4096 --sample-every -1
      --eval-every -1 --linear-cross-entropy-backend liger)
DATASET_ROOT="$d/base" bash bash/pretrain/qwen/pretrain.sh "${args[@]}" \
    --model-tag "$MODEL_TAG" --core-metric-every -1 --warmup-steps 10 2>&1 | tee "$d/base.log"
DATASET_ROOT="$d/sft" bash bash/sft/qwen/sft.sh "${args[@]}" \
    --direct-core-every -1 2>&1 | tee "$d/sft.log"

python - <<'PY'
import os, re
from pathlib import Path

for stage in ("base", "sft"):
    log = (Path(os.environ["NANOLLM_CACHE_DIR"]) / f"{stage}.log").read_text()
    steps = re.findall(r"step (\d+)/0*60 .*?dt: ([\d.]+)ms", log)
    assert [int(n) for n, _ in steps] == list(range(1, 61)), stage
    seconds = sum(float(ms) for _, ms in steps[10:]) / 1000
    print(f"{stage}  {seconds:.3f} s  {50 * 4096 / seconds:,.0f} tokens/s")
PY
```

## Working with a coding agent

Give the agent the same packed data, GPU, and starting checkpoint for each comparison. A useful first task is to ask it to [profile one slow operation](base-training-performance.md#find-expensive-model-components), change only that operation, and repeat the benchmark. Check numerical agreement, loss, and peak GPU memory alongside speed. Repeat close results before claiming a gain.
