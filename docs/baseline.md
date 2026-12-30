# Compare model training speed

The [model table](../README.md#speed-baseline) covers every launcher in [bash/pretrain](../bash/pretrain). Each row measures a separate model training on documents. The MA variants use the Gemma 4 vocabulary. Inkling 2 starts from scratch. The other recipes load pretrained weights.

## What we measured

- One NVIDIA H100 80 GB HBM3 per run. Python 3.10.12, PyTorch 2.9.1 with CUDA 12.8, BF16, and Triton 3.5.1 on [revision a26f07f](https://github.com/HKAB/nanollm/commit/a26f07f14dd203e3778aadfea8e59cc02a5cd76f).
- The first 8,192 documents from [Open Vietnamese Pretrain, Vietnamese Wikipedia](https://huggingface.co/datasets/hkab/open-vietnamese-pretrain/blob/04b718935bfe286ccc1a2bb469a4c3bee2ce6275/data/vi_wiki/vi-finewiki-082025-00000.parquet). Each recipe uses its own tokenizer.
- Two sequences of 2,048 tokens per optimizer update, with no gradient accumulation. Model compilation is disabled. Optimizer kernels compile separately.
- We retain each recipe’s attention, loss, and activation checkpointing settings and use a 10-step learning rate warmup. We disable evaluation and sampling. We measure synchronized updates with `--perf`, excluding data preparation and checkpoint writes.
- We ignore the first 10 updates and time the next 50. Throughput equals **204,800 tokens divided by the total measured seconds**. [Raw update times in milliseconds](baseline.csv) include the warmup rows.

## Results

| Recipe | Time for 50 updates | Tokens/s | Peak GPU allocation |
| --- | ---: | ---: | ---: |
| qwen | 23.561 s | 8,692 | 17.71 GiB |
| qwen-ma | 40.032 s | 5,116 | 17.96 GiB |
| ling | 159.373 s | 1,285 | 47.23 GiB |
| ling-ma | 173.257 s | 1,182 | 49.61 GiB |
| inkling2 | 33.561 s | 6,102 | 39.50 GiB |

Peak allocation is the maximum memory allocated by PyTorch during any of the 60 updates. The stock Ling launcher also records phase timings on every step. Two jobs shared the node on separate GPUs, so host load may affect the numbers.

The reference environment used Flash Linear Attention 0.5.0 and Liger Kernel 0.8.2. These versions differ from the installation guide’s training pins. Qwen and Qwen-MA used FlashAttention 3, Flash Linear Attention, and Liger loss. Inkling 2 used PyTorch SDPA, grouped matrix multiplication, and PyTorch loss. Ling and Ling-MA used FlashAttention 3, Flash Linear Attention KDA, PyTorch expert routing, and Liger loss.

These are single-GPU runs. The benchmark uses the local optimizer path that skips experts with no gradients. We did not test multi-GPU performance or how unused experts are handled across ranks.

When testing an optimization, compare the same model before and after the change. Keep the packed files, starting weights, and hardware fixed. Compare loss and peak memory as well as throughput. See [profiling instructions](base-training-performance.md) to isolate expensive operations.

## Parameter counts

These are the sizes of the models in the timed runs. The trainer counts each parameter once with `sum(p.numel() for p in model.parameters())`. The totals include the entire input embedding and output tables. They exclude gradients, optimizer state, and buffers.

| Recipe | Total parameters | Active per token | Input embedding | Output table |
| --- | ---: | ---: | ---: | ---: |
| qwen | 1,006,672,704 | 1,006,672,704 | 254,279,680 | 254,279,680 |
| qwen-ma | 1,034,984,256 | 1,034,984,256 | 268,435,456 | 268,435,456 |
| ling | 7,893,389,856 | 1,381,732,896 | 241,434,624 | 241,434,624 |
| ling-ma | 8,215,826,976 | 1,704,170,016 | 402,653,184 | 402,653,184 |
| inkling2 | 2,594,398,208 | 568,549,376 | 204,859,392 | 204,859,392 |

**Active per token** is an architecture estimate. We count all non-routed weights, including the full input embedding table even though a token looks up just one row. For routed layers we count only the experts selected for one token. This convention lets us compare model sizes, but it does not measure arithmetic operations or memory traffic.

- **Qwen** is dense. The source checkpoint shares the input embedding with the output projection. The [checkpoint loader](../nanollm/checkpoint_manager.py) clones the output weights, so the training model stores two independent tables. The MA variants of Qwen and Ling use a larger vocabulary, increasing both tables.
- **Ling** has one dense layer and 23 layers that each select 8 of 128 routed experts. The shared expert stays active. Subtract `23 × (128 − 8) × 3 × 1,536 × 512` unused expert weights from each total. See [Ling routing](../nanollm/models/ling.py).
- **Inkling 2** selects 2 of 48 experts in each of 16 stored layers. Subtract `16 × (48 − 2) × 3 × 1,024 × 896` unused expert weights. Its middle eight layers run three times. Counting those repeated uses gives **727,377,920 parameter applications per token** under the [trainer’s loop adjustment](../nanollm/models/inkling.py).

## Reproduce a row

From the repository root, activate the [training environment](README.md#install) and set `RECIPE` to a directory name from the table. Export the required paths for that recipe. The model directories must contain the tokenizer, configuration, and weights. Tokenizer directories only need `tokenizer.json`.

| Recipe | Required paths |
| --- | --- |
| `qwen` | `QWEN_MODEL_PATH` for [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) |
| `qwen-ma` | `QWEN_MODEL_PATH` and `GEMMA_TOKENIZER_PATH` |
| `ling` | `LING_MODEL_PATH` for [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) |
| `ling-ma` | `LING_MODEL_PATH` and `GEMMA_TOKENIZER_PATH` |
| `inkling2` | `INKLING_TOKENIZER` for [Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) |

For both MA variants use the [Gemma 4 tokenizer](https://huggingface.co/google/gemma-4-E2B-it/tree/3e22461f65e89153144f8adb70e3b8c2cc9845a7). Export `PRETRAIN_FILE` pointing to the downloaded Wikipedia Parquet file above. This example alternates input rows between two shards so the trainer can reserve one for validation. Use a fresh cache directory for each run.

```bash
set -euo pipefail
: "${RECIPE:?Choose a recipe from the table}"
export RECIPE PRETRAIN_FILE
mkdir -p .cache
NANOLLM_CACHE_DIR="$(mktemp -d "$PWD/.cache/benchmark.XXXXXX")"
export NANOLLM_CACHE_DIR
export DATASET_ROOT="$NANOLLM_CACHE_DIR/data"
export NPROC_PER_NODE=1 OMP_NUM_THREADS=4 WANDB_MODE=disabled
export MAX_SEQ_LEN=2048 DEVICE_BATCH_SIZE=2 GRAD_ACCUM_STEPS=1 NUM_ITERATIONS=60
export MODEL_TAG="$RECIPE"

python - <<'PY'
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

settings = {
    "qwen": ("QWEN_MODEL_PATH", "<|endoftext|>"),
    "ling": ("LING_MODEL_PATH", "<|endoftext|>"),
    "inkling2": ("INKLING_TOKENIZER", "<|content_model_end_sampling|>"),
    "qwen-ma": ("GEMMA_TOKENIZER_PATH", "<eos>"),
    "ling-ma": ("GEMMA_TOKENIZER_PATH", "<eos>"),
}
directory, eos = settings[os.environ["RECIPE"]]
tokenizer = Tokenizer.from_file(str(Path(os.environ[directory]) / "tokenizer.json"))
tokenizer.no_padding()
tokenizer.no_truncation()
stop = tokenizer.token_to_id(eos)
assert stop is not None, eos
out = Path(os.environ["DATASET_ROOT"])
out.mkdir()
source = pq.ParquetFile(os.environ["PRETRAIN_FILE"])
rows = next(source.iter_batches(batch_size=8192, columns=["text"])).to_pylist()
assert len(rows) == 8192
for i in range(2):
    ids = []
    for row in rows[i::2]:
        ids.extend(tokenizer.encode(row["text"], add_special_tokens=False).ids)
        ids.append(stop)
    blocks = [ids[j:j+2048] for j in range(0, len(ids)-2047, 2048)]
    table = pa.table({"input_ids": pa.array(blocks, type=pa.list_(pa.int32()))})
    pq.write_table(table, out / f"{i}.parquet")
PY

bash "bash/pretrain/$RECIPE/pretrain.sh" \
    --run dummy --model-tag "$RECIPE" --no-compile --num-iterations 60 \
    --max-seq-len 2048 --device-batch-size 2 --total-batch-size 4096 \
    --sample-every -1 --eval-every -1 --core-metric-every -1 --warmup-steps 10 --perf

python - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["NANOLLM_CACHE_DIR"]) / "base_checkpoints" / os.environ["RECIPE"]
log = root / "perf/step-000000/rank-00000.jsonl"
records = [json.loads(line) for line in log.read_text().splitlines()]
steps = [r for r in records if r["kind"] == "step" and r["tokens"]]
assert [r["step"] for r in steps] == list(range(60))
measured = steps[10:]
seconds = sum(r["update_ms"] for r in measured) / 1000
print(f"{sum(r['tokens'] for r in measured) / seconds:,.0f} tokens/s")
PY
```
