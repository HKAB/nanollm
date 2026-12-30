# nanoLLM

Train Qwen, Ling and Inkling models from the repository root. The [launcher guide](bash/README.md) lists the inputs for each stage, including midtraining, OPD and GRPO.

## Install

Use Linux x86-64, Python 3.10 or 3.11, a C++ compiler for PyTorch optimizer kernels and a CUDA-capable system for the training recipes. The pinned stack uses PyTorch 2.9.1. Start in the cloned directory with [uv](https://docs.astral.sh/uv/) installed.

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt pytest
python -m pytest -q
```

For training, install the CUDA and IFBench dependencies into the same environment.

```bash
uv pip install -r requirements.txt -r requirements-training.txt
```

Packed Qwen SFT requires CUDA and Flash Linear Attention (FLA), including its causal convolution. The Qwen-MA long-context and SFT launchers also request Liger. FlashAttention 3 is separate. The native full-attention path selects it on SM90 with BF16 when the Hub kernel loads. Otherwise it uses PyTorch SDPA. Packed SDPA builds a quadratic mask, so long contexts can exhaust memory. Inkling uses its own attention implementation or SDPA.

For a single offline CPU check, run `python -m pytest -q tests/test_training_smoke.py`. It builds a tiny full-attention model, packs local examples, trains for one update, and reloads the checkpoint for one SFT update.

Tests generate their local fixtures. Some tests skip without GPUs, optional dependencies or model snapshots. Set `HF_HUB_OFFLINE=1` for offline tests. Distributed tests need local sockets.

## Qwen training from a fresh clone

Download the base model once. Training expects a local directory with the config, tokenizer and safetensors. Hub access is also needed for uncached datasets and benchmarks.

```bash
export QWEN_MODEL_PATH="$PWD/.cache/qwen-base"
hf download Qwen/Qwen3.5-0.8B-Base --local-dir "$QWEN_MODEL_PATH"
export NPROC_PER_NODE=1  # set to the number of GPUs on this node
export MODEL_TAG=qwen-base-vi

bash bash/pretokenize/pretokenize.sh \
    --hf-dataset hkab/open-vietnamese-pretrain \
    --tokenizer "$QWEN_MODEL_PATH" --output-dir .cache/packed/base
DATASET_ROOT=.cache/packed/base bash bash/pretrain/qwen/pretrain.sh --model-tag "$MODEL_TAG"

bash bash/pretokenize/pretokenize_sft.sh \
    --hf-dataset hkab/open-vietnamese-sft \
    --tokenizer "$QWEN_MODEL_PATH" --output-dir .cache/packed/sft
DATASET_ROOT=.cache/packed/sft bash bash/sft/qwen/sft.sh
```

These commands run full schedules. For a small input check, see [Hub sampling and storage](bash/pretokenize/README.md#hugging-face-datasets). Adjust batch sizes and training duration for your hardware and token budget. Each dataset needs at least two nonempty Parquet shards per rank for train and validation. Keep the rank count fixed when reusing optimizer shards.

Launchers default to offline W&B and `$PWD/.cache/nanollm`. Set `NANOLLM_CACHE_DIR` consistently across stages. Use a unique model tag per run. Standalone Python commands default to `~/.cache/nanollm` unless you set the same variable.

## Other stages

- [Qwen-MA midtraining](docs/qwen-ma-midtraining.md) needs the base checkpoint, its optimizer shards, the original model and Gemma tokenizer snapshots, and separately packed data for each stage.
- [Inkling](docs/inkling-pretrain.md) starts from a tokenizer and matching data. The stock grouped GEMM recipe needs Hopper or newer hardware.
- [OPD](docs/opd-vllm.md) requires prompts and a teacher. Install vLLM separately if serving a teacher.
- [Qwen-MA GRPO](bash/README.md#qwen-ma-grpo) needs a Vietnamese IFBench checkout and its train and validation files. The optional V-IFEval evaluation has a [setup script](bash/setup_v_ifeval.sh).
