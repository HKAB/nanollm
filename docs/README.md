# Training with nanoLLM

[Project overview](../README.md) · [All launchers](../bash/README.md) · [Speed baseline](baseline.md) · [Citations](citations.md)

Start with the offline check below. It creates its own data and runs on a CPU. For training on a GPU, use the full example or pick a [stage](#training-guides).

## Install

Use Linux x86-64, Python 3.10 or 3.11, [uv](https://docs.astral.sh/uv/), and a C++ compiler for PyTorch optimizer kernels. Run commands from the repository root.

```bash
git clone https://github.com/HKAB/nanollm.git
cd nanollm
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt pytest

# Offline CPU check with a tiny model and generated examples
python -m pytest -q tests/test_training_smoke.py
```

The check packs local data, runs one pretraining update, reloads the checkpoint and optimizer, and runs one supervised fine-tuning (SFT) update.

For GPU training, install the CUDA training and IFBench dependencies in the same environment.

```bash
uv pip install -r requirements.txt -r requirements-training.txt
```

## Train Qwen on Vietnamese data

The example uses [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), [Open Vietnamese Pretrain](https://huggingface.co/datasets/hkab/open-vietnamese-pretrain), and [Open Vietnamese SFT](https://huggingface.co/datasets/hkab/open-vietnamese-sft).

**These commands run the full schedules.** For a five-row check without downloading model weights, use the [sampling examples](../bash/pretokenize/README.md#hugging-face-datasets).

```bash
export QWEN_MODEL_PATH="$PWD/.cache/qwen-base"
export NANOLLM_CACHE_DIR="$PWD/.cache/nanollm/qwen-vi"
export NPROC_PER_NODE=1  # GPUs per node
export MODEL_TAG=qwen-base-vi
hf download Qwen/Qwen3.5-0.8B-Base --local-dir "$QWEN_MODEL_PATH"

# Pack documents and continue pretraining
bash bash/pretokenize/pretokenize.sh \
    --hf-dataset hkab/open-vietnamese-pretrain \
    --tokenizer "$QWEN_MODEL_PATH" --output-dir .cache/packed/base
DATASET_ROOT=.cache/packed/base bash bash/pretrain/qwen/pretrain.sh \
    --model-tag "$MODEL_TAG"

# Pack conversations and fine-tune the latest base checkpoint
bash bash/pretokenize/pretokenize_sft.sh \
    --hf-dataset hkab/open-vietnamese-sft \
    --tokenizer "$QWEN_MODEL_PATH" --output-dir .cache/packed/sft
DATASET_ROOT=.cache/packed/sft bash bash/sft/qwen/sft.sh
```

### Data formats, sampling, storage, and checkpoints

- **Inputs.** Both packers accept a Hub ID or dataset URL with `--hf-dataset`, or local JSONL with `--input-dir`. Pretraining reads `text`. SFT accepts `messages` or ShareGPT `conversations` and supervises assistant turns.
- **Sampling.** The default reads the `train` split of every configuration. Use `--hf-config vi_wiki` for one pretraining source, `--hf-limit` for a row limit per configuration, or `--hf-split` and `--hf-revision` to select a split and revision.
- **Storage and resume.** Allow space for staged JSONL in `<output>/.hub/` and packed Parquet. Rerun the same command to resume. Use a fresh output directory for a different input, tokenizer, or sequence length. See [packing and leakage filtering](../bash/pretokenize/README.md).
- **Training.** Supply at least two nonempty shards per GPU rank for training and validation. SFT stores one extra token per block. Keep the rank count fixed when restoring optimizer shards.
- **Checkpoints.** Under `NANOLLM_CACHE_DIR`, pretraining writes to `base_checkpoints/$MODEL_TAG` and SFT writes to `chatsft_checkpoints/step_XXXXX`. Use a separate cache directory per experiment. Launchers default to offline W&B logging.

## Training guides

| Stage | What you need |
| --- | --- |
| [Qwen, Ling, and MA launchers](../bash/README.md) | Model snapshots and packed data. MA variants use the Gemma tokenizer. |
| [Inkling pretraining](inkling-pretrain.md) | A matching tokenizer and dataset. The grouped GEMM recipe requires Hopper or newer hardware. |
| [Qwen-MA midtraining](qwen-ma-midtraining.md) | A complete base checkpoint and separately packed 8K and 32K datasets. The default handoff is step 57,220. |
| [On-policy distillation](opd-vllm.md) | A student checkpoint, prompts, and a local or served teacher. |
| [GRPO](../bash/README.md#qwen-ma-grpo) | GSM8K for Qwen, or a Vietnamese IFBench checkout with train and validation splits for Qwen-MA. |

## Attention backends

The startup log reports full attention, linear attention, and loss separately.

| Component | Selection |
| --- | --- |
| Qwen and Ling full attention | FlashAttention 3 (FA3) on SM90 with BF16 when the kernel loads. Otherwise PyTorch SDPA, with the fallback reason logged. |
| Packed Qwen SFT | Requires CUDA and Flash Linear Attention (FLA) with gated delta rule and causal convolution. |
| Inkling | Tiled PyTorch attention or SDPA with `--inkling-sdpa`. |
| Cross-entropy loss | PyTorch or Liger. The Qwen-MA long-context and SFT launchers request Liger. |

Packed SDPA builds a mask whose memory grows quadratically with the number of tokens in a microbatch. Reduce the microbatch size or sequence length if memory is tight.
