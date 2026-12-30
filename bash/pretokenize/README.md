# Pretokenization

Run from the repository root with your Python environment active. Prepare, filter and mix the data externally. Use a fresh output directory for each tokenizer, input mix, or sequence length. Rerun the same command to resume interrupted work. Quote globs so Python can expand them recursively.

## Hugging Face datasets

Both wrappers accept `--hf-dataset owner/name` or a full dataset URL. A dataset URL also works with `--input-dir`. These small checks use the Qwen tokenizer without downloading the model weights.

```bash
bash bash/pretokenize/pretokenize.sh \
    --hf-dataset https://huggingface.co/datasets/hkab/open-vietnamese-pretrain \
    --hf-config vi_wiki --hf-limit 5 --cpu-count 1 --chunk-size 64 \
    --tokenizer Qwen/Qwen3.5-0.8B-Base --output-dir .cache/check-base

bash bash/pretokenize/pretokenize_sft.sh \
    --hf-dataset hkab/open-vietnamese-sft --hf-limit 5 --cpu-count 1 \
    --tokenizer Qwen/Qwen3.5-0.8B-Base --output-dir .cache/check-sft
```

The default reads the `train` split of **every configuration**. This includes all six sources in the [pretraining corpus](https://huggingface.co/datasets/hkab/open-vietnamese-pretrain). Select one with `--hf-config`, change split with `--hf-split`, or pin a tag or commit with `--hf-revision`. The limit applies per configuration. The [SFT corpus](https://huggingface.co/datasets/hkab/open-vietnamese-sft) uses `messages` with `role` and `content`. Both local and Hub inputs also support ShareGPT.

Allow space for uncompressed JSONL **in addition** to packed shards. The packer streams rows into `<output>/.hub/` before packing so byte offsets work for resume and `--leakage-index`. It records the resolved commit and reuses completed configurations. Interrupted staging restarts the incomplete configuration. Keep this directory for resume. Use a new output directory when switching from samples to full data. A small sample may produce too few shards to train.

## Pretraining

Each JSONL record needs a text field, for example `{"text":"A short document."}`. Set `TOKENIZER` to the tokenizer directory or Hugging Face ID that matches the model. For Qwen-MA and Ling-MA use the Gemma tokenizer.

```bash
export TOKENIZER=/path/to/tokenizer
bash bash/pretokenize/check_test_leakage.sh pretrain 'data/base/**/*.jsonl' .cache/base.json
bash bash/pretokenize/pretokenize.sh \
    --input-dir 'data/base/**/*.jsonl' --output-dir data/packed/base \
    --tokenizer "$TOKENIZER" --leakage-index .cache/base.json
```

The scanner compares against CORE test questions. Set `NANOLLM_CORE_DATASET` and `NANOLLM_CORE_DATASET_REVISION` to select a benchmark and revision. Passing `--leakage-index` creates or refreshes the index and skips flagged rows. The separate scan is optional. Omitting the flag disables filtering.

## Midtraining and long context

The old Option B recipe mixed reading, multiple choice, math and code. Supply the finished mix as JSONL. Prepare long documents separately if their boundaries matter. The general packer appends EOS and packs a continuous token stream, so a block can span documents.

```bash
bash bash/pretokenize/pretokenize.sh \
    --input-dir 'data/midtrain/**/*.jsonl' --output-dir data/packed/midtrain \
    --tokenizer "$TOKENIZER" --chunk-size 8192 --leakage-index .cache/midtrain.json

bash bash/pretokenize/pretokenize.sh \
    --input-dir 'data/long/**/*.jsonl' --output-dir data/packed/long \
    --tokenizer "$TOKENIZER" --chunk-size 32769 --write-threshold 1000 \
    --leakage-index .cache/long.json
```

The base loader reblocks the stream into training length plus one token. Use at least two Parquet files per rank so the loader can partition training and validation. Adjust `--write-threshold` and `--cpu-count` for shard size and memory.

## Supervised fine-tuning

Use messages or ShareGPT JSONL with one conversation per line.

```json
{"conversations":[{"from":"human","value":"Hello"},{"from":"gpt","value":"Hi!"}]}
```

Set `QWEN_MODEL_PATH` and `GEMMA_TOKENIZER_PATH` to the corresponding local snapshots. Choose the command matching your model. SFT stores exactly one extra token per block for next-token targets.

```bash
# Qwen, 8192 training tokens
bash bash/pretokenize/pretokenize_sft.sh \
    --input-dir 'data/sft/**/*.jsonl' --output-dir data/packed/sft-qwen \
    --tokenizer "$QWEN_MODEL_PATH" --leakage-index .cache/sft.json

# Qwen-MA, 32768 training tokens
bash bash/pretokenize/pretokenize_sft.sh \
    --input-dir 'data/sft/**/*.jsonl' --output-dir data/packed/sft-ma \
    --tokenizer "$GEMMA_TOKENIZER_PATH" --architectures QwenMaForCausalLM \
    --seq-len 32769 --write-threshold 1000 --leakage-index .cache/sft.json
```

Use `sft` as the first scanner argument for a separate SFT scan. Point `DATASET_ROOT` at the resulting directory containing Parquet shards and `pretokenize_metadata.json`.
