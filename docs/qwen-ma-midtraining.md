# Qwen-MA midtraining

Run from the repository root. Use the same model and tokenizer snapshots as pretraining. Supply [pretokenized data](../bash/pretokenize/README.md) for each stage. No corpus-specific manifest is required.

```bash
export QWEN_MODEL_PATH=/path/to/qwen
export GEMMA_TOKENIZER_PATH=/path/to/gemma
export NANOLLM_CACHE_DIR="$PWD/.cache/nanollm"

DATASET_ROOT=data/packed/midtrain bash bash/midtrain/qwen-ma/midtrain.sh
DATASET_ROOT=data/packed/long bash bash/midtrain/qwen-ma/midtrain_long_ctx.sh
```

The 8K stage starts from `qwen-ma-2b` at the default final pretraining step 57220 and writes to `qwen-ma-2b-midtrain-b` through step 58953. Rerun to resume from the last complete checkpoint for the same dataset. For the earlier recipe, set `START_STEP=51800` if you have that checkpoint. Override `SOURCE_TAG`, `MODEL_TAG`, `START_STEP` and `END_STEP` when using another schedule.

The 32K stage starts at 58953 and runs 960 updates by default. Set `STEPS` for another budget. It requires a fresh output tag and defaults to `qwen-ma-2b-long-32k-gc2`. Use `PROBE=1` for four updates under a separate tag or `OFFLOAD=1` to offload optimizer state. Use `DRY_RUN=1` on either launcher to check checkpoints and print the command.
