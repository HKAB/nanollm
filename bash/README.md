# Running the launchers

Run commands from the repository root with the Python environment active. Set paths in your shell. Training defaults to `$PWD/.cache/nanollm` and offline W&B logging. Override `NANOLLM_CACHE_DIR`, `WANDB_MODE` and `NPROC_PER_NODE` as needed. Extra arguments go to the Python trainer.

Start with [pretokenization](pretokenize/README.md). Pretraining, midtraining and SFT consume packed Parquet. OPD needs prompt text or chat histories for online generation. GRPO uses GSM8K for Qwen and Vietnamese IFBench for Qwen-MA.

| Launcher under bash/ | Required inputs |
| --- | --- |
| `pretrain/qwen/pretrain.sh` | `QWEN_MODEL_PATH`, `DATASET_ROOT` |
| `pretrain/ling/pretrain.sh` | `LING_MODEL_PATH`, `DATASET_ROOT` |
| `pretrain/qwen-ma/pretrain.sh`, `pretrain/ling-ma/pretrain.sh` | Same as the corresponding base model, plus `GEMMA_TOKENIZER_PATH` |
| `pretrain/inkling2/pretrain.sh` | `DATASET_ROOT` and either `INKLING_TOKENIZER` or `RESUME_FROM_STEP` |
| [Qwen-MA midtraining](../docs/qwen-ma-midtraining.md) | `QWEN_MODEL_PATH`, `GEMMA_TOKENIZER_PATH`, `DATASET_ROOT` and a complete checkpoint |
| `sft/qwen/sft.sh` | `MODEL_TAG`, `DATASET_ROOT` |
| `sft/qwen-ma/sft.sh` | `MODEL_TAG`, `DATASET_ROOT`, `STEPS` |
| [Qwen-MA OPD](../docs/opd-vllm.md) | `MODEL_TAG`, `PROMPT_FILE` and a teacher |
| [Qwen-MA GRPO](#qwen-ma-grpo) | `MODEL_TAG` and `IFBENCH_ROOT` |
| `rl/qwen/rl.sh` | `HF_MODEL` or `MODEL_TAG` |
| `serve/vllm_serve_qwen_ma.sh` | `MODEL_PATH` to an exported model and vLLM installed in the current allocation |

For SFT, set `MODEL_TAG` to the base checkpoint directory name. The latest step loads by default. Pin a specific step when needed.

```bash
MODEL_TAG=qwen-ma-2b-long-32k-gc2 DATASET_ROOT=data/packed/sft-ma STEPS=4250 \
    bash bash/sft/qwen-ma/sft.sh --model-step 59913
```

Run optional utilities with `python -m tools.count_tokens`, `python -m tools.analyze_training_perf` or `python -m tools.export_qwen_ma_vllm`. Pass `--help` for arguments. Use `bash bash/setup_v_ifeval.sh` only for V-IFEval evaluation.

## Qwen-MA GRPO

Use the Vietnamese IFBench checkout containing both `ifbench/instructions_registry.py` and `data/vi_rl_core_improved/{train,val}.jsonl`. The launcher imports those checkers directly. The checker dependencies are `absl-py`, `emoji`, `immutabledict` and `langdetect`. With IFBench already installed, you can set `DATASET_ROOT` to the split directory instead of setting `IFBENCH_ROOT`.

```bash
export IFBENCH_ROOT=/path/to/IFBench
export MODEL_TAG=your-opd-checkpoint-tag

# Quick check with one GPU and no checkpoint writes
NPROC_PER_NODE=1 RUN_NAME=dummy bash bash/rl/qwen-ma/rl.sh \
    --rollout-prompts 2 --num-samples 4 --max-steps 1 \
    --max-new-tokens 64 --eval-examples 2 --save-every 0

# One epoch on eight GPUs
bash bash/rl/qwen-ma/rl.sh
```

The launcher loads the latest OPD step. Pass `--model-step N` to select one, or set `MODEL_SOURCE=sft` and the corresponding SFT tag. Each round samples eight answers per prompt for 16 prompts across all ranks using nanoVLLM. The prompt count must divide evenly across ranks. GRPO uses the recorded token log probabilities, per-prompt normalized advantages, token-level clipping and AdamW at an initial learning rate of 1e-6.

The strict reward is the fraction of instructions satisfied. Use `--ifbench-reward shaped` for 0.15 credit per loose-only match. Within positive ties, the reference spoken-style penalty favors answers without a leading “Dạ”, then fewer bullets and line breaks. Set `--style-weight 0` to disable the default 0.0001 penalty. Validation always requires every instruction to pass strictly.

Checkpoints go to `$NANOLLM_CACHE_DIR/chatrl_checkpoints/$SAVE_TAG`. The default tag includes a timestamp. The launcher retains three checkpoints and saves weights, tokenizer and metadata. Loading with `MODEL_SOURCE=rl` starts a new optimizer.
