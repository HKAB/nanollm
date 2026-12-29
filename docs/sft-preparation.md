# Preparing Qwen-Ma bilingual SFT

After persona generation has finished, run from the project on h100.

```bash
cd /mnt/data/users/truongnp5/uv_env/nanoqwen35
bash bash/sft/prepare_bilingual.sh
```

The launcher uses a CPU Slurm step, 12 workers, 64 GiB memory, four hours and the general Python environment. Set `OUTPUT` to a new directory to change the default `/mnt/data/users/truongnp5/sft_bilingual_v1`. The script refuses to overwrite any directory. Allow about 20 GiB for temporary token arrays, preferably on node-local storage. Pass `--scratch /path/to/tempdir` to override the system temporary location. If temporary storage is tmpfs it counts toward memory. An interrupted run needs a new output directory. The final metadata file indicates completion.

For a small preview use a separate destination.

```bash
OUTPUT="$PWD/.cache/sft-preview-$(date +%s)" bash bash/sft/prepare_bilingual.sh --preview --blocks 8
```

The preview samples the first 100 rows per Vietnamese file and up to the first batch per English shard. Its `examples.jsonl` contains converted candidates before budget selection. The parquet shards contain only selected conversations. Never use a preview for training.

## Sampling

- Source paths and weights live in `scripts/prepare_sft.py`. Only accepted book and persona files, the two original single-turn sources and the six top-level Vietnamese FC files are intended. SmolTalk2 uses the pinned SFT revision. Multilingual, Aya, LongAlign and SmolAgents splits are excluded. English is an estimate based on the allowlist plus common English words and an ASCII-letter threshold on prompt and final answer. Short, code-heavy and mixed-language inputs can be misclassified.
- Keep unique eligible Vietnamese rows. Select complete English conversations without replacement to target 50% Vietnamese, 34% English direct and 16% English thinking by loss-bearing tokens. All assistant turns count, including calls, reasoning, final answers and turn terminators. The thinking percentage covers entire thinking-enabled conversations. All percentages apply before the loader's train/validation split. A deviation above 0.1 percentage points stops the build.
- Source quotas redistribute unused capacity within the same category. OpenThoughts3 thinking gets a seeded sample of 10 rows per 128-row batch before filtering to bound CPU and disk cost. Only complete reasoning with a nonempty final response is eligible. Exact rendered token-and-mask duplicates are removed. Oversized conversations are dropped whole. The script checks structure, not factual correctness or benchmark overlap.
- The project template starts with `<bos>`, then `<|turn>role\ncontent<turn|>\n` with roles system, user, model and tool. The thinking switch is `<|think|>` at the start of system content. Thinking answers use `<think>...</think>` followed by the final answer. Only model content and its closing turn marker are supervised. At inference supply the same prompt format through the model header and stop at `<turn|>`. The base tokenizer wrapper alone does not apply this template.
- Tool schemas live inside `<tools>` in the system message. Each assistant call uses a JSON object inside `<tool_call>` with the original name and typed arguments. Repeated tags represent parallel calls. Tool outputs stay in their own masked turns. The converter checks names, required keys, undeclared keys and basic types. It does not execute functions or recursively validate JSON Schema.
- Shards are shuffled and packed with separate segment lengths per conversation. Book rows with the same doc_id share a shard. The training loader partitions by shard, so the exact ratio in each partition will vary. There is no semantic deduplication across languages.

## Training handoff

Inspect `mix.json` for source counts, drop reasons, token budgets, packed size, tokenizer checksum and paths. Use the generated directory with `scripts.chat_sft --pretokenized --dataset-root /mnt/data/users/truongnp5/sft_bilingual_v1 --max-seq-len 32768` and your checkpoint and training flags. Each block has 32,769 positions before shifting. For another context length, pass the same value as `--length` during preparation and `--max-seq-len` during training. This changes eligibility and budgets. Use a matching tokenizer and a training backend that honors packed attention boundaries.

## Fixed 32K training and memory checks

The packer visits a seeded random permutation within each mixed shard. It puts each intact conversation into the tightest free space and shuffles the resulting blocks. Previously generated Parquet files keep their original packing until rebuilt. The model sees 32,768 positions per GPU with independent attention, recurrent state boundaries and rotary positions for each segment.

Run on an allocated H100 node from the project root. The launcher uses the project virtual environment, the cached HKAB/nanollm-core test split, and qwen-ma-2b-long-32k-gc2 at step 59913.

```bash
# Single-GPU smoke test, optionally with the small preview
GPUS=1 bash bash/sft/qwen_ma.sh benchmark --dataset-root "$PWD/.cache/sft-preview-1228-random"

# Eight-GPU synthetic test without a dataset
bash bash/sft/qwen_ma.sh benchmark
```

The benchmark runs four direct evaluation questions per task by default. With a dataset it also checks validation loss and a real accumulated backward pass, then clears gradients. It uses a fresh optimizer and performs disposable updates on 32K blocks containing 1, 32 and 512 segments. One warm-up per shape precedes two timed updates. Metrics include maximum allocated and reserved memory across ranks and aggregate tokens/s. No checkpoint is saved. A different GPU count changes optimizer sharding and communication. Do not extrapolate single-GPU throughput linearly.

For training, use eight GPUs and set STEPS to your chosen count of optimizer updates. For example, this requests 1,000 updates.

```bash
STEPS=1000 bash bash/sft/qwen_ma.sh train
```

The training launcher uses a 524,288-token global batch, two accumulation steps at eight GPUs, Liger fused cross-entropy, one 32K block per device and activation checkpointing at every layer. The scalar LR is 3e-5 before the existing initial LR multiplier. Other LRs come from the base checkpoint. The trainer restores optimizer state by default, so match the eight-way checkpoint sharding or supply `--load-optimizer 0`. The launcher defaults to offline Hugging Face and W&B access. Set HF_HUB_OFFLINE=0 if the dataset is uncached.

Every update sums assistant-token losses, masks out targets labeled -1, and divides by the global count across all microsteps and ranks. Gradients compensate for the optimizer's AVG reduction. A single clipping coefficient based on the largest rank-local gradient norm preserves relative rank weights. Training logs include supervised tokens and supervised tokens/s.

## Direct CORE exact match

At step zero, every 100 updates and the final step, the launcher evaluates validation bits/token and all nine pretraining CORE tasks. The direct metric uses the same test data, per-task shuffle seed and up to 1,000 questions per task as pretraining. Override with `--direct-core-every N` and `--direct-core-max-per-task K`. Use -1 for the cadence to disable, or -1 for the limit to use all questions.

The prompt uses the training template without the thinking switch and ends the user turn with “Trả lời ngay bằng đúng một chữ cái in hoa (A, B, C, D). Không giải thích, không thêm dấu câu.” Choices are labeled in dataset order. Greedy decoding is unconstrained. Only a complete uppercase letter followed by end-of-turn or EOS within five generated tokens is accepted, ignoring surrounding whitespace. Invalid prefixes can stop early. Lowercase, explanations, punctuation and unfinished responses score zero.

The trainer logs per-task exact match, unweighted task mean (direct_core/macro), question-weighted accuracy (direct_core/micro) and the fraction following the required format (direct_core/valid_format). These measure answer generation and instruction following. The pretraining CORE score instead ranks continuations and centers against chance. Compare direct scores across SFT checkpoints using the same evaluation settings.

## Assistant-only Liger projection

The opt-in trainer flag `--assistant-only-lm-head` uses the loader's shifted targets. All tokens still participate in the transformer. Only positions with labels other than -1 enter the Liger output projection. This includes supervised tool calls and reasoning. Summed losses retain the distributed denominator. Validation restores one loss per original position, with zeros at masked positions. Inference and default pretraining paths are unchanged.

From an allocated four-GPU shell, run the comparison before starting training.

```bash
cd /mnt/data/users/truongnp5/uv_env/nanoqwen35
bash bash/sft/benchmark_projection.sh
```

The script runs dense and assistant-only Liger with device batches 1 and 2, at 524,288 input tokens per optimizer update and checkpointing every layer. Each case starts a separate torchrun process with fresh optimizer state, loads step 59,913, reads the same training stream, performs one warm-up update and times five updates. No checkpoint is saved. Set STEPS to change the timed count. Results include the slowest rank's elapsed time, maxima across ranks for peak allocated and reserved memory, raw and supervised throughput, and a token count consistency check. Logs live under `.cache/sft-projection/`.

The first case compares both paths on one identical packed microbatch per rank before any optimizer update. SFT_PARITY reports the global loss and worst rank-local gradient metrics before clipping for the output head and the rest of the model. It aborts if loss differs by more than 1e-3 relative plus 1e-5 absolute, relative L2 gradient error exceeds 5%, or cosine similarity falls below 0.999. BF16 chunking changes rounding, so compare these metrics rather than expecting bitwise identical updates.

Optional stress cases are isolated in fresh processes. Set TRY_B4=1 to try batch 4 with full checkpointing, or TRY_GC2=1 to try batch 1 with every second layer checkpointed. Both use assistant-only projection. Neither is enabled by default. High supervision density can eliminate most output-layer savings. Activation memory and attention cost still depend on the complete input. Check headroom over many updates before increasing the microbatch.

Example training command after the four-GPU comparison, if batch 2 is favorable:

```bash
GPUS=4 STEPS=4250 bash bash/sft/qwen_ma.sh train \
    --device-batch-size 2 --assistant-only-lm-head --load-optimizer 0 \
    --save-every 500 --max-checkpoints 3 --warmup-ratio 0.03
```
