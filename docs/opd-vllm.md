# Qwen-MA OPD with a separate Gemma 4 teacher

Run these commands later, after SFT releases the four student GPUs. The student launcher runs directly inside a single GPU allocation. It does not submit a Slurm job.

## Teacher

On a separate, trusted node with its own GPUs and a Gemma 4 compatible vLLM installation, run

```bash
vllm serve /mnt/data/huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --served-model-name gemma-4-31B-it --tensor-parallel-size 4 \
  --logprobs-mode processed_logprobs --max-logprobs -1 \
  --generation-config vllm --port 8000
```

Adjust tensor parallelism for the teacher hardware. Restrict access to authorized clients. Set VLLM_API_KEY on both sides for API authentication. The client connects directly and sends prompt and completion token IDs.

## Student

In the project root, set the actual teacher hostname and the saved SFT step. The launcher defaults to step 4250 and four student GPUs.

```bash
export TEACHER=http://teacher-host:8000/v1 SFT_STEP=4250
bash bash/opd/qwen-ma/vllm.sh smoke
```

Smoke runs one real optimizer update in memory on four bilingual prompts, with at most 32 generated tokens per prompt. It exits without saving. Check for a finite gradient norm, sparse JSD between 0 and ln(2), teacher agreement, tokens/s and teacher time. A new process reloads the original SFT checkpoint.

For an initial Vietnamese experiment, the WildChat query column is available. To train bilingually, supply a shuffled bilingual prompt file with one plain user string per row, for example `{"prompt":"Explain why ice floats."}`. Only the chosen column is used. This trainer does not rebalance languages or include prior turns. Choose training prompts separately from evaluation data.

```bash
PROMPT_FILE=/mnt/data/users/truongnp5/final_sft/wildchat_sft.jsonl \
PROMPT_COLUMN=query STEPS=100 bash bash/opd/qwen-ma/vllm.sh train
```

The default global batch is 16 prompts, one sample each, four concurrent rollouts per rank and one sequence per backward pass. The trainer skips prompts that could exceed 2048 tokens including the 128 token completion and one extra teacher token. Each rank shuffles identically, takes a distinct slice and requests teacher scores directly. Training stops at the earlier of STEPS or one pass over full batches. Pass additional trainer options after train, e.g. `--num-epochs 2 --teacher-batch-size 2`. Set PROMPTS to a multiple of GPUS.

AdamW starts fresh at LR=1e-6. Model weights, tokenizer and metadata are saved every 25 steps and at the end under `.cache/nanollm/chatopd_checkpoints/` with a timestamped tag. The last three checkpoints are retained within the tag. Optimizer state is not saved. Set SAVE_EVERY=0 to disable saves.

## Scoring

The client checks the full local vocabulary mapping, probes the server tokenizer and tests prompt scores before rollout. Set TEACHER_MODEL to match the service alias and TEACHER_TOKENIZER to the corresponding local tokenizer directory if needed. The student uses its SFT chat prefix, with no forced thought opening. Gemma uses its own chat template with thinking disabled. Both score exactly the same sampled continuation IDs including a generated end-of-turn or EOS.

The duplex V6 approach uses /v1/completions with prompt_logprobs=4. The server cap of -1 permits large requests. Requesting every vocabulary entry for every prompt token would make the HTTP response prohibitively large. The extra generated teacher token is discarded. The default loss groups probability into the teacher winner, the student's sampled token if distinct, and all remaining tokens. It averages Jensen-Shannon divergence over generated positions across all ranks. This is a sparse approximation. Rollouts use temperature 0.7 and top-k 40. Pass `--objective sampled` for sampled reverse KL with untruncated temperature-1 rollouts. Full-vocabulary reverse KL remains available with the local teacher backend.
