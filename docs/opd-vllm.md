# Qwen-MA OPD with a separate Gemma 4 teacher

Run from the repository root inside the student GPU allocation. Supply a prepared prompt file. OPD generates completions online, so it needs prompts instead of packed SFT targets.

## Teacher

Set `TEACHER_TOKENIZER` to the matching Gemma snapshot. On the teacher node run

```bash
vllm serve "$TEACHER_TOKENIZER" \
  --served-model-name gemma-4-31B-it --tensor-parallel-size 4 \
  --logprobs-mode processed_logprobs --max-logprobs -1 \
  --generation-config vllm --port 8000
```

Adjust tensor parallelism for the teacher hardware. Restrict access to authorized clients. Set VLLM_API_KEY on both sides for API authentication. The client connects directly and sends prompt and completion token IDs.

## Student

```bash
export MODEL_TAG=step_04250
export TEACHER=http://teacher-host:8000
export TEACHER_TOKENIZER=/path/to/gemma
export PROMPT_FILE=data/prompts.jsonl

bash bash/opd/qwen-ma/opd.sh --max-steps 1 --max-new-tokens 32 --save-every 0
bash bash/opd/qwen-ma/opd.sh --max-steps 100 --model-step 4250
```

Use a `prompt` string per row, or set `PROMPT_COLUMN=messages` for chat histories ending in a user turn. For longer histories pass `--max-seq-len 16384 --max-new-tokens 256 --rollout-batch-size 1 --teacher-batch-size 1 --gradient-checkpointing`. Use `MODEL_SOURCE=opd` and the corresponding `MODEL_TAG` to start from a previous OPD checkpoint.

The default is four student ranks and 16 prompts per update. Override `NPROC_PER_NODE` and `--rollout-prompts` together so each rank gets an equal share. Pass `--teacher-served-model` if the remote alias differs. The default save interval is 25 steps with three checkpoints retained per tag.

For a local teacher, unset `TEACHER` and set either `TEACHER_HF_MODEL` or `TEACHER_MODEL_TAG`. Local teachers use raw text prompts by default.

## Scoring

The client checks the full local vocabulary mapping, probes the server tokenizer and tests prompt scores before rollout. The student uses its SFT chat prefix, with no forced thought opening. Gemma uses its own chat template with thinking disabled. Both score exactly the same sampled continuation IDs including a generated end-of-turn or EOS.

The duplex V6 approach uses /v1/completions with prompt_logprobs=4. The server cap of -1 permits large requests. Requesting every vocabulary entry for every prompt token would make the HTTP response prohibitively large. The extra generated teacher token is discarded. The default loss groups probability into the teacher winner, the student's sampled token if distinct, and all remaining tokens. It averages Jensen-Shannon divergence over generated positions across all ranks. This is a sparse approximation. Rollouts use temperature 0.7 and top-k 40. Pass `--objective sampled` for sampled reverse KL with untruncated temperature-1 rollouts. Full-vocabulary reverse KL remains available with the local teacher backend.
