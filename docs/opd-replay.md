# Mixed OPD and replay

The H100 pool lives at `/mnt/data/users/truongnp5/opd_prompts_v3`. Every row has messages, language and domain. The last message is the user request. Prior assistant turns serve as context. Only new student completions contribute loss. No function-calling sources are included.

| Mode | Rows | Prompt plus generation limit | Generation cap | Steps per pass at 16 prompts |
| --- | ---: | ---: | ---: | ---: |
| mixed | 28,640 | 6,144 | 256 | 1,790 |
| long | 400 | 16,384 | 256 | 25 |

The mixed set includes 14,320 prompts per language, with [Vietnamese safety prompts](opd-safety.md). Gemma scores direct answers only. The archived thinking pool is excluded.

The sampler uses accepted books and personas. It checks every user turn against the packed SFT index and excludes matches in the four-rank seed-42 validation partition. It also checks CORE and Vi-IFEval query overlap. These are text and token checks. They cannot guarantee semantic separation. A cap of six examples per book per retrieval mode helps distribute sources. The five persona formats have equal quotas. Replay cannot guarantee retention of FC or factual correctness.

## Run

Use an allocated student node and a separate teacher as described in [the vLLM runbook](opd-vllm.md). Make sure the teacher supports the full context length for each stage. Use a new save tag each run.

```bash
export TEACHER=http://teacher-host:8000/v1 SFT_STEP=4250
STEPS=1 SAVE_EVERY=0 bash bash/opd/qwen-ma/replay.sh mixed
SAVE_TAG=mixed-pilot STEPS=100 bash bash/opd/qwen-ma/replay.sh mixed
```

Review direct evaluation, RAG abstention and persona responses before adding stages. For example, to continue from the pilot weights for long RAG, run

```bash
OPD_TAG=mixed-pilot OPD_STEP=100 SAVE_TAG=long-pilot STEPS=25 bash bash/opd/qwen-ma/replay.sh long
```

Each stage starts a fresh optimizer. Without OPD_TAG the launcher starts from SFT. Long mode uses activation checkpointing and concurrency one per rank. Test one step before a full run.

## Rebuild

To rebuild the v2 inputs for the [v3 safety sampler](opd-safety.md), start with the v1 direct pool and SFT user index in place. Use a CPU allocation and a fresh output path. Pass a tokenizer from the same SFT run.

```bash
.venv/bin/python -m scripts.prepare_opd_replay \
  --tokenizer .cache/nanollm/chatsft_checkpoints/step_04250/tokenizer/tokenizer.json \
  --output /mnt/data/users/truongnp5/opd_prompts_v2_new
```
