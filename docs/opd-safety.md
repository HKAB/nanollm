# Bilingual OPD with safety prompts

The default replay launcher uses `/mnt/data/users/truongnp5/opd_prompts_v3`. Set POOL to the old v2 path to reproduce the [original replay pilot](opd-replay.md). The v3 mixed pool preserves all v2 examples. Long RAG remains available. The English thinking file is archived and excluded from Gemma OPD.

The added Vietnamese safety prompts come from vietnamese_safety_general_QA.jsonl and sft_safety_180k_filtered.jsonl, 800 each. Only one user turn is kept. Rows with system instructions or tool calls are excluded. The original answers are discarded. Distillation depends on the served teacher's behavior and does not enforce a particular safety policy. Compare unsafe compliance and inappropriate refusals on a separate held-out set before scaling. Also check that helpful answers to benign questions remain useful.

The English balancing sample adds 400 prompts each for instruction following, knowledge, math and coding. The mixed file has 14,320 prompts per language, 28,640 total. At 16 prompts per update a pass takes 1,790 steps. Safety accounts for 5.59% by prompt count. The trainer weights completion tokens, so the share of loss can differ.

Run inside the student GPU allocation after setting TEACHER to the serving endpoint.

```bash
SFT_STEP=4250 STEPS=100 SAVE_TAG=safety-pilot bash bash/opd/qwen-ma/replay.sh mixed
```

Rebuild on CPU with v1 and v2 present and an unused destination.

```bash
.venv/bin/python -m scripts.prepare_opd_safety \
  --tokenizer .cache/nanollm/chatsft_checkpoints/step_04250/tokenizer/tokenizer.json \
  --output /mnt/data/users/truongnp5/opd_prompts_v3_new
```
