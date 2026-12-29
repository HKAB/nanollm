# Prompt-only bilingual OPD pilot

Run inside a CPU allocation from the project root on H100. Use a tokenizer from the same Qwen-MA SFT build. For a fresh build, choose an unused directory.

```bash
root=/mnt/data/users/truongnp5
out=$root/opd_prompts_v1
tok=.cache/nanollm/chatsft_checkpoints/step_00500/tokenizer/tokenizer.json
mkdir "$out"
.venv/bin/python -m scripts.index_opd_sft "$root/sft_bilingual_v1" "$tok" "$out/sft.bin"
.venv/bin/python -m scripts.prepare_opd_prompts --index "$out/sft.bin" --tokenizer "$tok" --output "$out/direct"
```

The binary index contains fingerprints of user content token IDs, excluding chat markers. It covers all packed SFT shards, including validation. Rebuild the index when the tokenizer or packed SFT changes. Select an existing SFT tokenizer directory if the step 500 checkpoint has been pruned.

The direct pool excludes explicit `/think` and `/no_think` switches. The default 32,000 prompts split evenly by language. Each language has 30% WildChat, 25% instruction following, 20% knowledge, 15% code and 10% math. These are source categories. WildChat itself can contain any of these tasks. WildChat uses original language files. UltraData uses the original English field and the Vietnamese translation field. The sampler needs no answer, judge or reward labels. It takes random file windows until candidate quotas are met or the source is exhausted. It targets 35/45/20 percent short/medium/long prompts within each category, reallocating shortages. It samples without replacement with seed 42. Supply --size in multiples of 40.

The sampler checks normalized prompt duplicates, repeated openings, paired UltraData originals, packed SFT token matches and normalized CORE and Vi-IFEval queries. These heuristics can miss paraphrases, translated equivalents, personal details, foreign language or incomplete tasks. Review samples before scaling. No semantic quality judge is used. The single-user trainer cannot represent tool schemas, earlier turns or missing context.

After the teacher smoke test, run on the four student GPUs.

```bash
export TEACHER=http://teacher-host:8000/v1 SFT_STEP=4250
PROMPT_FILE=/mnt/data/users/truongnp5/opd_prompts_v1/direct/train.jsonl STEPS=100 bash bash/opd/qwen-ma/vllm.sh train
```

At 16 prompts per global step, 2,000 steps cover the pool once. A shorter run uses a shuffled subset. The balance applies to full-pool prompt counts. Generated tokens per language depend on student behavior.
