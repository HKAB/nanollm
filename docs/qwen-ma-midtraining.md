# Qwen-Ma 2B continuation plan

## Starting point

Checked on h100 on 24 December 2026 under /mnt/data/users/truongnp5/uv_env/nanoqwen35.
The offline run wandb/offline-run-20261201_072802-4j75urh1/files/output.log
ends at step 51,838 on the Dec 3 run without a recorded cause. No active
scripts.base_train process for truongnp5 was visible on this host.
.cache/nanollm/base_checkpoints/qwen-ma-2b contains model, metadata and
eight optimizer files at 51,800. Test loading all ranks before committing GPU time.
That step represents 54.316B tokens at 1,048,576 tokens/update. The original
57,220-step target leaves 5,420 updates. Validation loss and CORE at 46k,
48k and 50k were 3.2573 / .1387, 3.2568 / .1369 and 3.2721 / .1374.
The metadata at 51,800 carries the 50k validation result. These aggregate
metrics give little evidence of recent gains and do not measure reasoning retention.

## Option B dataset prepared on 24 December 2026

Use only `/mnt/data/users/truongnp5/final_clean_data/midtrain_b/train` as the
dataset root. The parent also contains intermediate Parquet files. The manifest
records source files and counts. The current loader with seed 42 and eight ranks
reads 400 training files and 8 validation files. Each rank has 942,080,000
training tokens. A loader smoke test passed on every partition. There are
7,536,640,000 train tokens and 9,789,440 validation tokens. Validation samples
come from the previous public holdout and do not measure Vietnamese retention.

At 1,048,576 predicted tokens/update, 7,153 updates predict 7,500,464,128 tokens.
Starting at 51,800, stop mid-training at 58,953. Revise the cooldown schedule
and reset the dataset cursor before starting. The old 57,220 target is obsolete.
Training has not been launched.

The training pool is 40% Vietnamese, 60% public. Of the public component,
751,566,848 tokens are STEM vocabulary-selected English FineWeb-Edu blocks and
45,809,664 are Swallow code from the prior corpus. The remainder comes from
the earlier public sample and supplemental OpenMathReasoning, OpenCodeReasoning
and Nemotron Science. Blocks are shuffled as 8,192-token units. Documents can
cross block boundaries. Exact-text filtering of supplements and CORE filtering
do not ensure full cross-source or evaluation decontamination.

To rebuild into a fresh sibling directory with the existing training environment,
run `bash bash/pretokenize/option_b.sh /mnt/data/users/truongnp5/final_clean_data/midtrain_b_rebuild`.
The source manifest pins the revisions used for this run. A new build resolves
OpenCodeReasoning again.

## Earlier 5.683B budget proposal (superseded)

Keep the existing Gemma 4 tokenizer and Muon state. Branch into a new tag
with independent checkpoint retention. Read the source step from the old tag,
restore weights, optimizer and global step, and explicitly start a fresh
dataloader at each dataset change. Preserve the cursor on within-stage restarts.
Implement this before launch. scripts/base_train.py currently loads from the
output tag and restores the old cursor on resume. Keep the original 57,220
schedule across both stages, including the 51,498 warmdown start. Verify actual
optimizer group LRs after restore against saved settings (embedding 1e-5,
others 3e-5 before multiplier, final fraction 0.1). The shell defaults differ.
Use the saved HF snapshot paths, torch CE, gradient checkpointing interval 4
at 8K, saves every 100, and retain stage endpoints separately.

### A. Steps 51,800 to 56,800 at 8,192

5,000 updates, 5.243B tokens. Eight GPUs, microbatch 2, accumulation 8.
At the observed 215k tokens/s this takes about 6h46m plus evaluation and I/O.
Build the first 500 updates proportionally and evaluate before committing the rest.
Use full next-token loss on clean documents and complete worked examples.
Keep the chat template and assistant masking for SFT.

| Share by Gemma tokens | Target | Selection |
|---|---:|---|
| 40% | 2.097B | Existing Vietnamese only. Aim for 55% fineweb2_edu_score_5, 25% books, 15% deduplicated Vietnamese Wiki and 5% VietJack within this portion. Fill shortages with score-5 text. |
| 21% | 1.101B | [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) cot split, prefer problems with reference answers. Supplement with symbolically checked SYNTHETIC-1 math. |
| 14% | 734M | [SYNTHETIC-1](https://huggingface.co/datasets/PrimeIntellect/SYNTHETIC-1) unit-tested algorithmic coding and exact-match code output prediction. |
| 15% | 786M | [Nemotron Science](https://huggingface.co/datasets/nvidia/Nemotron-Science-v1) MCQA and RQA plus SYNTHETIC-1 open-ended STEM for breadth. The latter is judge-scored. |
| 6% | 315M | [Nemotron Agentic](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1) interactive_agent and tool_calling. Keep complete action/result sequences. Exclude oversized schemas. |
| 4% | 210M | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor train only. Include context, question, supporting sentences and answer. Keep validation unseen. |

Use published examples only. For SYNTHETIC-1 select score == 1 within the relevant task,
deduplicate by problem_id, and render prompt plus llm_response. Exclude verifier metadata,
tests and gold solutions from the training text. Check licensing per source. For 8K
worked examples enforce complete records at packing boundaries. Measure usable Gemma
tokens before allocation. Treat shares as targets and move shortages to unused math
or STEM records rather than looping small datasets. Reserve APIGen-MT-5k and
Nemotron Instruction Following Chat structured_outputs for SFT. No separate
logic or cross-lingual quota pending a suitable ready-made source.

These are targets. Remote Parquet metadata under final_clean_data/vi_en_parquet_rm_leak_gemma4_pretokenized
shows 6.83B score-5, 9.80B curated and 1.44B Vietnamese educational PDF tokens
before further filtering, including validation shards. Actual earlier exposure per
document is unknown. Use final_clean_data/final_merge for document-level selection.
Exclude original validation documents and reserve fixed evaluation sets before mixing.
Check source terms and provenance. Deduplicate normalized prompts, translations
and book editions across splits and against planned SFT and benchmarks.
Use the leakage index plus fresh checks for new tests. Reject OCR noise, boilerplate,
incomplete answers and repetitive traces. Prefer one solution per problem, allow a
second distinct method. Audit 100 examples per source. Cut volume if checks fail.
Mix within equal-sized shards and log token shares per rank. The loader shuffles
files and holds some out, so budget extra for validation and verify the actual split.

### B. Steps 56,800 to 57,220 at 32,768

420 updates, 440M tokens, 13,440 sequences. The checkpoint already declares
262,144 positions. Keep RoPE unchanged. Start with microbatch 1, accumulation 4,
checkpoint every block. Test 10 updates for memory and throughput before estimating
runtime. At 100k tokens/s this stage would take 73 minutes plus overhead.
If needed, use the first 50 updates at 16K for stability.

Use 45% Vietnamese books, clean educational PDFs and coherent legal documents,
40% English [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu)
textbooks and technical reports, 15% short replay from A. Reserve disjoint
documents for long evaluation. Build contiguous windows from raw text, retaining
chapter order. Target at least 70% of windows with a single document spanning
24K or more. Measure after packing. The loader flattens rows and slices T+1
tokens, so write aligned 32,769-token rows. Joining random 8K samples cannot
establish long dependencies. If Vietnamese supply is short, increase English
long documents and preserve Vietnamese in replay.

## Decision points

At 51,800, 52,300, 56,800, halfway through B and the end, compare identical
prompts, decoding budgets and seeds. Track held-out Vietnamese loss, VMLU,
GSM8K, MATH-500, code pass@1 on held-out tests, and STEM accuracy. Use
completion prompts appropriate for this checkpoint. Check bilingual multi-key
retrieval at 8K, 16K and 32K across early, middle and late positions plus
long-document QA with evidence far from the question. Track final-quarter loss.
Check the evaluation path supports 32K without silent truncation.

Proposed guardrails: investigate >2% relative Vietnamese loss increase or
>2 percentage point short-task drop, confirming noisy changes on larger samples.
Stop A early for persistent regressions. If A already preserves strong 32K
results, shorten B to 100 updates and re-evaluate. Keep B only if long scores
improve or remain strong and short scores hold. Use the best passing checkpoint
for bilingual SFT with some long examples. Defer preference training until
the SFT baseline is measured.
