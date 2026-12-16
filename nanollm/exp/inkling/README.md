# Inkling Base initialization sweep

From the repo root, activate the training environment and set `DATASET_ROOT` to the usual Inkling pretokenized parquet root. Set `INKLING_TEACHER_PATH` to the local **Inkling-2-Mini-Base** snapshot, including its tokenizer. The loader uses the native text decoder and expects the Mini `text_config` and `model.llm.*` weight layout. Verify that the tokenizer IDs match the dataset. The checkpoint name alone cannot identify Base in a renamed directory.

```bash
export NPROC_PER_NODE=8
python -m nanollm.exp.inkling.run --output .cache/inkling-base-100m
```

For a shorter six-way screen on eight H100s, run this in a separate output directory.

```bash
python -m nanollm.exp.inkling.run --quick --output .cache/inkling-base-quick
```

Quick mode keeps 8K context, uses one accumulation pass on eight GPUs and trains 200 updates of 65,536 tokens per method (13,107,200 tokens). It evaluates 262,144 fixed held-out tokens before training and every 25 steps through step 200. The ranking shows starting and ending perplexity, and the SVG uses a logarithmic perplexity axis. The smaller global batch changes optimizer dynamics. Compare methods within the same preset. The 1–2 hour target is an estimate, with no forced cutoff.

Use a unique output basename because it also determines the training checkpoint tags. The runner uses the existing Inkling launcher, including W&B offline by default, full checkpointing, grouped BF16 MoE, SDPA and Muon. It launches calibration once and then six separate torchrun jobs. Allow about 47 GB for four FP32 initializations plus room for six final training checkpoints including optimizer shards under the usual nanollm cache. The teacher is resident on each GPU only during calibration. Calibration peak memory depends on the snapshot. Reduce `--calibration-length` to 64 and double `--calibration-steps` if needed, using a fresh output directory.

- `--dry-run` prints the commands. `--methods E0 E5` runs only the controls and skips calibration.
- A small server check can use `--steps 2 --calibration-steps 2 --methods E4 --output .cache/inkling-smoke`. Use a separate directory for the real sweep.
- Rerun the same command after interruption. Completed methods are skipped. A partially trained method restarts from step zero so the deterministic data prefix is preserved. Use a new directory after changing data, weights, code or settings.
- Rebuild a plot with `python -m nanollm.exp.inkling.plot .cache/inkling-base-100m`.

## Round 1 protocol

All students have 24 physical layers, three core passes, 1,024 residual channels and 9 query / 3 KV heads. E0–E3 route 8 of 128 experts with intermediate width 256. E4–E5 route 4 of 64 with width 512. E0 uses the existing prefix loader. E5 uses the model's seeded random initialization. E1–E4 inherit dequantized BF16 expert weights promoted to FP32 for training. The direct E0 loader retains FP32 dequantization precision.

Calibration samples 64 deterministic 128-token spans per rank from separate 8K train sequences (65,536 tokens on eight GPUs). The short spans limit memory and may miss long-range specializations. E1 uses L2 magnitude of the down and attention output projections. E2 uses the L2 norm of weight times gradient after summing shared-pass gradients per sample, then sums scores across samples. The objective is cross-entropy from detached, renormalized top-8 vocabulary predictions of the full native Base decoder to its full softmax. Both sides share one forward. This is a one-stage adaptation of [SlimMoE](https://arxiv.org/abs/2506.18349) without an auxiliary balancing loss or staged distillation.

E3 and E4 instead normalize each visit's accumulated scores by its layer mean and take the maximum across visits. E4 keeps the 64 experts with highest summed neuron scores per layer and their corresponding router rows and biases. E1–E4 rank complete GQA groups, paired gate/up neurons and matching down columns. Residual channels use one shared ranking across layers from normalized output-row scores of both projections. The chosen indices are stored in each `.indices.pt`.

Every run uses plain next-token cross-entropy, the same seed, identical training order and a global batch of 524,288 tokens. Default recovery is 191 updates (100,139,008 predicted tokens). Validation uses the same held-out 1,048,576 tokens at step zero, every 19 updates and at completion. The runner checks a fingerprint of all validation inputs and labels. The CSV files give FP32 cross-entropy in nats, bits/token, perplexity, cumulative training throughput excluding updates 0–10, and peak allocated GiB. The validation plot and ranking refresh after each completed method.

Use E2 vs E3 for the effect of scoring shared passes separately and E4 vs E5 for the value of transfer on the hybrid. E3 vs E4 changes expert layout and pruning together. For the 60B decision, compare final bits/token, curve stability and projected training time (60 billion divided by measured tokens/s). Close or crossing curves warrant a longer matched run. A short low-LR recovery study can favor warm starts over a random model.


## Round 2 — architecture and Base reference

Use the same environment variables as round 1. To check the original checkpoint before spending time on recovery, run the first command alone. The second command reuses that evaluation. Running only the second command evaluates Base and calibrates in one teacher load.

```bash
export NPROC_PER_NODE=8
out=.cache/inkling-round2
python -m nanollm.exp.inkling.run --round 2 --quick --output "$out" --teacher-only
python -m nanollm.exp.inkling.run --round 2 --quick --output "$out"
```

The frozen, full-width native text decoder loads the original Base weights with dequantized BF16 experts. It scores the same 262,144 validation tokens as each quick student, with identical input and label hashes. Inspect `Base.csv` for the unpruned PPL. The runner checks next-token alignment on the first 128 positions and stores this validation prefix, labels and native logits in `probe.safetensors`. Keep this file local to the dataset environment.

For an independent check, run the following **between** the two commands in a separate environment with PyTorch, safetensors, Accelerate and a Transformers build supporting the [Base release](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base), its quantization format and `AutoModelForMultimodalLM`. The comparison uses the local snapshot recorded in settings.json. Launch it once outside torchrun.

```bash
python nanollm/exp/inkling/reference.py .cache/inkling-round2
```

`reference.json` compares both implementations on the same 128 positions. Look for similar PPL, high top-1 agreement and low KL divergence. Precision and expert kernels can introduce differences. Large discrepancies warrant checking the native loader and decoder before pruning. Agreement on a short prefix cannot verify long-context behavior or that the dataset used the correct tokenizer. If both models score poorly, decode a few sequences with the Base tokenizer and verify dataset provenance, special tokens and domain.

All students use one shared E2 calibration. Each quick run trains 13,107,200 tokens at 8K context. Counts below are billions of parameters from the native model, rounded to three decimals.

| Method | Hidden | Q/KV | Experts/top-k | Expert width | Total | Active | Loop-adjusted active |
|---|---:|---:|---:|---:|---:|---:|---:|
| E2 | 1024 | 9/3 | 128/8 | 256 | 2.950 | 0.685 | 0.960 |
| E6 | 1280 | 9/3 | 128/8 | 192 | 2.932 | 0.809 | 1.106 |
| E7 | 1536 | 12/4 | 128/8 | 160 | 3.120 | 0.996 | 1.378 |
| E8 | 1536 | 12/4 | 64/4 | 320 | 3.117 | 0.994 | 1.373 |
| E9 | 1280 | 9/3 | 64/4 | 384 | 2.930 | 0.807 | 1.102 |
| E10 | 1024 | 9/3 | 64/4 | 512 | 2.948 | 0.683 | 0.957 |
| E11 | 1024 | 9/3 | 128/4 | 256 | 2.950 | 0.609 | 0.809 |

Compare E2/E10, E6/E9 and E7/E8 for expert layout at matched hidden size. E11 loads E2's exact weights and changes top-k to four, including the native routing scale that follows top-k. Allow about 72 GB for six FP32 initializations plus space for final training checkpoints. Even a subset via `--methods` prepares the full round for reuse.

The dashed line in `validation.svg` is the fixed Base score. `ranking.csv` ranks students only. A final gap of +1 bit/token means twice the Base perplexity. Use the step-zero gap to measure immediate pruning damage and the final gap to measure remaining damage after recovery. A short run does not establish the final ranking at 60B tokens.

## Round 3 — initial validation without CPT

Reuse the dataset and Base snapshot environment variables above. Use a fresh directory.

```bash
python -m nanollm.exp.inkling.run --round 3 --quick --screen-only --output .cache/inkling-round3
```

One teacher load covers the Base reference, training-only sensitivity calibration and all seven initial evaluations. The teacher and one frozen student reside on each GPU together during screening. This requires more evaluation memory than evaluating Base alone. No optimizer runs. Read `screen.csv` for initial PPL, the gap from Base in bits per token, and parameter counts. The fingerprint covers the same held-out inputs and labels for every row.

All students route 8 of 128 experts for three passes. E13 through E15 exceed the original 1B active target and test the cost of retaining more residual channels.

| Method | Hidden | Q/KV | Expert width | Comparison |
|---|---:|---:|---:|---|
| E7 | 1536 | 12/4 | 160 | Round 2 control |
| E12 | 1536 | 12/4 | 128 | E12 vs E13 isolates residual width |
| E13 | 1792 | 12/4 | 128 | Similar total parameters to E7 |
| E14 | 1792 | 12/4 | 96 | E17 vs E14 vs E15 isolates residual width |
| E15 | 2048 | 12/4 | 96 | Widest residual stream |
| E16 | 1536 | 9/3 | 160 | E16 vs E7 isolates attention head count |
| E17 | 1536 | 12/4 | 96 | E17 vs E12 vs E7 isolates expert width |

The single-variable comparisons change parameter count. Compare E7, E13 and E15 for a roughly fixed total budget with varying active compute. Use initial PPL to shortlist students and measure validation loss after equal training tokens and at equal elapsed time before choosing a long run.

For example, continue with two students using the exact saved indices. Keep the original preset, dataset, snapshot, world size and output directory. Without `--methods` all seven train.

```bash
python -m nanollm.exp.inkling.run --round 3 --quick --methods E7 E13 --output .cache/inkling-round3
```

Only selected students get FP32 initialization files. The screen stays in `screen.csv` and CPT results appear in `ranking.csv` and `validation.svg`.

## Round 4 — reconstruct the fixed E7 student before CPT

Run this independently of round 3. It uses the existing Base snapshot and pretokenized dataset environment variables.

```bash
export NPROC_PER_NODE=8
python -m nanollm.exp.inkling.run --round 4 --quick --screen-only --output .cache/inkling-repair
cat .cache/inkling-repair/screen.csv
```

Every row uses one sensitivity pruning plan, 1,536 hidden channels, 12 query heads, 4 KV groups, 128 experts of width 160, top-8 routing and three core passes. Each checkpoint fits in the existing E7 architecture. The screen uses no optimizer, next-token training or CPT. The initial sensitivity selection still takes gradients on training spans as in round 2. Reconstruction is a separate closed-form weight fit using the first full 8K training sequence on each rank (65,536 tokens on eight ranks). Those sequences can overlap the training spans. Validation plays no role in fitting.

| Method | What changes relative to E7 |
|---|---|
| E7 | Fresh sliced control |
| E18 | Fit the LM head from actual student final states to Base final states |
| E19 | Reconstruct missing input coordinates for Q/K/V, gates, relative and sink projections, dynamic KV convolutions, routers and expert gate/up projections |
| E20 | E19 plus attention output and expert down projections using retained teacher activations |
| E21 | E20 plus a new final-state fit |
| E22 | E19 plus attention output and expert down projections using the repaired student expert activations on sliced teacher inputs |
| E23 | E22 plus a new final-state fit |

Given reduced features X and full teacher features Y, solve for B minimizing
`||X B - Y||² + λ ||B - S||²`, where S maps retained channels to their original positions. The regularizer uses 5% of the mean diagonal of the pooled input Gram matrix with a small floor. Fold B into the next weight matrix. Ranks pool the sufficient statistics before solving. Core layers combine examples from all three visits. Each expert uses up to 512 teacher-routed examples per rank across visits. An unobserved expert retains the sliced output projection. E22 and E23 account for expert activation changes under the repaired gate/up weights. They still assume teacher routing and do not fit end-to-end routing errors. The head fit uses the actual student forward pass.

The design adapts reconstruction ideas from [ZipLM](https://arxiv.org/abs/2302.04089) and [reconstruction-optimized expert pruning](https://arxiv.org/abs/2610.27123) to width pruning within Inkling's shared layers. These experiments do not reproduce the papers' algorithms or presume their results transfer.

Read `screen.csv` sorted by initial PPL. Favor low teacher-to-student KL (nats per token) and high top-1 agreement on the same held-out positions. Compare E18/E7, E21/E20 and E23/E22 for the effect of head repair. Compare E22/E20 for the effect of the student expert activations. A lower validation PPL can coexist with a worse teacher match. Compare finalists after equal CPT before committing to 60B tokens.

The screen keeps one student and Base on each GPU, stages training activations in host RAM and evaluates teacher logits in chunks. Budget about 55–60 GB of disk for seven mixed-precision checkpoints, plus training checkpoint space if continuing. Host RAM use scales with the teacher width and rank count. For example, storing 48 visits × 8,192 positions × 3 streams of 3,072 BF16 features takes about 6.75 GiB per rank before global KV traces, serialization and temporary buffers. This is an estimate, not a measurement. A failed screen restarts the fit. A completed screen can be reused with the same settings and output directory.

For example, compare E7 and E23 after 200 updates each if E23 looks promising.

```bash
python -m nanollm.exp.inkling.run --round 4 --quick --methods E7 E23 --output .cache/inkling-repair
```

## Round 5 — isolate the cost of each E7 cut

This is an evaluation-only diagnostic. Use the Round 4 E7 indices to keep the channel identities fixed and skip calibration. The runner checks the dataset path, snapshot, world size, calibration settings, evaluation token budget and validation fingerprint against Round 4. Omit `--plan-from` to recalibrate from scratch in a fresh directory.

```bash
python -m nanollm.exp.inkling.run --round 5 --quick --screen-only \
    --plan-from .cache/inkling-repair --output .cache/inkling-isolation
cat .cache/inkling-isolation/effects.csv
cat .cache/inkling-isolation/screen.csv
```

Each cut uses the original E7 sensitivity selection without reconstruction. H reduces residual width to 1,536. A keeps 12 query and 4 KV heads. M reduces each expert to 160 intermediate neurons. All runs retain 128 experts and route to eight per token.

| Cut | Applied alone | Restore just this component in E7 |
|---|---|---|
| H | A1 | A4 (AM) |
| A | A2 | A5 (HM) |
| M | A3 | A6 (HA) |

`screen.csv` reports the measured validation PPL, teacher KL and top-1 agreement. The full three-cut row should reproduce Round 4 E7, subject to numerical variation. If other settings such as the loop gate rank differ between Base and E7, the extra Control row holds these settings at E7 values with all three widths restored.

`effects.csv` reports extra bits/token from applying each cut alone, applying it last, and averaging its marginal effect over the six possible orders (Shapley value). The average penalties sum to the E7 gap relative to Control, or Base if no extra control is needed. A positive added-last penalty measures how much loss is recovered by restoring that component alone. Compare this with the change in active and total parameter counts. This measures immediate pruning damage only. Validate any proposed new architecture after matched CPT.

The diagnostic streams one layer of expert weights into shared GPU storage on every visit. Logical parameter counts describe equivalent fully allocated models. No diagnostic checkpoints are trained or exported. Streaming adds overhead, so these runtimes cannot be used for throughput comparisons.

## Round 6 — keep the Base residual width near 3B total parameters

This round uses the original sensitivity score without weight reconstruction. It recalibrates once because Round 5's E7 indices cannot rank all candidate expert subsets. Screen first, then export and train selected candidates in the same directory.

```bash
out=.cache/inkling-round6
python -m nanollm.exp.inkling.run --round 6 --quick --screen-only --output "$out"
cat "$out/screen.csv"
python -m nanollm.exp.inkling.run --round 6 --quick --methods E7 E15 E24 E25 --output "$out"
```

| Method | Hidden | Q/KV | Experts/top-k | Expert width | Total B | Active B | Loop-adjusted B |
|---|---:|---:|---:|---:|---:|---:|---:|
| E7 | 1536 | 12/4 | 128/8 | 160 | 3.120 | 0.996 | 1.378 |
| E15 | 2048 | 12/4 | 128/8 | 96 | 2.951 | 1.253 | 1.686 |
| E24 | 2304 | 12/4 | 128/8 | 80 | 2.980 | 1.388 | 1.854 |
| E25 | 2304 | 12/4 | 64/4 | 160 | 2.977 | 1.384 | 1.847 |
| E26 | 2304 | 12/4 | 64/8 | 160 | 2.977 | 1.490 | 2.059 |
| E27 | 2304 | 24/8 | 128/8 | 64 | 2.964 | 1.690 | 2.457 |
| E28 | 2304 | 24/8 | 64/4 | 128 | 2.960 | 1.686 | 2.450 |

Only E7 stays within 1B active. E24 and E25 compare many narrow experts with fewer wider ones at similar estimated compute. E26 keeps A4's dimensions and routing count while halving the expert count. E25 vs E26 isolates top-k including the native routing scale. E27 and E28 preserve full attention at higher cost. Estimated training FLOPs/token in screen.csv use the model estimator at 8K and exclude checkpoint recomputation. Compare recovered PPL and measured throughput from ranking.csv before selecting a model for 60B tokens. Allow about 12 GB per selected FP32 initialization plus space for training checkpoints.
