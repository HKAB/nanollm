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
