# Dense loop students from Inkling-2-Mini-Base

Run from the repository root with the existing Inkling environment on one H100 80 GB.
Use the Base snapshot and the original 8K tokenized dataset. The optional E25 input
must be the **initial** Round 6 export, before recovery. Leave the production launcher unchanged.

```bash
export CUDA_VISIBLE_DEVICES=0
export INKLING_INIT_WEIGHTS=.cache/inkling-round6/E25.safetensors
# Reuse DATASET_ROOT and INKLING_TEACHER_PATH from the previous experiments.
out=.cache/inkling-dense
python -m nanollm.exp.inkling_dense.run --output "$out" --methods D1 D2 D3 D4 D5 D6 E25
cat "$out/ranking.csv"
```

The first run prepares the five sets of dense FFNs and one shared backbone. D6 reuses D3's
FFNs. Conversion exits before training begins. Each method runs in a separate process.
Without explicit methods the runner includes D1–D5 and adds D6 and E25 when the E25
initialization file exists. Pass `--e25 PATH` to override the environment or default path.

For a shorter check, start with `--methods D3 D6 E25 --steps 8 --warmup 3 --eval-steps 2`
and a separate output directory. Use `--steps 0` to produce only `screen.csv`.
Repeat with positive steps to benchmark from the same initializations. The default
30-update run includes both initial and final evaluation.

## Architecture and initialization

All dense models keep the 2,304 residual channels, 24 physical layers, three passes
over layers 6–17, softcapped gated activation, short convolutions, message gates,
vocabulary head and attention residual mechanism. The full Base backbone uses 24
query heads and eight KV groups. The reduced E25 backbone uses 12 and four.
There are no expert banks, routers, per-token dispatch or auxiliary routing losses
in the dense forward path.

| ID | Backbone | Initialization | FFN width | Total B | Loop-adjusted B |
|---|---|---|---:|---:|---:|
| D1 | Base | Four most frequently routed experts | 4,608 | 2.362 | 3.802 |
| D2 | Base | Four experts with diverse routing | 4,608 | 2.362 | 3.802 |
| D3 | Base | D2 with output reconstruction | 4,608 | 2.362 | 3.802 |
| D4 | Base | Three diverse experts with reconstruction | 3,456 | 2.171 | 3.420 |
| D5 | Base | Six diverse experts with reconstruction | 6,912 | 2.744 | 4.567 |
| D6 | E25 | Exact D3 FFNs, reduced attention | 4,608 | 2.039 | 3.156 |
| E25 | E25 | Existing sparse 64/top-4 control | 160 per expert | 2.977 | 1.847 |

The conversion adapts [Kim et al., Pruning and Distilling Mixture-of-Experts into Dense Language Models](https://arxiv.org/abs/2605.28207)
and the [authors' implementation](https://github.com/krafton-ai/moe-to-dense).
It uses input-dependent sigmoid routing with expert bias for selection and normalized
top-k scores for weighting. D2–D5 greedily maximize coverage using the Gram matrix
of the sparse routing weights. This is a routing-only diversity heuristic, distinct
from the paper's activation-weighted DO-ACP. Each layer is selected independently.
Core layers pool all three visits. We concatenate gate and up rows separately and
scale each expert's down columns by its mean weight when selected. For reconstruction,
ridge regression fits the down projection to the full teacher MoE output before the
short convolution, regularized towards those scaled weights. The calibration forward
passes use training tokens only. No gradient distillation is performed.

The teacher configuration in teacher.json describes the source. Load students with
`load_student` in run.py. Individual D*.safetensors files contain only FFN weights.
The benchmark does not save post-training checkpoints or modify production model loaders.

## How to interpret results

- D1/D2 isolate selection, D2/D3 isolate output fitting. All three execute the same
  operations, so small speed differences between them are measurement noise.
- D4/D3/D5 test dense FFN width with the same backbone. D3/D6 isolate backbone changes.
  D6/E25 compare dense and sparse FFNs using the same attention. Their FLOPs differ.
- Lower PPL and higher measured tok/s are better. A star in the terminal or
  `pareto=True` means no other completed candidate is at least as fast and as good
  with a strict improvement in one metric. Results update after each completed model.
- The 8-rank file split is preserved on one GPU. Training uses rank zero's files.
  The first two 8K sequences calibrate the teacher. Every student starts training
  immediately after those sequences. Validation cycles through the eight original
  validation streams. Default validation covers 65,536 tokens. Use `--eval-steps 32`
  to match the earlier quick sweep's 262,144 positions. Compare methods within this run.
- Each default run uses 30 updates of one 8,192-token sequence, including five LR
  warmup steps. BF16 compute, FP32 master weights, full activation checkpointing, SDPA,
  torch cross-entropy, fused AdamW, LR 5e-5, weight decay 0.1 and gradient clipping at
  1.0 apply equally to all students. The first five updates are excluded from timing.
  Throughput includes fetching the batch, forward, backward, clipping, optimizer and
  synchronization. It excludes conversion, validation, hashing and logging.
- Eager mode is the default for a short screen. Use `--compile` consistently across
  finalists for an optimized comparison. This single-GPU test uses a different batch
  and optimizer from distributed Muon training. Confirm finalists at longer token budgets.
- Allow roughly 20–25 GB of disk for the shared initialization files and additional
  host memory for teacher traces. The default two sequences store about 6.75 GiB of
  BF16 FFN input/output traces. Reduce `--calibration-steps` to 1 for less host memory.
  Conversion needs the full dequantized teacher on the GPU. If memory is tight, try a
  shorter `--length` as a separate experiment. GPU memory and speed require a server test.
- Repeating the same command skips completed methods. A new step count starts from the
  original initialization. Use a new output directory when changing calibration, data,
  weights, compilation, hardware or other settings. Summary CSVs cover the requested
  methods and current step count. Per-method JSON results are retained.
