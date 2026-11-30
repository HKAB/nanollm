# Base training performance

Normal `base_train` launches keep their existing timing and logging. There are three independent pieces of the profiling workflow.

| Option | Cost and output |
| --- | --- |
| `--perf` | Lightweight collection. Each rank writes one JSONL row per step using existing update timing and memory counters, plus host timings for periodic work. |
| `--profile-start-step N --profile-steps COUNT` | Enables metrics automatically and marks a bounded tracing window. Run under Nsight Systems to collect a timeline. Capture adds overhead during the window. |
| `python -m scripts.analyze_training_perf DIR` | Optional offline analysis. Generates `DIR/report.html` after training. No analyzer runs inside the trainer. |

The trainer prints the output path, which is `<model checkpoint directory>/perf/step-XXXXXX` with the starting optimizer step. A run resumed at step 500 writes to `perf/step-000500`. If profiling the same starting step again, use another model tag or move the previous performance folder first. Ranks write separate files, and telemetry adds no collectives in metrics-only mode.

## Metrics-only baseline

Use your normal model, dataset, and training settings. Use a separate model tag for scratch runs so they write to their own checkpoint directory.

```bash
python -m scripts.base_train \
  --pretrained-model-path "$MODEL" --dataset-root "$DATASET" \
  --model-tag perf-baseline --perf
```

## Capture on one NVIDIA node

Use the same training settings as the baseline. Step numbers are zero-based and absolute, including after resume. Choose a window after compile and warmup that fits within `--num-iterations`. Use a deliberately chosen short run for the first capture, and keep normal compile and batch settings. For a checkpoint or evaluation investigation, pick a window that includes the scheduled work.

```bash
cache_root="${NANOLLM_CACHE_DIR:-$HOME/.cache/nanollm}"
capture_dir="$cache_root/base_checkpoints/perf-capture/perf/step-000000"
mkdir -p "$capture_dir"
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture=nanollm_capture \
  --capture-range-end=stop --kill=none --discard-environment=true \
  -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
  -o "$capture_dir/base-train" \
  python -m scripts.base_train \
  --pretrained-model-path "$MODEL" --dataset-root "$DATASET" \
  --model-tag perf-capture \
  --profile-start-step 20 --profile-steps 5
```

For multiple local GPUs, replace `python -m scripts.base_train` with `torchrun --standalone --nproc-per-node=NUM_GPUS -m scripts.base_train`. Rank 0 opens the capture, and a barrier at each boundary keeps the marked window inside the capture for every rank. Those barriers can affect timing near the edges. On supported Nsight Systems and NCCL versions, add `nccl` to `--trace` for detailed collective events. The CUDA trace already shows NCCL GPU kernels when NCCL launches them. See the [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/).

## Review after training

```bash
cache_root="${NANOLLM_CACHE_DIR:-$HOME/.cache/nanollm}"
capture_dir="$cache_root/base_checkpoints/perf-capture/perf/step-000000"
baseline_dir="$cache_root/base_checkpoints/perf-baseline/perf/step-000000"
python -m scripts.analyze_training_perf "$capture_dir" \
  --baseline "$baseline_dir" --warmup-steps 10
```

Open `report.html` in a browser. The report shows loop throughput, p50 and p95 update latency, a clickable latency chart, per-rank details, and cumulative periodic phase time. The baseline comparison uses matching completed untraced steps on both runs. Use both runs' configuration panels to check comparability. Loop throughput covers the training loop through final evaluation and checkpointing, excluding setup and teardown.

For GPU timing, open the linked `.nsys-rep` in Nsight Systems. Search for a label such as `train/step 20 rank 0`, then inspect the CUDA API, GPU stream, and copy lanes. The data labels show where the host loaded rows, packed tensors, and submitted the copy. The CUDA copy lane shows when the GPU transfer ran. GPU work across streams can overlap.

For an optional kernel and copy summary, run this after capture.

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$capture_dir/base-train.nsys-rep"
```
