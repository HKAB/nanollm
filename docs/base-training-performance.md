# Base training performance

Normal `base_train` launches keep their existing timing and logging. There are three independent pieces of the profiling workflow.

| Option | Cost and output |
| --- | --- |
| `--perf` | Each rank writes step timing, GPU memory samples, and allocator peaks to JSONL. A CUDA OOM during an instrumented phase also writes a failure record and attempts to save an allocator snapshot. |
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
  --capture-range-end=stop --kill=none \
  -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
  -o "$capture_dir/base-train" \
  python -m scripts.base_train \
  --pretrained-model-path "$MODEL" --dataset-root "$DATASET" \
  --model-tag perf-capture \
  --profile-start-step 20 --profile-steps 5
```

Use the full path to `nsys` if it is outside `PATH`. To omit the target environment from the report, add `--discard-environment=true` when `nsys profile --help` lists it. Nsight Systems 2023.2 does not support that flag.

For multiple local GPUs, replace `python -m scripts.base_train` with `torchrun --standalone --nproc-per-node=NUM_GPUS -m scripts.base_train`. Rank 0 opens the capture, and a barrier at each boundary keeps the marked window inside the capture for every rank. Those barriers can affect timing near the edges. On supported Nsight Systems and NCCL versions, add `nccl` to `--trace` for detailed collective events. The CUDA trace already shows NCCL GPU kernels when NCCL launches them. See the [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/).

## Review after training

```bash
cache_root="${NANOLLM_CACHE_DIR:-$HOME/.cache/nanollm}"
capture_dir="$cache_root/base_checkpoints/perf-capture/perf/step-000000"
baseline_dir="$cache_root/base_checkpoints/perf-baseline/perf/step-000000"
python -m scripts.analyze_training_perf "$capture_dir" \
  --baseline "$baseline_dir" --warmup-steps 10
```

Open `report.html` in a browser. The report shows loop throughput, p50 and p95 update and periodic-phase latency, and per-rank memory extremes. It keeps at most four step drill-downs for the median update, median captured update, slowest steady-state update, and slowest overall loop step. OOM details are available independently of those examples. Baseline comparisons use matching completed untraced steps. Loop throughput covers the training loop through final evaluation and checkpointing, excluding setup and teardown.

## Find expensive model components

Place the `.nsys-rep` beside the rank JSONL files before running the analyzer. If the analyzer host has `nsys`, it makes a temporary SQLite export automatically. You can also export the capture on the training host and put the matching `.sqlite` beside the rank files. The analyzer can read the export without `nsys` installed.

```bash
nsys export --type sqlite --output "$capture_dir/base-train.sqlite" "$capture_dir/base-train.nsys-rep"
python -m scripts.analyze_training_perf "$capture_dir"
```

Start with a short warm capture using your normal compile settings. The report ranks CUDA kernels by total GPU time, shows launch count and mean and maximum duration, and groups kernels by forward, backward, optimizer, and other phases. It also shows each captured device's kernel-active time with overlaps merged and the longest host synchronization and blocking-copy calls. Kernel totals can overlap across streams and devices. Use the Nsight timeline to confirm whether a hot kernel or host call delays the step. [Nsight Systems SQLite schema and analysis](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

Qwen and Qwen-Ma captures label the fused Liger loss at its existing compiler boundary. For a separate diagnostic capture with `--no-compile`, the forward pass also labels the embedding, Gated DeltaNet, full attention, and MLP. Distinctive kernel names can provide component hints in compiled captures and backward. The report shows the attribution source and keeps ambiguous kernels unattributed. Compare performance changes against runs with your normal compile settings.

## Investigate GPU memory

Start with `--perf` to measure the workload without an Nsight capture. Each rank samples device-wide free and total VRAM plus PyTorch allocated and reserved bytes at step start, immediately before the optimizer update's first microbatch, and at step end. PyTorch allocator peaks cover the whole step, including periodic work. The lowest sampled free value can miss transient dips, and free VRAM and unused reserved memory cannot be added to predict whether a large allocation will succeed.

For a CUDA OOM in a measured phase, the report shows the failing rank, step, phase, microbatch when applicable, and the original error. It includes the last boundary samples and an OOM-time sample when available. Open the linked `.pickle` with the [PyTorch memory viewer](https://pytorch.org/memory_viz) to inspect the allocator state after the failure. The snapshot contains PyTorch allocator segments and blocks. Allocations made directly by libraries such as NCCL can still affect device-wide free VRAM.

For a memory timeline, add `--cuda-memory-usage=true` to the `nsys profile` command and inspect the CUDA GPU Memory Allocation Graph. Choose a short window that includes the failing step and the preceding updates. Memory tracing can add overhead, so compare it with a metrics-only run when GPU headroom is tight. [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/#cuda-gpu-memory-allocation-graph)

For GPU timing, open the linked `.nsys-rep` in Nsight Systems. Search for a label such as `train/step 20 rank 0`, then inspect the CUDA API, GPU stream, and copy lanes. The data labels show where the host loaded rows, packed tensors, and submitted the copy. The CUDA copy lane shows when the GPU transfer ran. GPU work across streams can overlap.

For an optional kernel and copy summary, run this after capture.

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$capture_dir/base-train.nsys-rep"
```
