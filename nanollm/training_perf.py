"""Opt-in per-rank training telemetry for offline analysis."""

import json
import logging
import socket
import subprocess
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch

from nanollm.cuda_memory import sample_cuda_memory


def global_step_loss(micro_losses):
    """Mean over equal-sized, unmasked pretraining microbatches on all ranks."""
    value = torch.stack(micro_losses).float().mean()
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(value)
        value.div_(torch.distributed.get_world_size())
    return value.item()


class UpdateMetrics:
    """Keep the loss EMA across compatible resumes, timing only within this process."""

    def __init__(self, state=None):
        # Older checkpoints averaged just the last local microbatch.
        state = state or {}
        self.count = state.get("global_loss_steps", 0)
        self.ema = state["smooth_train_loss"] if self.count else 0.0
        self.durations = deque(maxlen=50)
        self.warmed_up = False

    def update(self, loss, seconds, remaining):
        self.count += 1
        self.ema = 0.9 * self.ema + 0.1 * loss
        self.durations.append(seconds)
        # Discard the startup/compilation outlier once a second sample exists.
        if len(self.durations) == 2 and not self.warmed_up:
            self.durations.popleft()
            self.warmed_up = True
        eta = remaining * sum(self.durations) / len(self.durations)
        return self.ema / (1 - 0.9 ** self.count), eta


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class TrainingPerfRecorder:
    def __init__(self, directory, *, rank, metadata, cuda_device=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.rank = rank
        self.cuda_device = cuda_device
        self.previous_peak = 0
        self.file = (directory / f"rank-{rank:05d}.jsonl").open("x", buffering=1, encoding="utf-8")
        self.loop_started = None
        self.write({
            "kind": "run", "rank": rank, "host": socket.gethostname(),
            "git_revision": git_revision() if rank == 0 else None, **metadata,
        })

    def write(self, record):
        self.file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def run_peak_allocated(self):
        return max(self.previous_peak, torch.cuda.max_memory_allocated(self.cuda_device))

    def begin_step(self, step, *, captured=False):
        self.started = perf_counter()
        if self.loop_started is None:
            self.loop_started = self.started
        self.step = step
        self.captured = captured
        self.phases = {}
        self.memory = {}
        if self.cuda_device is not None:
            self.previous_peak = self.run_peak_allocated()
            torch.cuda.reset_peak_memory_stats(self.cuda_device)
            self.memory["step_start"] = sample_cuda_memory(self.cuda_device)

    def before_update(self):
        if self.cuda_device is not None:
            self.memory["before_update"] = sample_cuda_memory(self.cuda_device)

    @contextmanager
    def phase(self, name):
        start = perf_counter()
        try:
            with self.watch_oom(name):
                yield
        finally:
            self.phases[name] = (perf_counter() - start) * 1000

    @contextmanager
    def watch_oom(self, phase, microbatch=None):
        try:
            yield
        except torch.cuda.OutOfMemoryError as error:
            if self.cuda_device is not None:
                try:
                    self.record_oom(phase, microbatch, error)
                except Exception as diagnostic_error:
                    logging.getLogger(__name__).warning("Could not write CUDA OOM telemetry: %s", diagnostic_error)
            raise

    def record_oom(self, phase, microbatch, error):
        record = {
            "kind": "oom",
            "step": self.step,
            "phase": phase,
            "microbatch": microbatch,
            "captured": self.captured,
            "message": str(error),
            "memory": dict(self.memory),
        }
        try:
            record["memory"]["oom"] = sample_cuda_memory(self.cuda_device)
        except Exception as diagnostic_error:
            record["memory_error"] = str(diagnostic_error)
        snapshot = self.directory / f"oom-rank-{self.rank:05d}-step-{self.step:06d}.pickle"
        try:
            torch.cuda.memory._dump_snapshot(str(snapshot))
            record["snapshot"] = snapshot.name
        except Exception as diagnostic_error:
            record["snapshot_error"] = str(diagnostic_error)
        self.write(record)

    def end_step(self, *, tokens, update_ms):
        finished = perf_counter()
        if self.cuda_device is not None:
            self.memory["step_end"] = sample_cuda_memory(self.cuda_device)
        self.write({
            "kind": "step",
            "step": self.step,
            "tokens": tokens,
            "loop_ms": (finished - self.started) * 1000,
            "elapsed_ms": (finished - self.loop_started) * 1000,
            "update_ms": update_ms,
            "memory": self.memory,
            "phase_wall_ms": self.phases,
            "captured": self.captured,
        })

    def close(self):
        self.file.close()
