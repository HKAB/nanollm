"""Opt-in per-rank training telemetry for offline analysis."""

import json
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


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
    def __init__(self, directory, *, rank, metadata):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / f"rank-{rank:05d}.jsonl").open("x", buffering=1, encoding="utf-8")
        self.loop_started = None
        self.write({
            "kind": "run", "rank": rank, "host": socket.gethostname(),
            "git_revision": git_revision() if rank == 0 else None, **metadata,
        })

    def write(self, record):
        self.file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def begin_step(self):
        self.started = perf_counter()
        if self.loop_started is None:
            self.loop_started = self.started
        self.phases = {}

    @contextmanager
    def phase(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.phases[name] = (perf_counter() - start) * 1000

    def end_step(self, step, *, tokens, update_ms, peak_allocated_bytes, captured):
        finished = perf_counter()
        self.write({
            "kind": "step",
            "step": step,
            "tokens": tokens,
            "loop_ms": (finished - self.started) * 1000,
            "elapsed_ms": (finished - self.loop_started) * 1000,
            "update_ms": update_ms,
            "peak_allocated_bytes": peak_allocated_bytes,
            "phase_wall_ms": self.phases,
            "captured": captured,
        })

    def close(self):
        self.file.close()
