"""Aggregate kernel activity from an Nsight Systems SQLite export."""

import re
import shutil
import sqlite3
import subprocess
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory


STEP_LABEL = re.compile(r"train/step (\d+) rank (\d+)$")
PHASES = {
    "train/forward": "Forward",
    "train/backward": "Backward",
    "train/optimizer": "Optimizer",
    "train/grad_clip": "Gradient clipping",
    "train/next_batch": "Next batch",
    "train/pre_update_sync": "Pre-update sync",
    "train/loss_readback_and_sync": "Loss readback and sync",
    "validation": "Validation",
    "core_eval": "CORE evaluation",
    "sampling": "Sampling",
    "checkpoint": "Checkpoint",
}
COMPONENTS = {
    "model/embedding": "Embedding",
    "model/gated_deltanet": "Gated DeltaNet",
    "model/full_attention": "Full attention",
    "model/mlp": "MLP",
    "model/liger_loss": "Fused Liger loss",
}
# Only use distinctive signatures. A generic GEMM or fused pointwise kernel can
# serve several modules in the same graph.
KERNEL_HINTS = (
    (re.compile(r"liger.*(?:cross_entropy|softmax)", re.I), "Fused Liger loss"),
    (re.compile(r"gated_delta|chunk_gdr", re.I), "Gated DeltaNet"),
    (re.compile(r"flash_attn|flash_fwd|flash_bwd|fmha|scaled_dot_product", re.I), "Full attention"),
    (re.compile(r"embedding(?:_dense)?_backward|(?:^|[_:])embedding(?:_|$)", re.I), "Embedding"),
)
HOST_WAIT = re.compile(
    r"^(?:cuda|cu)(?:(?:Device|Ctx|Stream|Event)Synchronize|Memcpy(?:DtoH|HtoD|DtoD)?)(?:_v\d+)?$"
)


@dataclass
class KernelTime:
    count: int = 0
    total_ns: int = 0
    max_ns: int = 0

    def add(self, duration):
        self.count += 1
        self.total_ns += duration
        self.max_ns = max(self.max_ns, duration)


@dataclass
class DeviceTime:
    first_ns: int
    end_ns: int
    active_ns: int = 0

    def add(self, start, end):
        # Query results arrive in start order. Add only time outside the most
        # recent union of kernel intervals on this device.
        self.active_ns += max(0, end - max(start, self.end_ns))
        self.end_ns = max(self.end_ns, end)


@dataclass
class KernelBreakdown:
    phases: dict = field(default_factory=lambda: defaultdict(KernelTime))
    components: dict = field(default_factory=lambda: defaultdict(KernelTime))
    kernels: dict = field(default_factory=lambda: defaultdict(KernelTime))
    host_waits: dict = field(default_factory=lambda: defaultdict(KernelTime))
    devices: dict = field(default_factory=dict)
    steps: set = field(default_factory=set)


def analyze_capture(path):
    if path.suffix == ".sqlite":
        return analyze_export(path)
    nsys = shutil.which("nsys")
    if not nsys:
        raise ValueError("Nsight Systems CLI is unavailable. Place the capture's SQLite export alongside it.")
    with TemporaryDirectory(prefix="nanollm-nsight-") as directory:
        export = Path(directory) / "capture.sqlite"
        subprocess.run(
            [nsys, "export", "--type", "sqlite", "--output", str(export), str(path.resolve())],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        return analyze_export(export)


def read_ranges(db, tables):
    ranges = defaultdict(list)
    if "NVTX_EVENTS" not in tables:
        return ranges
    for start, end, thread, name in db.execute("""
        SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE n.eventType = 59 AND n.end > n.start AND n.globalTid IS NOT NULL
        ORDER BY n.start
    """):
        step = STEP_LABEL.fullmatch(name or "")
        if step:
            ranges["step", thread >> 24].append((start, end, tuple(map(int, step.groups()))))
        if name in PHASES:
            ranges["phase", thread >> 24].append((start, end, PHASES[name]))
        if name in COMPONENTS:
            ranges["component", thread].append((start, end, COMPONENTS[name]))
    return ranges


def enclosing(ranges, start, end):
    index = bisect_right(ranges, start, key=lambda interval: interval[0]) - 1
    if index >= 0 and end <= ranges[index][1]:
        return ranges[index][2]
    return None


def cuda_launch_scopes(db, tables, ranges, breakdown):
    scopes = {}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in tables:
            continue
        for corr, thread, start, end, name in db.execute(f"""
            SELECT a.correlationId, a.globalTid, a.start, a.end, s.value
            FROM {table} a LEFT JOIN StringIds s ON a.nameId = s.id
            WHERE a.correlationId > 0 AND a.globalTid IS NOT NULL
        """):
            process = thread >> 24
            step = enclosing(ranges.get(("step", process), ()), start, end)
            phase = enclosing(ranges.get(("phase", process), ()), start, end)
            component = enclosing(ranges.get(("component", thread), ()), start, end)
            if step or phase or component:
                key = process, corr
                # Prefer the runtime launch when both APIs carry this correlation.
                scopes.setdefault(key, (step, phase, component))
            if table == "CUPTI_ACTIVITY_KIND_RUNTIME" and phase and HOST_WAIT.fullmatch(name or ""):
                breakdown.host_waits[phase, component or "—", name].add(end - start)
    return scopes


def identify_component(name, component):
    if component:
        return component, "NVTX range"
    for pattern, label in KERNEL_HINTS:
        if pattern.search(name):
            return label, "Kernel name"
    return "Unattributed", "—"


def analyze_export(path):
    breakdown = KernelBreakdown()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables:
            raise ValueError("The SQLite export has no CUDA kernel table.")
        ranges = read_ranges(db, tables)
        scopes = cuda_launch_scopes(db, tables, ranges, breakdown) if ranges else {}
        kernels = db.execute("""
            SELECT k.start, k.end, k.deviceId, k.globalPid, k.correlationId,
                   COALESCE(s.value, 'Unknown kernel')
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName
            WHERE k.end > k.start
            ORDER BY k.start
        """)
        for start, end, device, process, correlation, name in kernels:
            duration = end - start
            step, phase, component = scopes.get(((process or 0) >> 24, correlation), (None, None, None))
            if step is not None:
                breakdown.steps.add(step)
            phase = phase or "Unscoped"
            breakdown.phases[phase].add(duration)
            label, source = "—", "—"
            if phase in {"Forward", "Backward"}:
                label, source = identify_component(name, component)
                breakdown.components[phase, label, source].add(duration)
            breakdown.kernels[phase, label, source, name].add(duration)
            breakdown.devices.setdefault(device, DeviceTime(start, start)).add(start, end)
    return breakdown
