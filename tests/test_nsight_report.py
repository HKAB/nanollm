import sqlite3

from nanollm.nsight_report import analyze_export
from scripts.analyze_training_perf import render_traces, representative_steps


def test_nsight_uses_process_scoped_launch_ids_and_merges_device_overlap(tmp_path):
    export = tmp_path / "capture.sqlite"
    with sqlite3.connect(export) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS (start, end, eventType, globalTid, text, textId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId, nameId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start, end, globalTid, correlationId, nameId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, deviceId, globalPid, correlationId, shortName);
            INSERT INTO StringIds VALUES
                (1, 'generic_gemm'), (2, 'flash_bwd_kernel'), (3, 'model/mlp'), (4, 'cudaStreamSynchronize_v3020');
        """)
        p0, p1 = 31 << 24, 42 << 24
        db.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?, ?)", [
            (1, 200, p0 + 8, "train/step 10 rank 0", None),
            (1, 200, p1 + 9, "train/step 10 rank 1", None),
            (2, 100, p0 + 8, "train/forward", None),
            (2, 100, p1 + 9, "train/forward", None),
            (5, 90, p0 + 8, None, 3),
            (100, 190, p1 + 9, "train/backward", None),
        ])
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", [
            (10, 11, p0 + 8, 5, None),
            (10, 11, p1 + 9, 5, None),
            (60, 61, p0 + 8, 6, None),
            (61, 68, p0 + 8, 8, 4),
        ])
        # Backward uses a worker thread and a direct driver launch.
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (105, 106, ?, 7, NULL)", (p1 + 10,))
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)", [
            (30, 80, 0, p0, 5, 1),
            (70, 90, 0, p0, 6, 1),
            (20, 45, 1, p1, 5, 1),
            (130, 170, 1, p1, 7, 2),
        ])
    result = analyze_export(export)
    assert result.steps == {(10, 0), (10, 1)}
    assert result.phases["Forward"].total_ns == 95
    assert result.components["Forward", "MLP", "NVTX range"].total_ns == 70
    assert result.components["Forward", "Unattributed", "—"].total_ns == 25
    assert result.components["Backward", "Full attention", "Kernel name"].total_ns == 40
    assert result.kernels["Forward", "MLP", "NVTX range", "generic_gemm"].count == 2
    assert result.devices[0].active_ns == 60
    assert result.devices[1].active_ns == 65
    assert result.host_waits["Forward", "MLP", "cudaStreamSynchronize_v3020"].total_ns == 7
    (tmp_path / "capture.nsys-rep").touch()
    html = render_traces(tmp_path)
    assert "1 training step across 2 ranks" in html
    assert "href='capture.nsys-rep'" in html
    assert "Top kernels by total GPU time" in html


def test_report_uses_only_representative_steps():
    steps = {
        step: {0: {"tokens": 100, "captured": 50 <= step <= 54, "update_ms": step + 10, "loop_ms": step + 20}}
        for step in range(200)
    }
    steps[12][0]["loop_ms"] = 1000
    assert representative_steps(steps, start=10) == {
        107: ["Median update"], 52: ["Median captured update"],
        199: ["Slowest steady-state update"], 12: ["Slowest overall loop step"],
    }
