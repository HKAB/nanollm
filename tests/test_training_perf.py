import pytest
import torch

import nanollm.training_perf as training_perf
from nanollm.training_perf import TrainingPerfRecorder
from scripts.analyze_training_perf import complete_steps, read_run, render_report, update_stats


def write_run(directory, *, updates, captured=None):
    for rank, times in enumerate(updates):
        recorder = TrainingPerfRecorder(
            directory,
            rank=rank,
            metadata={
                "world_size": len(updates),
                "start_step": 20,
                "end_step": 23,
                "total_batch_size": 100,
                "profile_stop_step": None if captured is None else captured + 1,
                "device": f"cuda:{rank}",
                "device_name": "Test <GPU>",
            },
        )
        for step, duration in enumerate(times, start=20):
            recorder.begin_step(step, captured=step == captured)
            if step == 22:
                with recorder.phase("validation"):
                    pass
            recorder.end_step(
                tokens=100 if duration is not None else 0, update_ms=duration,
            )
        recorder.close()


def test_report_uses_matching_untraced_steps_and_the_slowest_rank(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    write_run(current, updates=[[10, 999, 30, None], [20, 999, 40, None]], captured=21)
    write_run(baseline, updates=[[20, 100, 60, None], [40, 100, 80, None]])
    (current / "base run.nsys-rep").touch()

    _, _, steps, _ = read_run(current)
    assert update_stats(steps, 20, 23) == (2, 20, 40, pytest.approx(10000 / 3))
    html = render_report(current, baseline, warmup_steps=0)
    assert "<td>Baseline</td><td>2</td><td>40.0</td><td>80.0</td><td>1,667</td>" in html
    assert "+100.0%" in html
    assert "train/step 21 rank" in html
    assert "base%20run.nsys-rep" in html
    assert "Test &lt;GPU&gt;" in html


def test_report_excludes_incomplete_steps_and_preserves_rank_files(tmp_path):
    write_run(tmp_path, updates=[[10, 15, 20, None], [25]])
    rank_path = tmp_path / "rank-00001.jsonl"
    original = rank_path.read_text()
    with rank_path.open("a") as stream:
        stream.write('{"kind":')

    run, _, steps, _ = read_run(tmp_path)
    assert list(complete_steps(run, steps)) == [20]
    assert "Run coverage is incomplete." in render_report(tmp_path, None, warmup_steps=0)
    with pytest.raises(FileExistsError):
        TrainingPerfRecorder(tmp_path, rank=1, metadata={})
    assert rank_path.read_text().startswith(original)


def test_gpu_memory_report_preserves_failed_rank_and_step(tmp_path, monkeypatch):
    write_run(tmp_path, updates=[[10, 15]])
    rank_path = tmp_path / "rank-00000.jsonl"
    rank_path.write_text(rank_path.read_text().replace('"world_size":1', '"world_size":2'))

    gib = 1024**3
    device = torch.device("cuda:1")
    sample = {
        "allocated_bytes": 31 * gib, "reserved_bytes": 36 * gib,
        "peak_allocated_bytes": 45 * gib, "peak_reserved_bytes": 49 * gib,
        "free_bytes": 4 * gib, "total_bytes": 80 * gib,
    }
    reset_devices = []
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 50 * gib)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_devices.append)
    monkeypatch.setattr(training_perf, "sample_cuda_memory", lambda device: sample.copy())
    monkeypatch.setattr(torch.cuda.memory, "_dump_snapshot", lambda path: (tmp_path / path).touch())

    _, metadata, _, _ = read_run(tmp_path)
    rank_metadata = {key: value for key, value in metadata[0].items() if key not in {"kind", "rank"}}
    recorder = TrainingPerfRecorder(tmp_path, rank=1, metadata=rank_metadata, cuda_device=device)
    recorder.begin_step(20)
    recorder.before_update()
    recorder.end_step(tokens=100, update_ms=20)
    recorder.begin_step(21, captured=True)
    recorder.before_update()
    error = torch.cuda.OutOfMemoryError("Tried to allocate 8.00 GiB")
    with pytest.raises(torch.cuda.OutOfMemoryError) as failure:
        with recorder.watch_oom("backward", 3):
            raise error
    recorder.close()

    run, _, steps, failures = read_run(tmp_path)
    assert failure.value is error
    assert reset_devices == [device, device]
    assert list(complete_steps(run, steps)) == [20]
    assert steps[20][1]["memory"]["step_end"] == sample
    assert failures[0][1]["memory"]["oom"] == sample
    html = render_report(tmp_path, None, warmup_steps=0)
    assert "<td>1</td><td>4.00</td><td>20</td><td>45.00</td><td>49.00</td>" in html
    assert "Step 21 · rank 1 · backward · microbatch 3" in html
    assert "Tried to allocate 8.00 GiB" in html
    assert "oom-rank-00001-step-000021.pickle" in html
