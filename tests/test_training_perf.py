import pytest

from nanollm.training_perf import TrainingPerfRecorder
from scripts.analyze_training_perf import read_run, render_report, update_stats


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
            recorder.begin_step()
            if step == 22:
                with recorder.phase("validation"):
                    pass
            recorder.end_step(
                step, tokens=100 if duration is not None else 0,
                update_ms=duration, peak_allocated_bytes=0, captured=step == captured,
            )
        recorder.close()


def test_report_uses_matching_untraced_steps_and_the_slowest_rank(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    write_run(current, updates=[[10, 999, 30, None], [20, 999, 40, None]], captured=21)
    write_run(baseline, updates=[[20, 100, 60, None], [40, 100, 80, None]])
    (current / "base run.nsys-rep").touch()

    _, _, steps = read_run(current)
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

    _, _, steps = read_run(tmp_path)
    assert list(steps) == [20]
    assert "Run coverage is incomplete." in render_report(tmp_path, None, warmup_steps=0)
    with pytest.raises(FileExistsError):
        TrainingPerfRecorder(tmp_path, rank=1, metadata={})
    assert rank_path.read_text().startswith(original)
