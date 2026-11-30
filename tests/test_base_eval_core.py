import pytest
import torch

from scripts import base_eval
from tasks.pretrain.core import CoreTask


def test_evaluate_core_uses_task_metadata_and_fractional_baseline(monkeypatch):
    task = CoreTask("example", "multiple_choice", 0, "\nĐáp án: ", 0.25)
    rows = [
        {"query": "Q1", "choices": ["A", "B"], "gold": 0},
        {"query": "Q2", "choices": ["A", "B"], "gold": 1},
    ]
    captured = {}

    monkeypatch.setattr(base_eval, "CORE_TASKS", (task,))
    monkeypatch.setattr(base_eval, "load_core_data", lambda: {"example": rows})

    def fake_evaluate_task(model, tokenizer, data, device, task_meta):
        captured.update(task_meta)
        assert len(data) == 1
        return 0.625

    monkeypatch.setattr(base_eval, "evaluate_task", fake_evaluate_task)

    result = base_eval.evaluate_core(None, None, "cpu", max_per_task=1)

    assert captured == {
        "task_type": "multiple_choice",
        "num_fewshot": 0,
        "continuation_delimiter": "\nĐáp án: ",
    }
    assert result["results"] == {"example": 0.625}
    assert result["centered_results"]["example"] == pytest.approx(0.5)
    assert result["core_metric"] == pytest.approx(0.5)


def test_core_preflight_checks_largest_local_batch_of_each_width(monkeypatch):
    lengths_and_choices = [(12, 2), (4, 2), (24, 2), (8, 3), (40, 2), (6, 2)]
    monkeypatch.setattr(base_eval, "core_task_batches", lambda limit: [(None, {}, lengths_and_choices)])

    def fake_prepare_example(idx, model, tokenizer, data, task_meta):
        length, choices = data[idx]
        return [[1] * length] * choices, [], []

    class Tokenizer:
        def get_pad_token_id(self):
            return 0

    probe_shapes = []
    monkeypatch.setattr(base_eval, "prepare_example", fake_prepare_example)
    monkeypatch.setattr(base_eval, "forward_model", lambda model, inputs: probe_shapes.append(inputs.shape))
    base_eval.check_core_memory(None, Tokenizer(), torch.device("cpu"), 6, rank=1, world_size=2)

    assert probe_shapes == [(2, 6), (3, 8)]
