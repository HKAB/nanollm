import csv
import json
from dataclasses import replace
from xml.etree import ElementTree

import torch
import pytest

from nanollm.exp.inkling import METHODS, record_validation, student_config, validation_loss
from nanollm.exp.inkling.plot import report
from nanollm.exp.inkling.prepare import calibrate
from nanollm.exp.inkling.pruning import VisitScores, make_plan, transfer
from nanollm.models.inkling import InklingConfig, InklingModel


def test_student_budgets():
    for method in METHODS:
        with torch.device("meta"):
            model = InklingModel(student_config(method))
        assert model.config.execution_depth == 48
        expected = 2948321664 if method in ("E4", "E5") else 2949894528
        assert model.num_scaling_params()["total"] == expected


def test_visit_scores_preserve_cancelled_gradients():
    weight = torch.nn.Parameter(torch.ones(2, 3))
    observer = VisitScores(weight, 3)
    (observer(weight) + observer(weight) - 2 * observer(weight)).sum().backward()
    assert weight.grad is None
    assert observer.channels[0].count_nonzero() == 0
    assert (observer.channels[1:] > 0).all()
    observer.handle.remove()


def test_calibration_and_hybrid_transfer():
    torch.manual_seed(13)
    cfg = InklingConfig(vocab_size=23, emb_dim=12, n_heads=4, n_kv_groups=2, head_dim=4,
                        n_layers=6, core_start=2, core_end=4, block_size=2, loop_gate_rank=4,
                        num_experts=6, num_experts_per_tok=3, moe_intermediate_size=12,
                        sliding_window=4, rel_extent=4)
    teacher = InklingModel(cfg)
    teacher.init_weights()
    teacher.eval().requires_grad_(False)
    for layer in teacher.transformer.h[cfg.core_start:cfg.core_end]:
        for gate in layer.message_gates:
            gate.message.weight.normal_(std=0.1)
    tokens = torch.randint(0, cfg.vocab_size, (1, 11))
    before = teacher(tokens)
    ordinary, loop = calibrate(teacher, iter([(tokens, tokens)]), 1)
    torch.testing.assert_close(before, teacher(tokens))
    assert len(loop) == len(ordinary) == 2 * cfg.n_layers
    target = replace(cfg, emb_dim=8, n_heads=2, n_kv_groups=1, num_experts=3,
                     num_experts_per_tok=2, moe_intermediate_size=6)
    for dest in (cfg, target):
        plan = make_plan(cfg, dest, zip(loop[::2], loop[1::2]))
        student = InklingModel(dest)
        with torch.no_grad():
            for value in student.state_dict().values():
                value.fill_(float("nan"))
        transfer(student, teacher, plan)
        assert all(t.isfinite().all() for t in student.state_dict().values())
        if dest == cfg:
            torch.testing.assert_close(before, student(tokens))
    selected = plan["layers"][2]
    source = teacher.transformer.h[2]
    block = student.transformer.h[2]
    ids = selected["experts"]
    neurons = selected["neurons"]
    hidden = plan["hidden"]
    for j, expert in enumerate(ids):
        torch.testing.assert_close(block.mlp.down_proj[j], source.mlp.down_proj[expert][hidden][:, neurons[j]])
        torch.testing.assert_close(block.mlp.gate_up_proj[j, 6:], source.mlp.gate_up_proj[expert][neurons[j]+12][:, hidden])
    torch.testing.assert_close(block.mlp.gate.weight, source.mlp.gate.weight[ids][:, hidden])
    bpt, count, _ = validation_loss(student, iter([(tokens, tokens)]), 1)
    assert count == tokens.numel()
    loss = student(tokens, tokens)
    assert bpt == pytest.approx(loss.item() / 0.69314718)
    loss.backward()
    assert torch.isfinite(loss) and block.mlp.down_proj.grad is not None


@pytest.mark.parametrize("quick", [False, True])
def test_rankings_include_pretraining_baseline(tmp_path, quick):
    (tmp_path / "settings.json").write_text(json.dumps(dict(steps=2, tokens_per_update=524288, quick=quick)))
    for i, method in enumerate(METHODS):
        for step in range(3):
            record_validation(tmp_path, method, step, step * 524288, 10 - step * i / 2, 1048576, "same", 27000, 53.24)
        (tmp_path / f"{method}.done").touch()
    report(tmp_path)
    ElementTree.parse(tmp_path / "validation.svg")
    with (tmp_path / "ranking.csv").open() as stream:
        ranking = list(csv.DictReader(stream))
    assert len(ranking) == 6 and ranking[0]["method"] == "E5"
    assert float(ranking[0]["initial_perplexity"]) == 1024
    assert float(ranking[0]["final_perplexity"]) == 32
    if quick:
        assert "perplexity (log scale)" in (tmp_path / "validation.svg").read_text()
    with pytest.raises(ValueError, match="Validation tokens changed"):
        record_validation(tmp_path, "E5", 0, 0, 8, 1048576, "different", None, 0)


def test_quick_sweep_budget(tmp_path, monkeypatch):
    from nanollm.exp.inkling import run

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["run", "--quick", "--output", str(tmp_path / "quick")])
    launches = []

    def capture(command, *, cwd, env, check):
        launches.append((command, env.copy()))

    monkeypatch.setattr(run.subprocess, "run", capture)
    monkeypatch.setattr(run, "report", lambda directory: None)
    run.main()
    assert len(launches) == 7
    for command, env in launches[1:]:
        assert env["GRAD_ACCUM_STEPS"] == "1" and env["MAX_SEQ_LEN"] == "8192"
        assert env["NUM_ITERATIONS"] == "200"
        assert command[command.index("--eval-every") + 1] == "25"
        assert command[command.index("--eval-tokens") + 1] == "262144"
