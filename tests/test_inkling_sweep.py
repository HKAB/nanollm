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


def test_round2_layouts():
    from nanollm.exp.inkling import ROUND2

    for method in ROUND2:
        cfg = student_config(method)
        with torch.device("meta"):
            counts = InklingModel(cfg).num_scaling_params()
        assert cfg.execution_depth == 48 and cfg.context_length == 8192
        assert 2.9e9 < counts["total"] < 3.13e9
        assert 6e8 < counts["active"] < 1e9
    assert student_config("E11") == replace(student_config("E2"), num_experts_per_tok=4)
    assert student_config("E10") == student_config("E4")


def test_base_validation_and_reference(tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from nanollm.exp.inkling import prepare
    from nanollm.exp.inkling.reference import compare

    tokens = torch.arange(8193).reshape(1, -1) % 8
    x, y = tokens[:, :-1], tokens[:, 1:]

    class Decoder:
        def get_device(self):
            return "cpu"

        def __call__(self, x, hidden_states_only=False):
            return torch.nn.functional.one_hot((x + 1) % 8, 8).float()

        def project_logits(self, states):
            return states

    def batches(batch, length, split, dataset, device):
        assert (batch, length, split) == (1, 8192, "val")
        yield x, y

    monkeypatch.setattr(prepare, "pretrain_loader", batches)
    prepare.evaluate_base(Decoder(), "dataset", tmp_path, "cpu", 0, 1, 8192)
    probe = load_file(tmp_path / "probe.safetensors")
    ref = torch.nn.functional.pad(probe["logits"], (0, 2))
    metrics = compare(probe["logits"], ref, probe["y"])
    assert metrics["tokens"] == 128 and metrics["top1_agreement"] == 1
    assert metrics["kl_transformers_to_native_nats"] == pytest.approx(0)
    assert compare(probe["logits"], -ref, probe["y"])["top1_agreement"] == 0
    (tmp_path / "Base.done").touch()
    (tmp_path / "settings.json").write_text(json.dumps(dict(round=2, steps=1, tokens_per_update=8192, quick=True)))
    bpt, count, fingerprint = validation_loss(Decoder(), iter([(x, y)]), 1)
    for step in range(2):
        record_validation(tmp_path, "E11", step, 8192 * step, bpt + 2 - step, count, fingerprint, None, None)
    (tmp_path / "E11.done").touch()
    report(tmp_path)
    ElementTree.parse(tmp_path / "validation.svg")
    assert "Base (unpruned)" in (tmp_path / "validation.svg").read_text()
    with (tmp_path / "ranking.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert float(row["base_perplexity"]) == pytest.approx(metrics["native_ppl"])
    assert float(row["final_ppl_ratio_to_base"]) == pytest.approx(2)


def test_round2_teacher_first_then_resume(tmp_path, monkeypatch):
    from nanollm.exp.inkling import ROUND2, run

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    output = tmp_path / "round2"
    args = ["run", "--quick", "--round", "2", "--output", str(output)]
    launches = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: launches.append(command))
    monkeypatch.setattr(run, "report", lambda directory: None)
    monkeypatch.setattr("sys.argv", args + ["--teacher-only"])
    run.main()
    assert len(launches) == 1 and "--teacher-only" in launches[0]
    assert (output / "Base.done").exists() and not (output / "prepare.done").exists()
    assert launches[0][launches[0].index("--eval-tokens") + 1] == "262144"
    monkeypatch.setattr("sys.argv", args)
    run.main()
    assert "--eval-tokens" not in launches[1] and "--round" in launches[1]
    assert [cmd[cmd.index("--inkling-experiment") + 1] for cmd in launches[2:]] == list(ROUND2)


@pytest.mark.parametrize("round_id", [3, 6])
def test_screen_and_export(tmp_path, monkeypatch, round_id):
    from nanollm.exp.inkling import prepare, ROUND3
    from nanollm.exp.inkling.pruning import scores
    from safetensors.torch import load_model

    for method in ROUND3:
        cfg = student_config(method)
        assert cfg.num_experts == 128 and cfg.num_experts_per_tok == 8
        with torch.device("meta"):
            assert InklingModel(cfg).num_scaling_params()["total"] < 3.13e9

    cfg = InklingConfig(vocab_size=19, emb_dim=12, n_heads=4, n_kv_groups=2, head_dim=4,
                        n_layers=6, block_size=2, core_start=2, core_end=4, num_experts=4,
                        moe_intermediate_size=12, sliding_window=4, rel_extent=4)
    teacher = InklingModel(cfg)
    teacher.init_weights()
    teacher.eval()
    importance = []
    for block in teacher.transformer.h:
        importance.extend([scores(block.mlp.down_proj), scores(block.attn.o_proj.weight)])
    target = replace(cfg, emb_dim=8, moe_intermediate_size=8)
    method = "E7" if round_id == 3 else "E25"
    if round_id == 6:
        target = replace(cfg, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=8)
    monkeypatch.setattr(prepare, f"ROUND{round_id}", [method])
    monkeypatch.setattr(prepare, "student_config", lambda method: target)
    x = torch.randint(0, 19, (1, 13))
    monkeypatch.setattr(prepare, "pretrain_loader", lambda *args, **kwargs: iter([(x[:, :-1], x[:, 1:])]))
    prepare.evaluate_base(teacher, "data", tmp_path, "cpu", 0, 1, 8192)
    prepare.screen(teacher, importance, "data", tmp_path, "cpu", 0, 1, 8192, round_id=round_id)
    with (tmp_path / "screen.csv").open() as stream:
        row, = csv.DictReader(stream)
    if round_id == 6:
        assert int(row["top_k"]) == 1 and float(row["estimated_train_flops_per_token"]) > 0
        assert "teacher_kl_nats" in row
    assert row["method"] == method and not (tmp_path / f"{method}.safetensors").exists()
    plan = torch.load(tmp_path / f"{method}.indices.pt", weights_only=True)
    prepare.export_student(teacher, method, plan, tmp_path)
    model = prepare.evaluation_model(target, "cpu")
    load_model(model, str(tmp_path / f"{method}.safetensors"))
    bpt, _, _ = validation_loss(model, iter([(x[:, :-1], x[:, 1:])]), 1)
    assert 2 ** bpt == pytest.approx(float(row["initial_ppl"]))


def test_round3_launch(tmp_path, monkeypatch):
    from nanollm.exp.inkling import run

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    args = ["run", "--quick", "--round", "3", "--output", str(tmp_path / "screen")]
    launches = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: launches.append(command))
    monkeypatch.setattr(run, "report", lambda directory: None)
    monkeypatch.setattr("sys.argv", args + ["--screen-only"])
    run.main()
    assert len(launches) == 1 and "--screen-tokens" in launches[0] and "--eval-tokens" in launches[0]
    monkeypatch.setattr("sys.argv", args + ["--methods", "E13"])
    run.main()
    assert len(launches) == 3 and launches[1][-2:] == ["--export", "E13"]
    assert launches[2][0] == "bash" and "E13" in launches[2]


def test_reconstruction_recovers_correlated_and_unseen_channels():
    from nanollm.exp.inkling.reconstruct import recover, ridge, selector

    x = torch.randn(128, 3)
    y = torch.cat([x, 3 * x[:, :1] - x[:, 1:2]], 1)
    ids = torch.arange(3)
    basis = recover(y, ids)
    assert (x @ basis - y).norm() < 0.12 * (x @ selector(ids, 4) - y).norm()
    prior = selector(ids.repeat(2, 1), 4)
    fitted = ridge(torch.stack([x, x * 0]), torch.stack([y, y * 0]), prior)
    torch.testing.assert_close(fitted[0], basis)
    torch.testing.assert_close(fitted[1], prior[1])


def test_reconstruction_round(tmp_path, monkeypatch):
    from nanollm.exp.inkling import prepare, ROUND4, initialize_student
    from nanollm.exp.inkling.pruning import scores

    torch.manual_seed(42)
    cfg = InklingConfig(vocab_size=29, emb_dim=12, n_heads=4, n_kv_groups=2, head_dim=4,
                        n_layers=6, block_size=2, core_start=2, core_end=4, num_experts=4,
                        moe_intermediate_size=12, sliding_window=4, rel_extent=4)
    teacher = InklingModel(cfg)
    for param in teacher.parameters():
        torch.nn.init.normal_(param, std=0.15)
    teacher.eval().requires_grad_(False)
    importance = []
    for block in teacher.transformer.h:
        importance.extend([scores(block.mlp.down_proj), scores(block.attn.o_proj.weight)])
    target = replace(cfg, emb_dim=8, n_heads=2, n_kv_groups=1, moe_intermediate_size=6)
    monkeypatch.setattr(prepare, "student_config", lambda method: target)
    data = {key: torch.randint(0, 29, (1, 33)) for key in ("train", "val")}

    def loader(b, t, split, dataset, device):
        x = data[split]
        return iter([(x[:, :-1], x[:, 1:])])

    monkeypatch.setattr(prepare, "pretrain_loader", loader)
    prepare.evaluate_base(teacher, "data", tmp_path, "cpu", 0, 1, 8192)
    prepare.screen(teacher, importance, "data", tmp_path, "cpu", 0, 1, 8192, round_id=4)
    with (tmp_path / "screen.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["method"] for r in rows} == set(ROUND4)
    assert len(set(r["initial_ppl"] for r in rows)) == len(rows)
    for row in rows:
        model = prepare.evaluation_model(target, "cpu")
        initialize_student(model, row["method"], tmp_path, None)
        bpt, _, _, metrics = validation_loss(model, loader(1, 32, "val", None, None), 1, teacher=teacher)
        assert 2 ** bpt == pytest.approx(float(row["initial_ppl"]))
        assert metrics["teacher_kl_nats"] == pytest.approx(float(row["teacher_kl_nats"]))
        assert 0 <= metrics["top1_agreement"] <= 1
    _, _, _, same = validation_loss(teacher, loader(1, 32, "val", None, None), 1, teacher=teacher)
    assert same == dict(teacher_kl_nats=0.0, top1_agreement=1.0)


def test_round4_reuses_screen_for_cpt(tmp_path, monkeypatch):
    from nanollm.exp.inkling import run, ROUND4

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    output = tmp_path / "r4"
    args = ["run", "--quick", "--round", "4", "--output", str(output)]
    launches = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: launches.append(command))
    monkeypatch.setattr(run, "report", lambda directory: None)
    monkeypatch.setattr("sys.argv", args + ["--screen-only"])
    run.main()
    assert len(launches) == 1 and launches[0][launches[0].index("--round") + 1] == "4"
    assert "--screen-tokens" in launches[0]
    for method in ROUND4:
        assert student_config(method) == student_config("E7")
        (output / f"{method}.safetensors").touch()
    monkeypatch.setattr("sys.argv", args + ["--methods", "E23"])
    run.main()
    assert len(launches) == 2 and launches[1][0] == "bash" and "E23" in launches[1]


def test_round5_stream_matches_materialized_ablation(tmp_path, monkeypatch):
    from nanollm.exp.inkling import prepare, ROUND5
    from nanollm.exp.inkling.isolation import combinations
    from nanollm.exp.inkling.pruning import scores

    torch.manual_seed(17)
    cfg = InklingConfig(vocab_size=29, emb_dim=12, n_heads=4, n_kv_groups=2, head_dim=4,
                        n_layers=6, block_size=2, core_start=2, core_end=4, num_experts=4,
                        moe_intermediate_size=12, sliding_window=4, rel_extent=4)
    teacher = prepare.evaluation_model(cfg, "cpu")
    for param in teacher.parameters():
        torch.nn.init.normal_(param, std=0.25)
    target = replace(cfg, emb_dim=8, n_heads=2, n_kv_groups=1, moe_intermediate_size=6)
    plan = make_plan(cfg, target, ((scores(b.mlp.down_proj), scores(b.attn.o_proj.weight))
                                   for b in teacher.transformer.h))
    x = torch.randint(0, 29, (1, 17))
    before = teacher(x)
    monkeypatch.setattr(prepare, "student_config", lambda method: target)
    monkeypatch.setattr(prepare, "pretrain_loader", lambda *a, **kw: iter([(x[:, :-1], x[:, 1:])]))
    for method, config, selected in combinations(cfg, target, plan):
        assert (config.emb_dim == target.emb_dim) == ("H" in ROUND5[method])
        assert (config.n_heads == target.n_heads) == ("A" in ROUND5[method])
        assert (config.moe_intermediate_size == target.moe_intermediate_size) == ("M" in ROUND5[method])
        student = prepare.evaluation_model(config, "cpu", stream_experts=True)
        materialized = prepare.evaluation_model(config, "cpu")
        transfer(student, teacher, selected, stream_experts=True)
        transfer(materialized, teacher, selected)
        assert student.num_scaling_params() == materialized.num_scaling_params()
        assert len({b.mlp.down_proj.data_ptr() for b in student.transformer.h}) == 1
        torch.testing.assert_close(student(x), materialized(x))
    torch.testing.assert_close(teacher(x), before)
    prepare.evaluate_base(teacher, "data", tmp_path, "cpu", 0, 1, 8192)
    prepare.screen(teacher, plan, "data", tmp_path, "cpu", 0, 1, 8192, round_id=5)
    with (tmp_path / "effects.csv").open() as stream:
        penalties = list(csv.DictReader(stream))
    with (tmp_path / "screen.csv").open() as stream:
        gaps = {r["method"]: float(r["gap_bpt"]) for r in csv.DictReader(stream)}
    assert set(gaps) == set(ROUND5)
    assert sum(float(r["shapley_bpt"]) for r in penalties) == pytest.approx(gaps["E7"])
    assert float(penalties[0]["added_last_bpt"]) == pytest.approx(gaps["E7"] - gaps["A4"])


def test_round5_reuses_previous_plan(tmp_path, monkeypatch):
    from nanollm.exp.inkling import run

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    launches = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: launches.append(command))
    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setattr("sys.argv", ["run", "--round", "4", "--quick", "--screen-only", "--output", str(old)])
    run.main()
    (old / "E7.indices.pt").touch()
    (old / "validation.sha256").write_text("fingerprint")
    args = ["run", "--round", "5", "--quick", "--plan-from", str(old), "--output", str(new)]
    monkeypatch.setattr("sys.argv", args + ["--screen-only"])
    run.main()
    assert len(launches) == 2 and launches[-1][-2:] == ["--plan-from", str(old)]
    assert (new / "validation.sha256").read_text() == "fingerprint"
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        run.main()


def test_round6_budget_and_routing():
    from nanollm.exp.inkling import ROUND6

    with torch.device("meta"):
        for method in ROUND6:
            cfg = student_config(method)
            counts = InklingModel(cfg).num_scaling_params()
            assert 2.95e9 < counts["total"] < 3.12e9
            if method not in ("E7", "E15"):
                assert cfg.emb_dim == 2304 and 1.38e9 < counts["active"] < 1.70e9
    assert replace(student_config("E25"), num_experts_per_tok=8) == student_config("E26")


def test_round6_launch(tmp_path, monkeypatch):
    from nanollm.exp.inkling import run

    (tmp_path / "model.safetensors").touch()
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    args = ["run", "--round", "6", "--quick", "--output", str(tmp_path / "wide")]
    launches = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: launches.append(command))
    monkeypatch.setattr(run, "report", lambda directory: None)
    monkeypatch.setattr("sys.argv", args + ["--screen-only"])
    run.main()
    assert len(launches) == 1 and "--screen-tokens" in launches[0]
    monkeypatch.setattr("sys.argv", args + ["--methods", "E24", "E26"])
    run.main()
    assert launches[1][-5:] == ["--round", "6", "--export", "E24", "E26"]
    assert len(launches) == 4 and "E24" in launches[2] and "E26" in launches[3]
