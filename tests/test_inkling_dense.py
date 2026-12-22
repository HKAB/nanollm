import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from nanollm.exp.inkling_dense import DenseInkling, DenseMLP, RECIPES
from nanollm.exp.inkling_dense.convert import capture, convert_layer, router_weights, select
from nanollm.exp.inkling_dense import run
from nanollm.inkling_init import inkling_mini_student_config
from nanollm.models.inkling import InklingConfig, InklingModel, InklingMoE


def tiny_teacher():
    cfg = InklingConfig(vocab_size=23, context_length=16, emb_dim=8, head_dim=4, n_heads=2,
                        n_kv_groups=1, n_layers=6, block_size=2, core_start=2, core_end=4,
                        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=4,
                        loop_gate_rank=4, sliding_window=4, rel_extent=4)
    model = InklingModel(cfg)
    torch.manual_seed(45)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.25)
    return model.eval().requires_grad_(False)


def test_dense_layouts():
    cfg = inkling_mini_student_config(dict(n_heads=24, n_kv_groups=8, num_experts=128,
                                           num_experts_per_tok=8, moe_intermediate_size=1152))
    for recipe in RECIPES.values():
        model = DenseInkling(cfg, recipe.experts)
        counts = model.num_scaling_params()
        assert counts["total"] == counts["active"] == 1597671936 + 24 * 3 * 2304 * 1152 * recipe.experts
        assert 2e9 < counts["total"] < 3e9
        assert counts["loop_adjusted_active"] > counts["active"]
        assert model.config.execution_depth == 48
        assert not any(isinstance(m, InklingMoE) for m in model.modules())


def test_routing_diversity_and_dense_projection():
    weights = torch.tensor([[3., 2., 0.], [0., 0., 1.]])
    assert select(weights, 2, True).tolist() == [0, 2]
    teacher = tiny_teacher()
    mlp = teacher.transformer.h[0].mlp
    x = torch.randn(1, 16, 8)
    routes = router_weights(mlp, x[0])
    torch.testing.assert_close(routes.sum(1), torch.full((16,), 2.0))
    outputs = [F.linear(mlp._activate(F.linear(x, gate)), down)
               for gate, down in zip(mlp.gate_up_proj, mlp.down_proj)]
    torch.testing.assert_close(sum(y * routes[:, i:i+1] for i, y in enumerate(outputs)), mlp(x))
    gate_up, down, ids = convert_layer(mlp, [(x[0], mlp(x)[0])], RECIPES["D1"])
    dense = DenseMLP(teacher.config, 16)
    dense.load_state_dict({"gate_up_proj.weight": gate_up, "down_proj.weight": down})
    expected = sum(outputs[i] * routes[:, i].sum() / (routes[:, i] > 0).sum().clamp_min(1) for i in ids)
    torch.testing.assert_close(dense(x), expected)


def test_dense_screen_and_training(tmp_path, monkeypatch):
    teacher = tiny_teacher()
    for i in range(16):
        rows = [[(i + j) % 23 for j in range(17)] for _ in range(10)]
        pq.write_table(pa.table({"input_ids": rows}), tmp_path / f"{i}.parquet")
    train = run.batches(tmp_path, "train", 16, "cpu")
    traces = capture(teacher, train, 2)
    assert [len(t) for t in traces] == [2, 2, 6, 6, 2, 2]
    original = run.batches
    monkeypatch.setattr(run, "batches", lambda root, split, length, device, skip=0:
                        original(root, split, length, "cpu", skip))
    monkeypatch.setattr(run, "load_teacher", lambda *a: teacher)
    args = SimpleNamespace(output=tmp_path, snapshot=tmp_path, dataset=tmp_path, length=16,
                           steps=2, eval_steps=1, calibration_steps=2, warmup=1, compile=False, lr=5e-5, e25=None)
    run.prepare(args, RECIPES)
    sparse_cfg = replace(teacher.config, n_heads=1, num_experts=4, num_experts_per_tok=1)
    sparse = InklingModel(sparse_cfg)
    sparse.init_weights()
    args.e25 = tmp_path / "E25.safetensors"
    run.save_weights(sparse.state_dict(), args.e25)
    monkeypatch.setattr(run, "student_config", lambda method, length: sparse_cfg)
    results = []
    for method in run.METHODS:
        student = run.load_student(tmp_path, method, 16, args.e25, "cpu")
        backbone = sparse if method in ("D6", "E25") else teacher
        for name, tensor in backbone.state_dict().items():
            if ".mlp." not in name:
                torch.testing.assert_close(student.state_dict()[name], tensor)
        if method == "D6":
            d3 = run.load_student(tmp_path, "D3", 16, None, "cpu")
            for name, tensor in d3.state_dict().items():
                if ".mlp." in name:
                    torch.testing.assert_close(student.state_dict()[name], tensor)
        result = run.benchmark(args, method, "cpu")
        assert result["tok_per_sec"] > 0 and result["train_tokens"] == 32
        assert result["initial_ppl"] > 1 and result["final_ppl"] > 1
        results.append(result)
        (tmp_path / f"{method}-2.json").write_text(json.dumps(result))
    assert len({r["train_sha256"] for r in results}) == 1
    run.report(tmp_path, run.METHODS, 2)
    with (tmp_path / "ranking.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7 and any(row["pareto"] == "True" for row in rows)
    assert float(rows[0]["final_ppl"]) == pytest.approx(min(r["final_ppl"] for r in results))


def test_single_gpu_launcher(tmp_path, monkeypatch):
    import sys

    out = tmp_path / "results"
    e25 = tmp_path / "E25.safetensors"
    e25.touch()
    monkeypatch.setenv("INKLING_INIT_WEIGHTS", str(e25))
    monkeypatch.setenv("INKLING_TEACHER_PATH", str(tmp_path))
    monkeypatch.setenv("DATASET_ROOT", str(tmp_path))
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run, "COMPUTE_DTYPE", torch.bfloat16)
    monkeypatch.setattr(sys, "argv", ["run", "--output", str(out), "--methods", "D3", "D6", "E25"])
    commands = []

    def launch(command, check):
        assert check and command[1:3] == ["-m", "nanollm.exp.inkling_dense.run"]
        commands.append(command[-2:])
        if command[-2] == "--prepare":
            (out / "D3.safetensors").touch()
        else:
            method = command[-1]
            row = dict(method=method, initial_ppl=50, final_ppl=25, tok_per_sec=100, train_sha256="same")
            (out / f"{method}-30.json").write_text(json.dumps(row))

    monkeypatch.setattr(run.subprocess, "run", launch)
    run.main()
    run.main()
    assert commands == [["--prepare", "D3"], ["--worker", "D3"], ["--worker", "D6"], ["--worker", "E25"]]
    assert (out / "ranking.csv").exists()
