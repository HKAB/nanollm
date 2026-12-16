from dataclasses import asdict

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel

from nanollm.checkpoint_manager import build_model, save_checkpoint
from nanollm.models.inkling import InklingConfig, InklingModel, InklingMoE
from nanollm.tokenizers.inkling_tokenizer import InklingTokenizer


def tiny_config():
    return InklingConfig(
        vocab_size=19, context_length=16, emb_dim=8, n_heads=2, n_kv_groups=1,
        head_dim=4, n_layers=6, block_size=2, core_start=2, core_end=4,
        sliding_window=2, rel_extent=4, num_experts=4, moe_intermediate_size=12,
        loop_gate_rank=4,
    )


def test_preset_counts():
    with torch.device("meta"):
        model = InklingModel(InklingConfig())
    counts = model.num_scaling_params()
    assert counts == dict(total=2594398208, active=568549376, loop_adjusted_active=727377920)
    assert model.config.execution_depth == 32


def test_routing_uses_only_selected_experts():
    cfg = tiny_config()
    layer = InklingMoE(cfg)
    with torch.no_grad():
        layer.gate.weight.zero_()
        layer.expert_bias.copy_(torch.tensor([0.2, -0.2, 0.1, -0.1]))
        layer.gate_up_proj.normal_()
        layer.down_proj.normal_()
    x = torch.randn(1, 4, cfg.emb_dim, requires_grad=True)
    layer(x).sum().backward()
    assert layer.down_proj.grad[[0, 2]].abs().sum() > 0
    assert layer.down_proj.grad[[1, 3]].count_nonzero() == 0


def test_training_visits_and_optimizer_coverage():
    torch.manual_seed(42)
    cfg = tiny_config()
    model = InklingModel(cfg)
    model.init_weights()
    visits = [0] * cfg.n_layers

    def count(index):
        def hook(module, args):
            visits[index] += 1
        return hook

    handles = [block.register_forward_pre_hook(count(i)) for i, block in enumerate(model.transformer.h)]
    tokens = torch.tensor([[1, 2, 3, 4]])
    model.enable_gradient_checkpointing()
    loss = model(tokens[:, :-1], tokens[:, 1:])
    assert visits == [1, 1, 3, 3, 1, 1]
    for handle in handles:
        handle.remove()
    loss.backward()
    core = model.transformer.h[cfg.core_start]
    assert core.message_gates[0].message.weight.grad.abs().sum() > 0
    assert core.mlp.gate_up_proj.grad.abs().sum() > 0
    optimizer = model.setup_optimizer(use_muon=False)
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
        id(p) for p in model.parameters()
    }


def test_packed_boundaries_and_native_reload(tmp_path):
    torch.manual_seed(42)
    cfg = tiny_config()
    model = InklingModel(cfg).eval()
    model.init_weights()
    vocab = {str(i): i for i in range(16)}
    vocab.update({"<|begin_of_text|>": 16, "<|content_model_end_sampling|>": 17, "<|endoftext|>": 18})
    tokenizer = InklingTokenizer(HFTokenizer(WordLevel(vocab)))
    save_checkpoint(tmp_path, 0, model.state_dict(), None, {"model_config": asdict(cfg)}, tokenizer)
    restored, restored_tokenizer, _ = build_model(tmp_path, 0, torch.device("cpu"), "eval")
    assert restored_tokenizer.get_bos_token_id() == 16
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        expected = torch.cat((model(tokens[:, :3]), model(tokens[:, 3:])), dim=1)
        actual = restored(tokens, cu_seqlens=torch.tensor([0, 3, 5]))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_dispatch_matches_reference(device):
    from copy import deepcopy

    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("requires Hopper-or-newer CUDA and PyTorch grouped GEMM")

    def grouped_reference(inputs, weights, *, offs):
        # Exercise the real permutation and merge on CPU with ordinary matmuls.
        boundaries = [0, *offs.tolist()]
        return torch.cat([
            inputs[start:end] @ weight
            for start, end, weight in zip(boundaries[:-1], boundaries[1:], weights)
        ])

    torch.manual_seed(42)
    cfg = tiny_config()
    cfg.moe_intermediate_size = 16
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    eager = InklingMoE(cfg).to(device=device)
    with torch.no_grad():
        eager.gate_up_proj.normal_(std=0.2)
        eager.down_proj.normal_(std=0.2)
        # Ensure the packed route list includes an empty group.
        eager.expert_bias[1] = -2
    grouped = deepcopy(eager)
    grouped.grouped_mm = torch._grouped_mm if device == "cuda" else grouped_reference
    inputs = torch.randn(2, 5, cfg.emb_dim, device=device, dtype=dtype, requires_grad=True)
    grouped_inputs = inputs.detach().clone().requires_grad_()
    expected = eager(inputs)
    actual = grouped(grouped_inputs)
    tolerance = dict(atol=3e-3, rtol=2e-2) if device == "cuda" else dict(atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual, expected, **tolerance)
    expected.float().square().sum().backward()
    actual.float().square().sum().backward()
    torch.testing.assert_close(grouped_inputs.grad, inputs.grad, **tolerance)
    for expected_param, actual_param in zip(eager.parameters(), grouped.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, **tolerance)


def test_mini_teacher_preset_counts():
    from nanollm.inkling_init import inkling_mini_student_config

    with torch.device("meta"):
        model = InklingModel(inkling_mini_student_config({}))
    assert model.config.execution_depth == 48
    assert model.num_scaling_params() == {
        "total": 2976761856, "active": 1384237056, "loop_adjusted_active": 1846602240,
    }


def test_mini_teacher_slice_initializes_all_weights(tmp_path):
    import json

    from safetensors.torch import save_file

    from nanollm.inkling_init import load_inkling_snapshot

    cfg = tiny_config()
    model = InklingModel(cfg)
    teacher_width = 16
    tensors = {}

    def add(key, shape):
        tensors[key] = torch.ones(shape)

    add("embed.weight", (cfg.vocab_size, teacher_width))
    add("unembed.weight", (cfg.vocab_size, teacher_width))
    for key in ("embed_norm.weight", "norm.weight", "attn_res.output_query"):
        add(key, (teacher_width,))
    for key in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        add(key, (2 * (cfg.core_end - cfg.core_start), teacher_width))

    for idx, layer in enumerate(model.transformer.h):
        root = f"layers.{idx}."
        for name, attr in (
            ("wq_du", "q_proj"), ("wk_dv", "k_proj"), ("wv_dv", "v_proj"),
            ("wo_ud", "o_proj"), ("gate_attn", "output_gate"), ("wr_du", "rel_proj"),
            ("attn_sink_proj", "sink_proj"),
        ):
            add(root + f"attn.{name}.weight", getattr(layer.attn, attr).weight.shape)
        for name, attr in (("q_l2_clip.scale", "q_scale"), ("rel_l2_clip.scale", "rel_scale"),
                           ("rel_logits_proj.proj", "rel_basis")):
            add(root + "attn." + name, getattr(layer.attn, attr).shape)
        for name, conv in (("attn_sconv", layer.attn_conv), ("mlp_sconv", layer.mlp_conv),
                           ("attn.k_sconv", layer.attn.k_conv), ("attn.v_sconv", layer.attn.v_conv)):
            channels, kernel = conv.weight.shape
            if conv.dynamic is None:
                add(root + name + ".weight", (channels, 1, kernel))
            else:
                add(root + name + ".static_w", (kernel, channels))
                add(root + name + ".weight_proj", conv.dynamic.weight.shape)
        for name in ("attn_norm", "q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"):
            add(root + name + ".weight", (teacher_width,))
        if idx:
            add(f"attn_res.attn_queries.{idx - 1}", (len(layer.attn_norms), teacher_width))
        add(f"attn_res.mlp_queries.{idx}", (teacher_width,))
        if cfg.core_start <= idx < cfg.core_end:
            for controller in ("attn", "k", "v", "mlp"):
                key = root + f"controllers.{controller}."
                down = torch.arange(2 * teacher_width).repeat(cfg.loop_gate_rank, 1).float()
                tensors[key + "down_weight"] = down
                for name in ("forget_weight", "gain_weight"):
                    add(key + name, (teacher_width, cfg.loop_gate_rank))

        add(root + "mlp.gate.weight", (cfg.num_experts, teacher_width))
        add(root + "mlp.gate.bias", (cfg.num_experts,))
        for name, rows in (("w13", 2 * cfg.moe_intermediate_size), ("w2", teacher_width)):
            key = root + f"mlp.experts.{name}_weight"
            if idx % 2:
                tensors[key] = torch.full((cfg.num_experts, rows, 32), 2.).to(torch.float8_e4m3fn)
                tensors[key + "_scale"] = torch.full((cfg.num_experts, rows, 1), 127, dtype=torch.uint8)
            else:
                packed = torch.full((cfg.num_experts, rows, 8), 0x22, dtype=torch.uint8)
                if name == "w13":
                    packed[:, 1::2] = 0x44
                tensors[key] = packed
                tensors[key + "_scale"] = torch.ones(cfg.num_experts, rows, 1).to(torch.float8_e4m3fn)
                add(key + "_amax", (cfg.num_experts,))
                add(key + "_outer_scale_denominator", (1,))

    tensors = {"model.llm." + key: value for key, value in tensors.items()}
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "model.safetensors")
    }))
    teacher = dict(hidden_size=teacher_width, num_hidden_layers=cfg.n_layers,
                   n_layers_per_attn_res_block=cfg.block_size, head_dim=cfg.head_dim,
                   unpadded_vocab_size=cfg.vocab_size, sconv_kernel_size=cfg.conv_kernel_size,
                   d_rel=cfg.d_rel, n_routed_experts=cfg.num_experts, num_attention_heads=cfg.n_heads,
                   num_key_value_heads=cfg.n_kv_groups, intermediate_size=cfg.moe_intermediate_size,
                   sliding_window_size=cfg.sliding_window, rel_extent=cfg.rel_extent,
                   loop_config=dict(core_start=cfg.core_start, core_end=cfg.core_end,
                                    num_passes=cfg.num_passes, gate_rank=cfg.loop_gate_rank))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": teacher}))
    with torch.no_grad():
        for tensor in model.state_dict().values():
            tensor.fill_(float("nan"))
    load_inkling_snapshot(model, tmp_path)
    assert all(t.isfinite().all() for t in model.state_dict().values())
    layer = model.transformer.h[0].mlp
    assert (layer.gate_up_proj[:, :cfg.moe_intermediate_size] == 1).all()
    assert (layer.gate_up_proj[:, cfg.moe_intermediate_size:] == 2).all()
    assert (model.transformer.h[1].mlp.down_proj == 2).all()
    gate = model.transformer.h[cfg.core_start].message_gates[0]
    assert gate.down.weight[0, cfg.emb_dim] == teacher_width


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sdpa_attention_and_gradients(local, packed, device):
    from nanollm.models.inkling import InklingAttention

    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("requires BF16 CUDA")
    torch.manual_seed(7)
    cfg = tiny_config()
    cfg.head_dim = 64
    attention = InklingAttention(cfg, local)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    inputs = [
        torch.randn(2, cfg.n_heads, 13, width, device=device, dtype=dtype, requires_grad=True)
        for width in (cfg.head_dim, cfg.head_dim, cfg.head_dim, cfg.rel_extent, 1)
    ]
    segments = torch.arange(26, device=device).reshape(2, 13) // 5 if packed else None
    expected = attention._attend(*inputs, segments)
    actual = attention._attend_sdpa(*inputs, segments)
    upstream = torch.randn_like(expected)
    tolerance = dict(atol=0.04, rtol=0.04) if device == "cuda" else dict(atol=4e-6, rtol=2e-5)
    torch.testing.assert_close(actual, expected, **tolerance)
    for grad, ref in zip(torch.autograd.grad(actual, inputs, upstream),
                         torch.autograd.grad(expected, inputs, upstream)):
        torch.testing.assert_close(grad, ref, **tolerance)


def test_e25_initialization_matches_sweep(tmp_path, monkeypatch):
    import json
    from dataclasses import replace

    from safetensors.torch import save_file
    from nanollm import inkling_init, inkling_pruning
    from nanollm.exp.inkling import student_config
    from nanollm.exp.inkling.prepare import candidates

    assert inkling_init.inkling_mini_student_config({"context_length": 8192}) == student_config("E25")
    torch.manual_seed(25)
    cfg = replace(tiny_config(), n_heads=4, n_kv_groups=2)
    reduced = replace(cfg, n_heads=2, n_kv_groups=1, num_experts=2, num_experts_per_tok=1,
                      moe_intermediate_size=6)
    teacher = inkling_init.evaluation_model(cfg, "cpu")
    for param in teacher.parameters():
        torch.nn.init.normal_(param, std=0.2)
    source = dict(hidden_size=cfg.emb_dim, num_hidden_layers=cfg.n_layers,
                  n_layers_per_attn_res_block=cfg.block_size, head_dim=cfg.head_dim,
                  unpadded_vocab_size=cfg.vocab_size, sconv_kernel_size=cfg.conv_kernel_size,
                  d_rel=cfg.d_rel, n_routed_experts=cfg.num_experts, num_attention_heads=cfg.n_heads,
                  num_key_value_heads=cfg.n_kv_groups, intermediate_size=cfg.moe_intermediate_size,
                  sliding_window_size=cfg.sliding_window, rel_extent=cfg.rel_extent,
                  loop_config=dict(core_start=cfg.core_start, core_end=cfg.core_end,
                                   num_passes=cfg.num_passes, gate_rank=cfg.loop_gate_rank))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": source}))
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))
    scores, _ = inkling_pruning.calibrate(teacher, iter([(tokens, tokens)]), 1)
    monkeypatch.setattr("nanollm.exp.inkling.prepare.ROUND6", ["E25"])
    monkeypatch.setattr("nanollm.exp.inkling.prepare.student_config", lambda method: reduced)
    _, expected, _ = next(candidates(teacher, scores, tmp_path, "cpu", 6))
    monkeypatch.setattr(inkling_init, "load_teacher", lambda *args: teacher)
    monkeypatch.setattr(inkling_pruning, "calibration_batches",
                        lambda dataset, device, length, rank: iter([(tokens, tokens)]))
    calibrate = inkling_pruning.calibrate

    def short_calibration(model, batches, steps):
        assert steps == 64
        return calibrate(model, batches, 1)

    monkeypatch.setattr(inkling_pruning, "calibrate", short_calibration)
    weights = tmp_path / "E25.safetensors"
    save_file(expected.state_dict(), weights)
    for path in (None, weights):
        with torch.device("meta"):
            student = InklingModel(reduced)
        inkling_init.initialize_from_inkling_mini(student, tmp_path, dataset_root=tmp_path,
                                                 device="cpu", weights=path)
        torch.testing.assert_close(student.state_dict(), expected.state_dict())
        assert all(p.requires_grad for p in student.parameters())
        student(tokens, tokens).backward()
        assert student.transformer.h[0].mlp.down_proj.grad is not None
        monkeypatch.setattr(inkling_init, "load_teacher", lambda *args: pytest.fail("unexpected recalibration"))
