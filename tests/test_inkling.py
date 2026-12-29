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
