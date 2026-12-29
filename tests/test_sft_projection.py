"""Masked projection tests independent of GPU availability, plus actual Liger on CUDA."""

import pytest
import torch
from torch.nn import functional as F

from nanollm.models.qwen import HAS_LIGER_KERNEL, Qwen3_5Model, Qwen3_5ModelConfig
from nanollm.sft_benchmark import check_projection


def make_model(device="cpu"):
    torch.manual_seed(11)
    model = Qwen3_5Model(
        Qwen3_5ModelConfig(
            vocab_size=256,
            context_length=64,
            emb_dim=64,
            n_heads=2,
            n_layers=2,
            hidden_dim=128,
            head_dim=32,
            n_kv_groups=1,
            partial_rotary_factor=0.5,
            layer_types=["full_attention"] * 2,
        )
    ).to(device)
    model.init_weights()
    if device == "cuda":
        model.set_linear_cross_entropy_backend("liger")
    else:
        # Exercise identical gather/scatter logic with PyTorch's reference CE.
        model.linear_cross_entropy_backend = "liger"
        model.liger_linear_cross_entropy = {r: Reference(r) for r in ("sum", "none", "mean")}
    return model


class Reference:
    def __init__(self, reduction):
        self.reduction = reduction
        self.rows = []

    def __call__(self, weight, x, y):
        self.rows.append(len(y))
        # The installed Liger kernel stores loss_1d in FP32 even for BF16 inputs.
        return F.cross_entropy(F.linear(x, weight).float(), y, ignore_index=-1, reduction=self.reduction)


def packed(device="cpu"):
    x = torch.randint(0, 256, (2, 16), device=device)
    y = x.roll(-1, 1)
    y[:, [0, 1, 2, 4, 5, 6, 10, 15]] = -1
    y[1, 3:10] = -1
    cu = torch.tensor([0, 6, 16, 32], device=device, dtype=torch.int32)
    pos = torch.tensor([list(range(6)) + list(range(10)), list(range(16))], device=device)
    return x, y, cu, pos


@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
@pytest.mark.parametrize("labels", ["mixed", "one", "full", "empty"])
def test_loss_and_gradients(labels, reduction):
    model = make_model()
    x, y, cu, pos = packed()
    if labels == "full":
        y = x
    if labels in ("one", "empty"):
        y.fill_(-1)
        if labels == "one":
            y[0, 3] = 0
    results = []
    for flag in [False, True]:
        model.zero_grad(set_to_none=True)
        model.assistant_only_lm_head = flag
        loss = model(x, y, cu_seqlens=cu, position_ids=pos, loss_reduction=reduction)
        if reduction == "none":
            assert loss.shape == (y.numel(),)
            assert not loss[y.flatten() == -1].any()
            (loss * torch.linspace(0.1, 1, len(loss))).sum().backward()
        else:
            loss.backward()
        results.append((loss.detach(), {k: p.grad for k, p in model.named_parameters()}))
    torch.testing.assert_close(results[0][0], results[1][0], equal_nan=True)
    for name, grad in results[0][1].items():
        assert grad is not None, name
        torch.testing.assert_close(grad, results[1][1][name], atol=2e-5, rtol=2e-5)
    if labels in ("one", "mixed"):
        assert model.liger_linear_cross_entropy[reduction].rows == [y.numel(), int((y != -1).sum())]


def test_projection_parity_check_and_inference():
    model = make_model().eval()
    batch = packed()
    before = model(batch[0])
    check_projection(model, [batch], print)
    assert not model.assistant_only_lm_head and not model.training
    assert all(p.grad is None for p in model.parameters())
    model.assistant_only_lm_head = True
    torch.testing.assert_close(before, model(batch[0]))


@pytest.mark.skipif(not (HAS_LIGER_KERNEL and torch.cuda.is_available()), reason="requires CUDA and Liger")
def test_cuda_liger():
    model = make_model("cuda")
    model.enable_gradient_checkpointing()
    batch = packed("cuda")
    check_projection(model, [batch], print)
    x, y, cu, pos = batch
    with torch.no_grad():
        ref = model(x, y, cu_seqlens=cu, position_ids=pos, loss_reduction="none")
        model.assistant_only_lm_head = True
        actual = model(x, y, cu_seqlens=cu, position_ids=pos, loss_reduction="none")
        torch.testing.assert_close(ref, actual, atol=0.01, rtol=0.005)
