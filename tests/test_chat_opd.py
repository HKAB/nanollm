from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nanollm.opd.reverse_kl import linear_reverse_kl
from scripts.chat_opd import collate_rollouts, completion_logprobs, importance_sampling


def test_importance_sampling_differentiates_only_current_policy():
    current = torch.tensor([-2.0, -2.0], requires_grad=True)
    sampled = torch.tensor([-2.0, -3.0], requires_grad=True)
    teacher = torch.tensor([-1.0, -4.0], requires_grad=True)
    losses, ratios = importance_sampling(current, sampled, teacher - sampled)

    torch.testing.assert_close(ratios, torch.tensor([0.0, 1.0]).exp())
    torch.testing.assert_close(losses, torch.tensor([-1.0, 1.0]) * ratios.detach())
    losses.sum().backward()
    torch.testing.assert_close(current.grad, losses.detach())
    assert sampled.grad is None
    assert teacher.grad is None


def test_opd_scores_generated_tokens_at_shifted_positions():
    outputs = [
        SimpleNamespace(prompt_token_ids=[1, 2], output_token_ids=[3, 4],
                        token_logprobs=torch.tensor([-0.2, -0.3])),
        SimpleNamespace(prompt_token_ids=[1], output_token_ids=[4],
                        token_logprobs=torch.tensor([-0.4])),
    ]
    inputs, targets, sampled = collate_rollouts(outputs, pad_id=0, device="cpu")
    assert inputs.tolist() == [[1, 2, 3], [1, 0, 0]]
    assert targets.tolist() == [[-1, 3, 4], [4, -1, -1]]
    mask = targets >= 0
    torch.testing.assert_close(sampled[mask], torch.tensor([-0.2, -0.3, -0.4]))

    logits = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
    full_logprobs = logits.log_softmax(-1)
    expected = full_logprobs[[0, 0, 1], [1, 2, 0], [3, 4, 4]]
    torch.testing.assert_close(completion_logprobs(logits, targets, mask), expected)

    for output in outputs:
        output.token_logprobs = None
    exact_inputs, exact_targets, sampled = collate_rollouts(outputs, pad_id=0, device="cpu")
    torch.testing.assert_close(exact_inputs, inputs)
    torch.testing.assert_close(exact_targets, targets)
    assert sampled is None


@pytest.mark.parametrize("backend,device", [
    ("torch", "cpu"),
    pytest.param("triton", "cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.cuda is None, reason="requires NVIDIA CUDA",
    )),
])
@pytest.mark.parametrize("teacher_vocab,softcap", [(11, 0.0), (14, 2.0), (23, 0.0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_reverse_kl_matches_dense_values_and_student_gradients(backend, device, teacher_vocab, softcap, dtype):
    if backend == "triton":
        pytest.importorskip("triton")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            pytest.skip("requires CUDA bfloat16")
    rng = torch.Generator(device=device).manual_seed(21)
    student = torch.randn(7, 5, generator=rng, device=device).to(dtype).requires_grad_()
    student_weight = torch.randn(11, 5, generator=rng, device=device, requires_grad=True)
    teacher = torch.randn(7, 3, generator=rng, device=device, requires_grad=True)
    teacher_weight = torch.randn(teacher_vocab, 3, generator=rng, device=device, requires_grad=True)
    teacher_bias = torch.randn(teacher_vocab, generator=rng, device=device, requires_grad=True)
    upstream = torch.randn(7, generator=rng, device=device)

    actual = linear_reverse_kl(
        student, student_weight, teacher, teacher_weight, teacher_bias=teacher_bias,
        student_softcap=softcap, teacher_softcap=softcap, token_tile=3, vocab_tile=8, backend=backend,
    )
    s_logits = F.linear(student, student_weight.to(dtype))
    t_logits = F.linear(teacher, teacher_weight, teacher_bias)
    if softcap:
        s_logits = (s_logits / softcap).tanh() * softcap
        t_logits = (t_logits / softcap).tanh() * softcap
    log_s = s_logits.float().log_softmax(-1)
    log_t = t_logits.log_softmax(-1)[:, :student_weight.shape[0]]
    expected = (log_s.exp() * (log_s - log_t)).sum(-1)

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    expected_grads = torch.autograd.grad(expected, (student, student_weight), upstream)
    actual.backward(upstream)
    atol, rtol = (2e-5, 2e-5) if dtype == torch.float32 else (5e-3, 2e-2)
    torch.testing.assert_close(student.grad, expected_grads[0], atol=atol, rtol=rtol)
    torch.testing.assert_close(student_weight.grad, expected_grads[1], atol=atol, rtol=rtol)
    assert all(tensor.grad is None for tensor in (teacher, teacher_weight, teacher_bias))
