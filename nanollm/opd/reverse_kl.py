"""Exact reverse KL for two linear LM heads with bounded logit workspace."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

TOKEN_TILE = 256
VOCAB_TILE = 16_384


def resolve_reverse_kl_backend(backend, device):
    if backend == "torch":
        return backend
    if device.type == "cuda" and torch.version.cuda is not None:
        try:
            from nanollm.opd import reverse_kl_triton
        except ImportError:
            if backend == "triton":
                raise
        else:
            return "triton"
    if backend == "triton":
        raise ValueError("The Triton reverse KL backend requires NVIDIA CUDA")
    return "torch"


def _project(hidden, weight, bias, softcap):
    bias = None if bias is None else bias.to(hidden.dtype)
    logits = F.linear(hidden, weight, bias)
    if softcap > 0:
        tanh = torch.tanh(logits / softcap)
        return tanh * softcap, tanh
    return logits, None


def _update_stats(student, teacher, student_lse, teacher_lse, mean_delta):
    student, teacher = student.float(), teacher.float()
    tile_max = student.amax(dim=1)
    weights = (student - tile_max[:, None]).exp()
    tile_sum = weights.sum(dim=1)
    tile_lse = tile_max + tile_sum.log()
    tile_mean = (weights * (student - teacher)).sum(dim=1) / tile_sum
    # Blend means by their relative probability mass without rounding two log normalizers.
    blend = (tile_lse - student_lse).sigmoid()
    mean_delta.lerp_(tile_mean, blend)
    student_lse.copy_(torch.logaddexp(student_lse, tile_lse))
    teacher_lse.copy_(torch.logaddexp(teacher_lse, teacher.logsumexp(dim=1)))


def _gradient(student, teacher, student_lse, mean_delta, grad_output):
    student, teacher = student.float(), teacher.float()
    return ((student - student_lse[:, None]).exp()
            * (student - teacher - mean_delta[:, None]) * grad_output[:, None])


def _accumulate_mm(accumulator, left, right):
    if left.dtype == torch.float32:
        accumulator.addmm_(left, right)
    elif left.is_cuda and torch.version.cuda is not None:
        accumulator.add_(torch.mm(left, right, out_dtype=torch.float32))
    else:
        accumulator.addmm_(left.float(), right.float())


class _LinearReverseKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, student_weight, teacher, teacher_weight, teacher_bias,
                student_softcap, teacher_softcap, token_tile, vocab_tile, backend):
        update_stats = _update_stats
        if backend == "triton":
            from nanollm.opd.reverse_kl_triton import update_stats

        tokens, vocab = student.shape[0], student_weight.shape[0]
        student_lse = student.new_full((tokens,), -torch.inf, dtype=torch.float32)
        teacher_lse = torch.full_like(student_lse, -torch.inf)
        mean_delta = torch.zeros_like(student_lse)

        # Visit a vocabulary slice at a time so its cast weight can be reused across token tiles.
        for start in range(0, teacher_weight.shape[0], vocab_tile):
            stop = start + vocab_tile
            s_weight = student_weight[start:stop].to(student.dtype)
            t_weight = teacher_weight[start:stop].to(teacher.dtype)
            t_bias = None if teacher_bias is None else teacher_bias[start:stop]
            shared = s_weight.shape[0]
            for row in range(0, tokens, token_tile):
                rows = slice(row, row + token_tile)
                t_logits, _ = _project(teacher[rows], t_weight, t_bias, teacher_softcap)
                if shared:
                    s_logits, _ = _project(student[rows], s_weight, None, student_softcap)
                    update_stats(s_logits, t_logits[:, :shared],
                                 student_lse[rows], teacher_lse[rows], mean_delta[rows])
                    del s_logits
                if shared < t_weight.shape[0]:
                    # Teacher-only IDs contribute to its normalizer with zero student mass.
                    extra_lse = t_logits[:, shared:].float().logsumexp(dim=1)
                    teacher_lse[rows] = torch.logaddexp(teacher_lse[rows], extra_lse)
                del t_logits

        ctx.save_for_backward(student, student_weight, teacher, teacher_weight, teacher_bias,
                              student_lse, mean_delta)
        ctx.options = student_softcap, teacher_softcap, token_tile, vocab_tile, backend
        return mean_delta + (teacher_lse - student_lse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        student, student_weight, teacher, teacher_weight, teacher_bias, student_lse, mean_delta = ctx.saved_tensors
        student_softcap, teacher_softcap, token_tile, vocab_tile, backend = ctx.options
        gradient = _gradient
        if backend == "triton":
            from nanollm.opd.reverse_kl_triton import gradient

        grad_output = grad_output.contiguous()
        grad_student = torch.zeros_like(student, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        grad_weight = torch.empty_like(student_weight) if ctx.needs_input_grad[1] else None
        for start in range(0, student_weight.shape[0], vocab_tile):
            cols = slice(start, min(start + vocab_tile, student_weight.shape[0]))
            teacher_cols = slice(start, start + vocab_tile)
            s_weight = student_weight[cols].to(student.dtype)
            t_weight = teacher_weight[teacher_cols].to(teacher.dtype)
            t_bias = None if teacher_bias is None else teacher_bias[teacher_cols]
            weight_acc = torch.zeros_like(s_weight, dtype=torch.float32) if grad_weight is not None else None
            for row in range(0, student.shape[0], token_tile):
                rows = slice(row, row + token_tile)
                s_logits, tanh = _project(student[rows], s_weight, None, student_softcap)
                t_logits, _ = _project(teacher[rows], t_weight, t_bias, teacher_softcap)
                d_logits = gradient(s_logits, t_logits[:, :s_weight.shape[0]],
                                    student_lse[rows], mean_delta[rows], grad_output[rows])
                del s_logits, t_logits

                d_logits = d_logits.to(student.dtype)
                if tanh is not None:
                    # Match the two scalar operations around the native head's tanh.
                    d_logits = ((d_logits * student_softcap).float() * (1 - tanh.float().square()))
                    d_logits = d_logits.to(student.dtype) / student_softcap
                if grad_student is not None:
                    _accumulate_mm(grad_student[rows], d_logits, s_weight)
                if weight_acc is not None:
                    _accumulate_mm(weight_acc, d_logits.T, student[rows])
            if grad_weight is not None:
                grad_weight[cols].copy_(weight_acc.to(student.dtype))

        if grad_student is not None:
            grad_student = grad_student.to(student.dtype)
        return grad_student, grad_weight, None, None, None, None, None, None, None, None


def linear_reverse_kl(student, student_weight, teacher, teacher_weight, *, teacher_bias=None,
                      student_softcap=0.0, teacher_softcap=0.0, token_tile=TOKEN_TILE,
                      vocab_tile=VOCAB_TILE, backend="torch"):
    """Return one KL(student || teacher) per token, with a frozen teacher.

    Both heads must assign the same IDs to the shared vocabulary. A wider
    teacher head is normalized over all of its IDs. Only the student hidden
    states and weight receive gradients.
    """
    if student.shape[0] != teacher.shape[0] or not 0 < student_weight.shape[0] <= teacher_weight.shape[0]:
        raise ValueError("Reverse KL requires paired tokens and a teacher covering the student vocabulary")
    if token_tile < 1 or not 1 <= vocab_tile <= VOCAB_TILE:
        raise ValueError(f"Expected positive token tiles and vocabulary tiles of 1 to {VOCAB_TILE} IDs")
    if backend not in {"torch", "triton"}:
        raise ValueError("Reverse KL backend must be resolved to torch or triton")
    return _LinearReverseKL.apply(
        student, student_weight, teacher.detach(), teacher_weight.detach(),
        None if teacher_bias is None else teacher_bias.detach(),
        student_softcap, teacher_softcap, token_tile, vocab_tile, backend,
    )
