"""Triton reductions and logit gradients for tiled linear reverse KL."""

import torch
import triton
import triton.language as tl


@triton.jit
def _logaddexp(a, b):
    maximum = tl.maximum(a, b)
    return maximum + tl.log(tl.exp(a - maximum) + tl.exp(b - maximum))


@triton.jit
def _update_stats_kernel(
    Student, Teacher, StudentLSE, TeacherLSE, MeanDelta,
    width: tl.constexpr, teacher_stride: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < width
    student = tl.load(Student + row * width + col, valid, other=-float("inf")).to(tl.float32)
    teacher = tl.load(Teacher + row * teacher_stride + col, valid, other=-float("inf")).to(tl.float32)
    student_max = tl.max(student, 0)
    teacher_max = tl.max(teacher, 0)
    weights = tl.exp(student - student_max)
    student_sum = tl.sum(weights, 0)
    tile_student_lse = student_max + tl.log(student_sum)
    tile_teacher_lse = teacher_max + tl.log(tl.sum(tl.exp(teacher - teacher_max), 0))
    delta = tl.where(valid, student - tl.where(valid, teacher, 0.0), 0.0)
    tile_mean = tl.sum(weights * delta, 0) / student_sum

    prev_student_lse = tl.load(StudentLSE + row)
    prev_teacher_lse = tl.load(TeacherLSE + row)
    prev_mean = tl.load(MeanDelta + row)
    student_lse = _logaddexp(prev_student_lse, tile_student_lse)
    blend = tl.sigmoid(tile_student_lse - prev_student_lse)
    mean = prev_mean + blend * (tile_mean - prev_mean)
    tl.store(StudentLSE + row, student_lse)
    tl.store(TeacherLSE + row, _logaddexp(prev_teacher_lse, tile_teacher_lse))
    tl.store(MeanDelta + row, mean)


@triton.jit
def _gradient_kernel(
    Student, Teacher, StudentLSE, MeanDelta, GradOutput, Out,
    width: tl.constexpr, teacher_stride: tl.constexpr, size, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = index // width
    student = tl.load(Student + index, valid, other=0).to(tl.float32)
    teacher = tl.load(Teacher + row * teacher_stride + index % width, valid, other=0).to(tl.float32)
    lse = tl.load(StudentLSE + row, valid, other=0)
    mean = tl.load(MeanDelta + row, valid, other=0)
    upstream = tl.load(GradOutput + row, valid, other=0)
    grad = tl.exp(student - lse) * (student - teacher - mean) * upstream
    tl.store(Out + index, grad, valid)


def update_stats(student, teacher, student_lse, teacher_lse, mean_delta):
    width = student.shape[1]
    block = triton.next_power_of_2(width)
    _update_stats_kernel[(student.shape[0],)](
        student, teacher, student_lse, teacher_lse, mean_delta,
        width, teacher.stride(0), block, num_warps=16 if block >= 8192 else 4,
    )


def gradient(student, teacher, student_lse, mean_delta, grad_output):
    result = torch.empty_like(student)
    block = 1024
    _gradient_kernel[(triton.cdiv(student.numel(), block),)](
        student, teacher, student_lse, mean_delta, grad_output, result,
        student.shape[1], teacher.stride(0), student.numel(), block,
    )
    return result
