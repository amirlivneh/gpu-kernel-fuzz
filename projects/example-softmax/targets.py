"""Row-wise softmax in Triton: one correct kernel and five seeded bugs.

All buggy variants pass the usual fixed-shape check (contiguous input, a
power-of-two row length such as 1024). The fuzzer should flag them and pass
the correct one. The correct kernel and softmax_grad_tail_bug also have a
Triton backward, fuzzed as "<name>-backward" targets.
"""

import torch
import triton
import triton.language as tl

from gpu_kernel_fuzz import Dim, Target, Tensor


@triton.jit
def _softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK: tl.constexpr, MASK_FILL: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * in_row_stride + offs, mask=mask, other=MASK_FILL).to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + offs, (num / den).to(out_ptr.dtype.element_ty), mask=mask)


def _launch(x: torch.Tensor, row_stride, mask_fill: float) -> torch.Tensor:
    m, n = x.shape
    if x.stride(1) != 1:
        # The kernel takes any row stride but reads packed columns, so a
        # transposed or column-strided view is copied first.
        x = x.contiguous()
    row_stride = x.stride(0) if row_stride is None else row_stride
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _softmax_kernel[(m,)](out, x, row_stride, out.stride(0), n, BLOCK=triton.next_power_of_2(n), MASK_FILL=mask_fill)
    return out


@triton.jit
def _softmax_backward_kernel(dx_ptr, dy_ptr, y_ptr, n_cols, BLOCK: tl.constexpr, MASK_FILL: tl.constexpr):
    # dx = y * (dy - sum(dy * y)); all three are packed (contiguous) here.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    y = tl.load(y_ptr + row * n_cols + offs, mask=mask, other=MASK_FILL).to(tl.float32)
    dy = tl.load(dy_ptr + row * n_cols + offs, mask=mask, other=MASK_FILL).to(tl.float32)
    dot = tl.sum(dy * y, axis=0)
    tl.store(dx_ptr + row * n_cols + offs, (y * (dy - dot)).to(dx_ptr.dtype.element_ty), mask=mask)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, backward_mask_fill):
        y = _launch(x, None, float("-inf"))
        ctx.save_for_backward(y)
        ctx.backward_mask_fill = backward_mask_fill
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(y)
        m, n = y.shape
        _softmax_backward_kernel[(m,)](dx, dy, y, n, BLOCK=triton.next_power_of_2(n), MASK_FILL=ctx.backward_mask_fill)
        return dx, None


def softmax(x):
    return _Softmax.apply(x, 0.0)


def softmax_grad_tail_bug(x):
    # Bug in the backward only: masked lanes load 1.0, so when the row
    # length is not a power of two the padding adds 1 * 1 per lane to
    # sum(dy * y). The forward output is correct.
    return _Softmax.apply(x, 1.0)


def softmax_tail_bug(x):
    # Bug: masked lanes load 0.0 instead of -inf, so when the row length is
    # not a power of two the padding lanes add exp(0 - max) to the sum.
    return _launch(x, None, 0.0)


def softmax_stride_bug(x):
    # Bug: assumes rows are packed (row stride == row length) instead of
    # reading the real stride.
    return _launch(x, x.shape[1], float("-inf"))


@triton.jit
def _softmax_unmasked_kernel(out_ptr, in_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    # Bug: the load has no mask, so the last row reads up to BLOCK - n_cols
    # elements past the end of the input. The extra lanes are set to -inf
    # afterwards, so the output is still correct.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * row_stride + offs).to(tl.float32)
    x = tl.where(mask, x, float("-inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + offs, (num / den).to(out_ptr.dtype.element_ty), mask=mask)


def softmax_oob_bug(x):
    m, n = x.shape
    x = x if x.stride(1) == 1 else x.contiguous()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _softmax_unmasked_kernel[(m,)](out, x, x.stride(0), n, BLOCK=triton.next_power_of_2(n))
    return out


@triton.jit
def _softmax_shared_scratch_kernel(out_ptr, in_ptr, scratch_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    # Bug: every program keeps its row maximum in the same scratch element.
    # One program at a time (as under the interpreter) this is correct; in
    # parallel on a GPU, a program can read another row's maximum.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * row_stride + offs, mask=mask, other=float("-inf")).to(tl.float32)
    tl.store(scratch_ptr, tl.max(x, axis=0))
    x = x - tl.load(scratch_ptr)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + offs, (num / den).to(out_ptr.dtype.element_ty), mask=mask)


def softmax_race_bug(x):
    m, n = x.shape
    x = x if x.stride(1) == 1 else x.contiguous()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    scratch = torch.zeros(1, dtype=torch.float32, device=x.device)
    _softmax_shared_scratch_kernel[(m,)](out, x, scratch, x.stride(0), n, BLOCK=triton.next_power_of_2(n))
    return out


def reference(x):
    return torch.softmax(x, dim=-1)


# Small sizes keep the CPU interpreter fast; raise them on a GPU.
DIMS = {"M": Dim(min=1, max=48), "N": Dim(min=1, max=2048)}
INPUTS = [Tensor("x", ("M", "N"))]

TARGETS = [
    Target("softmax", softmax, reference, INPUTS, DIMS, description="correct", backward=True),
    Target("softmax_tail_bug", softmax_tail_bug, reference, INPUTS, DIMS, description="seeded bug: tail masking"),
    Target("softmax_stride_bug", softmax_stride_bug, reference, INPUTS, DIMS, description="seeded bug: ignores row stride"),
    Target("softmax_oob_bug", softmax_oob_bug, reference, INPUTS, DIMS, description="seeded bug: unmasked load past the buffer"),
    Target("softmax_race_bug", softmax_race_bug, reference, INPUTS, DIMS, description="seeded bug: programs share a scratch element"),
    Target(
        "softmax_grad_tail_bug",
        softmax_grad_tail_bug,
        reference,
        INPUTS,
        DIMS,
        description="seeded bug: backward tail masking",
        backward=True,
    ),
]
