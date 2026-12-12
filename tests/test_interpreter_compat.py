"""The interpreter shim must make these kernels give the GPU's answers on CPU."""

import os

import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from gpu_kernel_fuzz.interpreter_compat import install

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="interpreter only")
install()


@triton.jit
def _libdevice_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, libdevice.tanh(x) + libdevice.rsqrt(tl.abs(x) + 1.0))


@triton.jit
def _float_scalar_kernel(x_ptr, y_ptr, scale, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs) * scale.to(tl.float32))


@triton.jit
def _bf16_kernel(x_ptr, y_ptr, out_ptr, red_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(out_ptr + offs, tl.where(x < y, -x * y, x + y))
    tl.store(red_ptr + 0, tl.max(x, 0))
    tl.store(red_ptr + 1, tl.min(x, 0))
    tl.store(red_ptr + 2, tl.sum(x, 0).to(tl.bfloat16))


def test_libdevice_functions_are_computed():
    x = torch.randn(16)
    y = torch.empty_like(x)
    _libdevice_kernel[(1,)](x, y, 16)
    torch.testing.assert_close(y, torch.tanh(x) + torch.rsqrt(x.abs() + 1.0))


def test_float_scalar_argument_is_fp32_tensor():
    x = torch.randn(8)
    y = torch.empty_like(x)
    _float_scalar_kernel[(1,)](x, y, 1.5, 8)
    torch.testing.assert_close(y, x * 1.5)


def test_bfloat16_arithmetic_comparisons_and_reductions():
    x = torch.tensor([0.5, -1.0, -2.0, 3.0], dtype=torch.bfloat16)
    y = torch.tensor([1.0, -3.0, 0.25, -0.5], dtype=torch.bfloat16)
    out = torch.empty_like(x)
    red = torch.empty(3, dtype=torch.bfloat16)
    _bf16_kernel[(1,)](x, y, out, red, 4)
    torch.testing.assert_close(out, torch.where(x < y, -x * y, x + y))
    torch.testing.assert_close(red, torch.stack([x.max(), x.min(), x.float().sum().bfloat16()]))


@triton.jit
def _downcast_kernel(x_ptr, fp8_ptr, bf16_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    tl.store(fp8_ptr + offs, x.to(tl.float8e4nv))
    tl.store(bf16_ptr + offs, x.to(tl.bfloat16))


def test_downcasts_round_to_nearest_even_and_fp8_saturates():
    # 31.0857 -> 32 needs a carry into the exponent; 29 and 100 are ties.
    x = torch.tensor([31.0857, 29.0, 100.0, -0.3, 1e6, 1.0 + 2.0**-8 + 2.0**-20, 3.0, -7.7])
    fp8 = torch.empty(8, dtype=torch.float8_e4m3fn)
    bf16 = torch.empty(8, dtype=torch.bfloat16)
    _downcast_kernel[(1,)](x, fp8, bf16, 8)
    assert torch.equal(fp8.float(), x.clamp(-448, 448).to(torch.float8_e4m3fn).float())
    assert torch.equal(bf16, x.to(torch.bfloat16))


@triton.jit
def _bf16_dot_cast_kernel(a_ptr, b_ptr, q_ptr, out_ptr, cast_ptr, N: tl.constexpr):
    r = tl.arange(0, N)
    a = tl.load(a_ptr + r[:, None] * N + r[None, :])
    b = tl.load(b_ptr + r[:, None] * N + r[None, :])
    tl.store(out_ptr + r[:, None] * N + r[None, :], tl.dot(a, b))
    q = tl.load(q_ptr + r)
    tl.store(cast_ptr + r, q.to(tl.bfloat16))


def test_bfloat16_dot_and_int8_to_bfloat16_cast():
    n = 16
    a = torch.randn(n, n).to(torch.bfloat16)
    b = torch.randn(n, n).to(torch.bfloat16)
    q = torch.arange(-8, 8, dtype=torch.int8)
    out = torch.empty(n, n)
    cast = torch.empty(n, dtype=torch.bfloat16)
    _bf16_dot_cast_kernel[(1,)](a, b, q, out, cast, n)
    torch.testing.assert_close(out, a.float() @ b.float(), atol=1e-4, rtol=1e-4)
    assert torch.equal(cast, q.to(torch.bfloat16))
