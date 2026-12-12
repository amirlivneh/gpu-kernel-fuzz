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


@triton.jit
def _bf16_cast_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs).to(tl.bfloat16))


@triton.jit
def _bf16_fma_kernel(x_ptr, y_ptr, z_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(out_ptr + offs, tl.fma(tl.load(x_ptr + offs), tl.load(y_ptr + offs), tl.load(z_ptr + offs)))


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


def test_bfloat16_fma():
    x, y, z = (torch.randn(16).bfloat16() for _ in range(3))
    out = torch.empty_like(x)
    _bf16_fma_kernel[(1,)](x, y, z, out, 16)
    torch.testing.assert_close(out, (x.double() * y.double() + z.double()).bfloat16())


def test_float32_to_bfloat16_rounds_to_nearest_even():
    # Values just below, at and above bf16 rounding boundaries, plus specials.
    x = torch.tensor([22.9477, -22.8735, 1.00390625, 1.01171875, 3.3895e38, float("inf"), float("nan"), -0.0, 1e-40, -1.5, 0.0, 7.0, 1e-3, -3.14159, 2.0**-130, 65504.0])
    y = torch.empty(x.shape, dtype=torch.bfloat16)
    _bf16_cast_kernel[(1,)](x, y, x.numel())
    torch.testing.assert_close(y, x.bfloat16(), equal_nan=True)
