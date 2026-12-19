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
def _cast_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs).to(y_ptr.dtype.element_ty))


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_float8_casts_round_and_saturate_like_the_gpu(dtype):
    big = torch.finfo(dtype).max
    x = torch.tensor([0.0, 1.0625, 1.07, -2.7, 1e-3, big * 0.999, big * 1.2, -1e9, float("nan"), 0.017], dtype=torch.float32)
    y = torch.empty(16, dtype=dtype)
    xx = torch.zeros(16)
    xx[: len(x)] = x
    _cast_kernel[(1,)](xx, y, 16)
    # Round to nearest even, saturate finite values (satfinite), keep NaN.
    want = xx.clamp(-big, big).to(dtype)
    torch.testing.assert_close(y.float(), want.float(), equal_nan=True, rtol=0, atol=0)
    back = torch.empty(16)
    _cast_kernel[(1,)](y, back, 16)
    torch.testing.assert_close(back, y.float(), equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_casts_round_to_nearest_even_and_widen_subnormals(dtype):
    tiny = torch.finfo(dtype).smallest_normal
    x = torch.tensor([1.0 + 2.0**-8 + 2.0**-12, 1.0 + 2.0**-9, -3.14159, 1e-3, tiny / 2, -tiny / 3, 0.0, tiny] * 2)
    y = torch.empty(16, dtype=dtype)
    _cast_kernel[(1,)](x, y, 16)
    torch.testing.assert_close(y, x.to(dtype), rtol=0, atol=0)
    back = torch.empty(16)
    _cast_kernel[(1,)](y, back, 16)
    torch.testing.assert_close(back, y.float(), rtol=0, atol=0)


@triton.jit
def _bf16_int_dot_fma_kernel(q_ptr, a_ptr, b_ptr, deq_ptr, dot_ptr, fma_ptr, N: tl.constexpr):
    r = tl.arange(0, N)
    q = tl.load(q_ptr + r)  # uint8 codes
    tl.store(deq_ptr + r, q.to(tl.bfloat16) * 0.5)
    a = tl.load(a_ptr + r[:, None] * N + r[None, :])
    b = tl.load(b_ptr + r[:, None] * N + r[None, :])
    tl.store(dot_ptr + r[:, None] * N + r[None, :], tl.dot(a, b))
    tl.store(fma_ptr + r[:, None] * N + r[None, :], tl.fma(a, b, a))


def test_bfloat16_int_casts_dot_and_fma():
    n = 16
    q = torch.arange(n, dtype=torch.uint8)
    a = torch.randn(n, n).bfloat16()
    b = torch.randn(n, n).bfloat16()
    deq, dot = torch.empty(n, dtype=torch.bfloat16), torch.empty(n, n)
    fma = torch.empty(n, n, dtype=torch.bfloat16)
    _bf16_int_dot_fma_kernel[(1,)](q, a, b, deq, dot, fma, n)
    torch.testing.assert_close(deq, (q.float() * 0.5).bfloat16())
    torch.testing.assert_close(dot, a.float() @ b.float())
    torch.testing.assert_close(fma, (a.double() * b.double() + a.double()).bfloat16())


@triton.jit
def _atomic_kernel(out_ptr, x_ptr, N: tl.constexpr):
    r = tl.arange(0, N)
    tl.atomic_add(out_ptr + r, tl.load(x_ptr + r))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_atomic_add(dtype):
    out = torch.tensor([1.0, 60000.0, -2.5, 0.0] * 4, dtype=dtype)
    x = torch.tensor([0.5, 30000.0, 1.25, 3.0] * 4, dtype=dtype)
    want = (out.float() + x.float()).to(dtype)  # 90000 overflows fp16 to inf
    _atomic_kernel[(1,)](out, x, 16)
    torch.testing.assert_close(out, want)


@triton.jit
def _range_kernel(out_ptr, N: tl.constexpr, STEP: tl.constexpr):
    ratio: tl.constexpr = STEP / 4
    for k in tl.range(N):
        # k is an int32 scalar in compiled code, so this is an fp32 tensor.
        tl.store(out_ptr + k, (k * ratio).to(tl.int32))


def test_range_loop_variable_is_a_scalar_tensor():
    out = torch.zeros(8, dtype=torch.int32)
    _range_kernel[(1,)](out, 8, 2)
    torch.testing.assert_close(out, (torch.arange(8) * 0.5).to(torch.int32))


@triton.jit
def _builtin_range_kernel(out_ptr, N: tl.constexpr):
    for k in range(N):
        # As with tl.range, compiled code makes k a scalar tensor with methods.
        tl.store(out_ptr + k, k.to(tl.int64) * 3)


def test_builtin_range_loop_variable_is_a_scalar_tensor():
    out = torch.zeros(8, dtype=torch.int64)
    _builtin_range_kernel[(1,)](out, 8)
    torch.testing.assert_close(out, torch.arange(8) * 3)


@triton.jit
def _scalar_mask_kernel(x_ptr, y_ptr, idx_ptr, N: tl.constexpr, T):
    offs = tl.arange(0, 8)
    i = tl.load(idx_ptr).to(tl.int64)
    # A vector mask and a scalar comparison of int64 values: both are int1.
    x = tl.load(x_ptr + offs, mask=(offs < N) & (i < T), other=0.0)
    tl.store(y_ptr + offs, x, mask=offs < N)


def test_scalar_comparison_combines_with_a_vector_mask():
    x, y = torch.arange(8.0), torch.full((8,), -1.0)
    _scalar_mask_kernel[(1,)](x, y, torch.tensor([1], dtype=torch.int32), 5, 20)
    torch.testing.assert_close(y, torch.tensor([0.0, 1, 2, 3, 4, -1, -1, -1]))
    _scalar_mask_kernel[(1,)](x, y, torch.tensor([30], dtype=torch.int32), 5, 20)
    torch.testing.assert_close(y, torch.tensor([0.0, 0, 0, 0, 0, -1, -1, -1]))


# A builtin bound to a module-level name of its own, as fla does with
# `gather = tl.gather`.
maximum = tl.maximum


@triton.jit
def _builtin_alias_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(y_ptr + offs, maximum(tl.load(x_ptr + offs), 0.0))


def test_builtin_bound_to_a_module_name():
    x, y = torch.tensor([-1.0, 2.0, -3.0, 4.0]), torch.zeros(4)
    _builtin_alias_kernel[(1,)](x, y, 4)
    torch.testing.assert_close(y, torch.tensor([0.0, 2.0, 0.0, 4.0]))


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}) for b in (16, 32, 64, 128)],
    key=["N"],
)
@triton.jit
def _tuned_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < N) * 2, mask=offs < N)


def test_autotune_picks_one_config_per_key_without_benchmarking():
    from triton.runtime.driver import driver

    driver.active.get_current_target()  # no "0 active drivers"
    chosen = set()
    for n in (100, 1000, 3000, 7, 513):
        x = torch.randn(n)
        y = torch.empty_like(x)
        _tuned_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, y, n)
        torch.testing.assert_close(y, x * 2)
        chosen.add(_tuned_kernel.best_config.kwargs["BLOCK"])
    assert len(chosen) > 1, "every shape got the same config"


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


@triton.jit
def _bool_op_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.arange(0, BLOCK_M)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    # Compiled Triton makes these elementwise; Python's `and`/`or` would keep one operand.
    mask = rows < M and cols < N
    either = rows < 1 or cols < 1
    x = tl.load(x_ptr + rows * BLOCK_N + cols, mask=mask, other=0.0)
    tl.store(out_ptr + rows * BLOCK_N + cols, tl.where(either, x, x + 100.0), mask=mask)


def test_tensor_and_or_are_elementwise():
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    out = torch.full_like(x, -1.0)
    _bool_op_kernel[(1,)](x, out, 3, 2, BLOCK_M=4, BLOCK_N=4)
    want = torch.full_like(x, -1.0)
    want[:3, :2] = x[:3, :2]
    want[1:3, 1:2] += 100.0
    torch.testing.assert_close(out, want)


@triton.jit
def _isnan_kernel(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(y_ptr + offs, libdevice.isnan(tl.load(x_ptr + offs)))


def test_libdevice_classification_returns_int():
    x = torch.tensor([0.0, float("nan"), float("inf"), -1.0])
    y = torch.zeros(4, dtype=torch.int32)
    _isnan_kernel[(1,)](x, y, N=4)
    assert y.tolist() == [0, 1, 0, 0]
