"""Fill two gaps in Triton's CPU interpreter (TRITON_INTERPRET=1).

Checked on Triton 3.2 through 3.9, the interpreter

1. does not implement ``triton.language.extra.libdevice``: its functions are
   stubs, so ``libdevice.tanh(x)`` returns ``None`` and the kernel fails later
   with "cannot convert None of type NoneType to tensor".
2. passes Python ``float`` kernel arguments through as plain floats, while the
   compiler turns them into fp32 scalars. ``scale.to(tl.float32)`` then fails
   with "'float' object has no attribute 'to'".

Many real kernels (Liger's rms_norm, layer_norm, swiglu and geglu among them)
hit one of these, so they could only run on a GPU. ``install()`` patches both,
in this process only, and only when the interpreter is on:

- the libdevice math functions are computed elementwise with PyTorch in the
  input's dtype. They are correctly rounded or close to it, so the CPU run does
  not model the reduced accuracy of the GPU's ``fast_*`` variants. A libdevice
  function without an equivalent here raises ``NotImplementedError`` with its
  name instead of returning ``None``.
- float arguments become fp32 scalars, as on the GPU.

It also makes bf16 behave as on the GPU: arithmetic, comparisons, reductions,
scans and ``tl.fma`` run in fp32 instead of on the raw uint16 bits, and fp32 to
bf16 conversions round to nearest even instead of truncating.

Call ``install()`` before the project's modules are imported, since they often
bind libdevice functions at import time (``from ...libdevice import tanh``).
"""

from __future__ import annotations

import os

import numpy as np
import torch

_installed = False

# libdevice name -> elementwise function on torch tensors.
_LIBDEVICE = {
    # rounding and sign
    "abs": torch.abs,
    "floor": torch.floor,
    "ceil": torch.ceil,
    "trunc": torch.trunc,
    "rint": torch.round,
    "nearbyint": torch.round,
    "round": lambda x: torch.sign(x) * torch.floor(torch.abs(x) + 0.5),
    "copysign": torch.copysign,
    "saturatef": lambda x: torch.clamp(x, 0.0, 1.0),
    # arithmetic (all rounding modes are treated as round-to-nearest)
    "fma": lambda a, b, c: a * b + c,
    "fma_rn": lambda a, b, c: a * b + c,
    "fast_dividef": torch.div,
    "div_rn": torch.div,
    "add_rn": torch.add,
    "sub_rn": torch.sub,
    "mul_rn": torch.mul,
    "rcp_rn": torch.reciprocal,
    "fmod": torch.fmod,
    "remainder": torch.remainder,
    "fdim": lambda a, b: torch.clamp(a - b, min=0),
    "hypot": torch.hypot,
    "rhypot": lambda a, b: torch.reciprocal(torch.hypot(a, b)),
    "pow": torch.pow,
    "fast_powf": torch.pow,
    # roots, exponentials, logarithms
    "sqrt": torch.sqrt,
    "sqrt_rn": torch.sqrt,
    "rsqrt": torch.rsqrt,
    "rsqrt_rn": torch.rsqrt,
    "cbrt": lambda x: torch.sign(x) * torch.abs(x).pow(1.0 / 3.0),
    "rcbrt": lambda x: torch.reciprocal(torch.sign(x) * torch.abs(x).pow(1.0 / 3.0)),
    "exp": torch.exp,
    "fast_expf": torch.exp,
    "exp2": torch.exp2,
    "exp10": lambda x: torch.pow(10.0, x),
    "fast_exp10f": lambda x: torch.pow(10.0, x),
    "expm1": torch.expm1,
    "log": torch.log,
    "fast_logf": torch.log,
    "log2": torch.log2,
    "fast_log2f": torch.log2,
    "log10": torch.log10,
    "fast_log10f": torch.log10,
    "log1p": torch.log1p,
    # trigonometric and hyperbolic
    "sin": torch.sin,
    "fast_sinf": torch.sin,
    "cos": torch.cos,
    "fast_cosf": torch.cos,
    "tan": torch.tan,
    "fast_tanf": torch.tan,
    "sinpi": lambda x: torch.sin(torch.pi * x),
    "cospi": lambda x: torch.cos(torch.pi * x),
    "asin": torch.asin,
    "acos": torch.acos,
    "atan": torch.atan,
    "atan2": torch.atan2,
    "sinh": torch.sinh,
    "cosh": torch.cosh,
    "tanh": torch.tanh,
    "fast_tanhf": torch.tanh,
    "asinh": torch.asinh,
    "acosh": torch.acosh,
    "atanh": torch.atanh,
    # special functions
    "erf": torch.erf,
    "erfc": torch.erfc,
    "erfinv": torch.erfinv,
    "erfcx": torch.special.erfcx,
    "normcdf": torch.special.ndtr,
    "normcdfinv": torch.special.ndtri,
    "lgamma": torch.lgamma,
    "tgamma": lambda x: torch.exp(torch.lgamma(x)) * torch.where(
        (x < 0) & (torch.floor(x) % 2 == 1), -1.0, 1.0
    ).to(x.dtype),
    "cyl_bessel_i0": torch.special.i0,
    "cyl_bessel_i1": torch.special.i1,
    "j0": torch.special.bessel_j0,
    "j1": torch.special.bessel_j1,
    "y0": torch.special.bessel_y0,
    "y1": torch.special.bessel_y1,
}


def _libdevice_op(name, fn):
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle

    def op(*args, _semantic=None, **kwargs):
        tensors = [a for a in args if isinstance(a, tl.tensor)]
        if not tensors:
            raise TypeError(f"libdevice.{name}: expected at least one tensor argument")
        # The widest argument carries the result shape; the first tensor the dtype.
        shape_ref = max(tensors, key=lambda t: t.handle.data.size)
        np_dtype = tensors[0].handle.data.dtype
        torch_args = [
            torch.from_numpy(np.ascontiguousarray(a.handle.data)) if isinstance(a, tl.tensor) else a for a in args
        ]
        out = fn(*torch_args).numpy().astype(np_dtype, copy=False)
        out = np.broadcast_to(out, shape_ref.handle.data.shape).copy()
        elem_ty = tensors[0].dtype
        ty = shape_ref.type
        res_ty = ty.with_element_ty(elem_ty) if ty.is_block() else elem_ty
        return tl.tensor(TensorHandle(out, elem_ty), res_ty)

    op.__name__ = name
    op.__qualname__ = name
    # Keep the stub's module so Triton treats it like the original libdevice stub.
    op.__module__ = "triton.language.extra.libdevice"
    return op


def _unsupported(name):
    def op(*args, _semantic=None, **kwargs):
        raise NotImplementedError(
            f"libdevice.{name} has no CPU implementation in gpu_kernel_fuzz.interpreter_compat"
        )

    op.__name__ = name
    op.__module__ = "triton.language.extra.libdevice"
    return op


def _patch_libdevice() -> None:
    import importlib
    import inspect

    modules = []
    for mod_name in ("triton.language.extra.libdevice", "triton.language.extra.cuda.libdevice"):
        try:
            modules.append(importlib.import_module(mod_name))
        except ImportError:
            pass
    for mod in modules:
        for name, member in list(vars(mod).items()):
            if name.startswith("_") or not inspect.isfunction(member):
                continue
            if name in _LIBDEVICE:
                setattr(mod, name, _libdevice_op(name, _LIBDEVICE[name]))
            elif getattr(member, "__triton_builtin__", False):
                setattr(mod, name, _unsupported(name))


def _patch_float_args() -> None:
    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter._implicit_cvt

    def implicit_cvt(arg):
        # The compiler specializes Python floats to fp32 scalars; do the same.
        if isinstance(arg, float):
            return tl.tensor(interpreter.TensorHandle(np.array([arg], dtype=np.float32), tl.float32), tl.float32)
        return original(arg)

    interpreter._implicit_cvt = implicit_cvt


def _patch_bfloat16_math() -> None:
    import triton.language as tl
    from triton.runtime import interpreter

    builder_cls = interpreter.InterpreterBuilder
    bf16 = tl.bfloat16

    # fp32 -> bf16 conversions (``x.to(tl.bfloat16)``, stores into bf16
    # pointers, and the arithmetic below) truncated the mantissa unless a
    # rounding mode was given; the GPU rounds to nearest even. Truncating each
    # step put bf16 results more than one ulp off (RoPE's bf16 fma path).
    orig_convert = interpreter._convert_float

    def convert_float(input, input_dtype, output_dtype, rounding_mode):
        if input_dtype == tl.float32 and output_dtype == bf16 and rounding_mode != interpreter._ir.ROUNDING_MODE.RTZ:
            bits = np.frombuffer(np.ascontiguousarray(input).tobytes(), dtype=np.uint32).astype(np.uint64)
            rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            nan = (bits & 0x7FFFFFFF) > 0x7F800000
            rounded[nan] = ((bits[nan] >> 16) | 0x0040).astype(np.uint16)
            return rounded.reshape(np.shape(input))
        return orig_convert(input, input_dtype, output_dtype, rounding_mode)

    interpreter._convert_float = convert_float

    def bits_to_f32(bits):
        bits = np.asarray(bits)
        return interpreter._convert_float(bits, bf16, tl.float32, None).view(np.float32).reshape(bits.shape)

    def to_f32(handle):
        return bits_to_f32(handle.data)

    def from_f32(data):
        data = np.asarray(data, dtype=np.float32)
        return interpreter._convert_float(data, tl.float32, bf16, None).view(np.uint16).reshape(data.shape)

    def wrap(result):
        if result.dtype == np.bool_:
            return interpreter.TensorHandle(result, tl.int1)
        return interpreter.TensorHandle(from_f32(result), bf16)

    orig_binary, orig_unary, orig_ternary = builder_cls.binary_op, builder_cls.unary_op, builder_cls.ternary_op

    def binary_op(self, lhs, rhs, op):
        if lhs.dtype.scalar == bf16 and rhs.dtype.scalar == bf16:
            return wrap(op(to_f32(lhs), to_f32(rhs)))
        return orig_binary(self, lhs, rhs, op)

    def unary_op(self, arg, op):
        if arg.dtype.scalar == bf16:
            return wrap(op(to_f32(arg)))
        return orig_unary(self, arg, op)

    def ternary_op(self, a, b, c, op):
        if op is np.clip and a.dtype.scalar == bf16:
            return wrap(op(to_f32(a), to_f32(b), to_f32(c)))
        return orig_ternary(self, a, b, c, op)

    builder_cls.binary_op, builder_cls.unary_op, builder_cls.ternary_op = binary_op, unary_op, ternary_op

    # tl.fma has its own builder method; on bf16 it multiplied the raw bits.
    # Compute in float64 (exact for bf16 products) and round to bf16 once.
    orig_fma = builder_cls.create_fma

    def create_fma(self, x, y, z):
        if z.dtype.scalar == bf16:
            xs, ys, zs = np.broadcast_arrays(to_f32(x), to_f32(y), to_f32(z))
            ret = xs.astype(np.float64) * ys + zs
            return interpreter.TensorHandle(from_f32(ret.astype(np.float32)), bf16)
        return orig_fma(self, x, y, z)

    builder_cls.create_fma = create_fma

    # Reductions and scans with a numpy fast path (sum, min, max, argmin,
    # argmax, cumsum, cumprod) also see the raw bits. Accumulate in fp32 and
    # round the result back to bf16.
    def on_f32(op, to_bf16=True):
        def run(bits, **kwargs):
            out = op(bits_to_f32(bits), **kwargs)
            return from_f32(out) if to_bf16 else out

        return run

    reduce_cls, scan_cls = interpreter.ReduceOps, interpreter.ScanOps
    orig_min_max, orig_sum = reduce_cls.min_max, reduce_cls.sum
    orig_cumsum, orig_cumprod = scan_cls.cumsum, scan_cls.cumprod

    def is_bf16(input):
        input = input[0] if isinstance(input, tuple) else input
        return input.dtype.scalar == bf16

    def min_max(self, input, val_reduce_op, idx_reduce_op=None):
        if is_bf16(input):
            val_reduce_op = val_reduce_op and on_f32(val_reduce_op)
            idx_reduce_op = idx_reduce_op and on_f32(idx_reduce_op, to_bf16=False)
        return orig_min_max(self, input, val_reduce_op, idx_reduce_op)

    def reduce_sum(self, input):
        if is_bf16(input):
            out = np.sum(to_f32(input.handle), axis=self.axis, keepdims=self.keep_dims)
            return self.to_tensor(from_f32(out), input.dtype)
        return orig_sum(self, input)

    def cumsum(self, input):
        if is_bf16(input):
            return [self.to_tensor(from_f32(np.cumsum(to_f32(input.handle), axis=self.axis)), input.dtype)]
        return orig_cumsum(self, input)

    def cumprod(self, input):
        if is_bf16(input):
            return [self.to_tensor(from_f32(np.cumprod(to_f32(input.handle), axis=self.axis)), input.dtype)]
        return orig_cumprod(self, input)

    reduce_cls.min_max, reduce_cls.sum = min_max, reduce_sum
    scan_cls.cumsum, scan_cls.cumprod = cumsum, cumprod


def install() -> bool:
    """Patch the interpreter if TRITON_INTERPRET=1. Returns whether it is active."""
    global _installed
    if os.environ.get("TRITON_INTERPRET") != "1":
        return False
    if not _installed:
        _patch_libdevice()
        _patch_float_args()
        _patch_bfloat16_math()
        _installed = True
    return True
