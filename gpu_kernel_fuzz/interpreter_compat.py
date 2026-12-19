"""Fill gaps in Triton's CPU interpreter (TRITON_INTERPRET=1).

Checked on Triton 3.2 through 3.9, the interpreter

1. does not implement ``triton.language.extra.libdevice``: its functions are
   stubs, so ``libdevice.tanh(x)`` returns ``None`` and the kernel fails later
   with "cannot convert None of type NoneType to tensor".
2. passes Python ``float`` kernel arguments through as plain floats, while the
   compiler turns them into fp32 scalars. ``scale.to(tl.float32)`` then fails
   with "'float' object has no attribute 'to'".

(The bf16 and rounding fixes further down are documented where they are
installed: bf16 arithmetic, reductions and tl.dot on raw bits, and float
downcasts that truncate or mis-round.)

Many real kernels (Liger's rms_norm, layer_norm, swiglu and geglu among them)
hit one of these, so they could only run on a GPU. ``install()`` patches both,
in this process only, and only when the interpreter is on:

- the libdevice math functions are computed elementwise with PyTorch in the
  input's dtype. They are correctly rounded or close to it, so the CPU run does
  not model the reduced accuracy of the GPU's ``fast_*`` variants. A libdevice
  function without an equivalent here raises ``NotImplementedError`` with its
  name instead of returning ``None``.
- float arguments become fp32 scalars, as on the GPU.

More gaps, patched the same way:

3. with no GPU, ``triton.runtime.driver.active`` raises "0 active drivers".
   Libraries ask it for the target at import time (GemLite) or at launch (fla's
   input guard, every multi-config ``@triton.autotune``).
4. ``tl.range`` loop variables are Python ints, while compiled kernels get
   int32 scalars. ``(k * BLOCK_K / group_size).to(tl.int32)`` then fails with
   "'float' object has no attribute 'to'" (GemLite's GEMM kernels).
5. float8 conversions (``x.to(tl.float8e4nv)``) are bit manipulations that
   overflow 448 into 256 instead of saturating, turn NaN into 384 and flush
   values just above half the smallest subnormal to zero. Quantization
   kernels land on 448 exactly, so this alone made correct kernels look badly
   wrong (downcasts: _patch_float_downcast; decoding: _patch_float_upcast).
   ``tl.fma`` and ``tl.atomic_add`` on bf16 operate on the raw uint16 bits,
   and an fp16 ``tl.atomic_add`` whose sum overflows raises OverflowError
   instead of storing inf (patched with the other bf16 fixes below).
6. builtins a module binds to a name of its own (fla's ``gather =
   tl.gather``) are not swapped for the interpreter's versions, and raise
   "Did you forget to add @triton.jit ?" (_patch_builtin_aliases).
7. ``@triton.autotune`` benchmarks every config through the interpreter, which
   takes minutes per new shape for kernels with dozens of configs.

``install()`` converts float8 with PyTorch as the GPU does, makes ``tl.range`` yield int32
scalars (``tl.static_range`` stays Python ints, as on the GPU), sets a CPU
driver that answers target and device-property queries when no real driver
is active (and tells PyTorch's ``has_triton()`` that Triton works), and
replaces autotune benchmarking with a stable hash of (config, tuning key).
Each shape then runs one config, different shapes run different configs, and
a replayed case picks the same config again.

Call ``install()`` before the project's modules are imported, since they often
bind libdevice functions at import time (``from ...libdevice import tanh``).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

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
    "ldexp": lambda x, e: torch.ldexp(x, e.to(x.dtype)),
    "nextafter": torch.nextafter,
    "div_rz": lambda a, b: torch.div(a, b),
    # classification: these return int32 (0 or 1) in libdevice
    "isnan": lambda x: torch.isnan(x).to(torch.int32),
    "isinf": lambda x: torch.isinf(x).to(torch.int32),
    "isfinited": lambda x: torch.isfinite(x).to(torch.int32),
    "finitef": lambda x: torch.isfinite(x).to(torch.int32),
    "signbit": lambda x: torch.signbit(x).to(torch.int32),
}
# Functions whose result is an integer, whatever the argument's dtype.
_LIBDEVICE_INT32 = {"isnan", "isinf", "isfinited", "finitef", "signbit"}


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
        elem_ty = tl.int32 if name in _LIBDEVICE_INT32 else tensors[0].dtype
        if name in _LIBDEVICE_INT32:
            np_dtype = np.int32
        out = fn(*torch_args).numpy().astype(np_dtype, copy=False)
        out = np.broadcast_to(out, shape_ref.handle.data.shape).copy()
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
            elif getattr(member, "__triton_builtin__", False) or member.__module__ == mod.__name__:
                # Stubs without an implementation here return None, which
                # surfaces far from the call ("cannot convert None to tensor").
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

    # tl.dot multiplied the raw bf16 bits as integers (an attention or GEMM
    # kernel returned ~1e9 for O(1) inputs). Multiply their fp32 values.
    orig_dot = builder_cls.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype.scalar == bf16 or b.dtype.scalar == bf16:
            a = interpreter.TensorHandle(to_f32(a), tl.float32) if a.dtype.scalar == bf16 else a
            b = interpreter.TensorHandle(to_f32(b), tl.float32) if b.dtype.scalar == bf16 else b
        return orig_dot(self, a, b, d, input_precision, max_num_imprecise_acc)

    builder_cls.create_dot = create_dot

    # Casts between bf16 and anything but fp32 reinterpreted numbers as bits
    # (int8 -> bf16 gave the integer as raw uint16, i.e. NaN or garbage, in a
    # weight-only int8 MoE GEMM). Go through fp32, as the hardware does.
    orig_cast = builder_cls.cast_impl

    def cast_impl(self, src, dst_type):
        s, d = src.dtype.scalar, dst_type.scalar
        if (s == bf16) != (d == bf16) and tl.float32 not in (s, d):
            if s == bf16:
                f32 = interpreter.TensorHandle(to_f32(src), tl.float32)
                return orig_cast(self, f32, dst_type)
            f32 = interpreter.TensorHandle(src.data.astype(np.float32), tl.float32)
            return interpreter.TensorHandle(from_f32(f32.data), bf16)
        return orig_cast(self, src, dst_type)

    builder_cls.cast_impl = cast_impl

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

    # tl.fma on bf16 multiplied and added the raw bits. One fp64 multiply-add
    # then a single rounding to bf16 is exact enough (as for fp16 above).
    orig_fma = builder_cls.create_fma

    def create_fma(self, x, y, z):
        if z.dtype.scalar == bf16:
            xs, ys, zs = (to_f32(h).astype(np.float64) for h in (x, y, z))
            return interpreter.TensorHandle(from_f32((xs * ys + zs).astype(np.float32)), bf16)
        return orig_fma(self, x, y, z)

    builder_cls.create_fma = create_fma

    # Atomic adds: on bf16 the C++ helper adds raw bits as integers, and on
    # fp16 it raises OverflowError when a sum overflows instead of storing
    # inf as the GPU does. Emulate those element by element, in order.
    import ctypes

    orig_rmw = builder_cls.create_atomic_rmw

    def emulated_add(ptr, val, mask, dtype):
        addrs = np.broadcast_to(ptr.data, val.data.shape).reshape(-1)
        vals = (to_f32(val) if dtype == bf16 else val.data.astype(np.float32)).reshape(-1)
        live = np.broadcast_to(mask.data, val.data.shape).reshape(-1)
        old = np.zeros(vals.shape, dtype=np.uint16)
        for i in np.nonzero(live)[0]:
            cell = ctypes.c_uint16.from_address(int(addrs[i]))
            old[i] = cell.value
            prev = np.array([cell.value], dtype=np.uint16)
            prev_f32 = bits_to_f32(prev) if dtype == bf16 else prev.view(np.float16).astype(np.float32)
            total = (prev_f32 + vals[i]).astype(np.float32)
            with np.errstate(over="ignore"):
                cell.value = int(from_f32(total)[0] if dtype == bf16 else total.astype(np.float16).view(np.uint16)[0])
        out = old.reshape(val.data.shape)
        return interpreter.TensorHandle(out if dtype == bf16 else out.view(np.float16), dtype)

    def create_atomic_rmw(self, rmwOp, ptr, val, mask, sem, scope):
        dtype = val.dtype.scalar
        if rmwOp == interpreter._ir.ATOMIC_OP.FADD and dtype in (bf16, tl.float16):
            # Always emulate fp16 too: the C++ helper has already applied the
            # elements before the one that overflows when it raises.
            return emulated_add(ptr, val, mask, dtype)
        return orig_rmw(self, rmwOp, ptr, val, mask, sem, scope)

    builder_cls.create_atomic_rmw = create_atomic_rmw


class _InterpreterDriver:
    """Stands in for the GPU driver when the interpreter runs without a GPU."""

    def __init__(self):
        from triton.backends.compiler import GPUTarget

        # Backend "cpu", not "cuda": libraries that see a CUDA target go on to
        # call torch.cuda (fla does at import time), which has no device here.
        self._target = GPUTarget("cpu", 80, 32)
        # Some libraries size their tiles from these (A100 values).
        props = {
            "max_shared_mem": 166912,
            "max_num_regs": 65536,
            "multiprocessor_count": 108,
            "warpSize": 32,
            "sm_clock_rate": 1410000,
            "mem_clock_rate": 1215000,
            "mem_bus_width": 5120,
        }
        self.utils = SimpleNamespace(get_device_properties=lambda device=0: dict(props))

    @classmethod
    def is_active(cls):
        return True

    def get_current_target(self):
        return self._target

    def get_active_torch_device(self):
        return torch.device("cpu")

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        return 0

    def get_device_capability(self, device=None):
        return (8, 0)

    def get_device_interface(self):
        return torch.cpu

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty

    def get_benchmarker(self):
        def bench(kernel_call, quantiles=None, **kwargs):
            kernel_call()
            return [0.0, 0.0, 0.0] if quantiles else 0.0

        return bench

    def get_empty_cache_for_benchmark(self):
        return torch.empty(0)

    def clear_cache(self, cache):
        pass


def _patch_driver() -> None:
    from triton.backends import backends
    from triton.runtime.driver import driver

    if any(b.driver.is_active() for b in backends.values()):
        return
    driver.set_active(_InterpreterDriver())
    # PyTorch reports Triton as unavailable without a GPU, and libraries
    # (torchao among them) skip building their kernels when it does.
    import torch.utils._triton as torch_triton

    torch_triton.has_triton = lambda: True


def _patch_float_upcast() -> None:
    """Widen floats with PyTorch: NaN stays NaN, subnormals exact.

    The interpreter's _convert_float decodes float8 NaN as 384, and decodes
    bfloat16 subnormals wrongly (6.06e-39 became 3.67e-40). An fla attention
    kernel whose weights were bfloat16 subnormals then looked 11 times off.
    Downcasts are handled by _patch_float_downcast.
    """
    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter._convert_float
    torch_dtypes = {
        tl.float8e4nv: torch.float8_e4m3fn,
        tl.float8e5: torch.float8_e5m2,
        tl.bfloat16: torch.bfloat16,
        tl.float16: torch.float16,
        tl.float32: torch.float32,
    }
    bits = {8: torch.uint8, 16: torch.int16, 32: torch.int32}

    def convert_float(input, input_dtype, output_dtype, rounding_mode):
        src, dst = torch_dtypes.get(input_dtype), torch_dtypes.get(output_dtype)
        if src is not None and dst is not None and torch.finfo(dst).bits > torch.finfo(src).bits:
            raw = torch.from_numpy(np.ascontiguousarray(input).copy()).view(bits[input_dtype.primitive_bitwidth])
            out = raw.view(src).to(dst).view(bits[output_dtype.primitive_bitwidth]).numpy()
            return out.view(getattr(np, f"uint{output_dtype.primitive_bitwidth}")).reshape(np.shape(input))
        return original(input, input_dtype, output_dtype, rounding_mode)

    interpreter._convert_float = convert_float


def _patch_range() -> None:
    from triton.runtime import interpreter

    original = interpreter._patch_lang_core

    def patch_lang_core(lang, scope):
        original(lang, scope)
        static_range = lang.static_range

        def tensor_range(*args, **kwargs):
            # Same bounds as the interpreter's own range, but the induction
            # variable is a scalar tensor, as in compiled code.
            for i in static_range(*args, **kwargs):
                yield interpreter._implicit_cvt(int(i))

        scope.set_attr(lang, "range", tensor_range)

    interpreter._patch_lang_core = patch_lang_core


def _patch_builtin_range() -> None:
    """Make ``for i in range(n)`` in a kernel yield scalar tensors.

    Compiled Triton treats the builtin ``range`` in a kernel like
    ``tl.range``: the induction variable is an int32 scalar, and kernels call
    tensor methods on it (fla's chunk kernels do ``i_t.to(tl.int64)``). The
    interpreter runs the loop as plain Python, so the variable is an int and
    the method call fails. The kernel's source is rewritten so loops over
    ``range(...)`` use the tensor range.
    """
    import ast
    import operator

    from triton.runtime import interpreter

    def tensor_range(*args):
        for i in range(*(operator.index(getattr(a, "value", a)) for a in args)):
            yield interpreter._implicit_cvt(i)

    transformer = interpreter.ASTTransformer
    previous = getattr(transformer, "visit_For", transformer.generic_visit)

    def visit_For(self, node):
        node = previous(self, node)
        it = node.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and not it.keywords:
            it.func = ast.copy_location(ast.Name(id="_gkf_tensor_range", ctx=ast.Load()), it.func)
        return node

    transformer.visit_For = visit_For

    rewriter = interpreter.FunctionRewriter
    compile_and_exec = rewriter._compile_and_exec

    def _compile_and_exec(self, transformed_ast):
        self.fn.__globals__.setdefault("_gkf_tensor_range", tensor_range)
        return compile_and_exec(self, transformed_ast)

    rewriter._compile_and_exec = _compile_and_exec


def _patch_builtin_aliases() -> None:
    """Patch builtins that a kernel's module binds to a name of its own.

    The interpreter swaps in its own versions of ``tl.*`` builtins while a
    kernel runs, but only as attributes of ``triton.language``. A module that
    aliases one (fla's ``gather = tl.gather``) keeps the original, which
    raises "Did you forget to add @triton.jit ?" when the kernel calls it.
    Module-level names bound to a builtin are patched the same way.
    """
    import sys

    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter._patch_lang

    def patch_lang(fn):
        if not any(v is tl or v is tl.core for v in fn.__globals__.values()):
            # A jit function whose module never imports triton.language
            # (FlagGems' `@triton.jit def copy_func(x): return x`) compiles
            # fine but trips the interpreter's "must be visible" check.
            fn.__globals__["_gkf_triton_language"] = tl
        scope = original(fn)
        module = sys.modules.get(getattr(fn, "__module__", None) or "")
        if module is not None and getattr(module, "__dict__", None) is fn.__globals__:
            for name, member in list(fn.__globals__.items()):
                if not name.startswith("__") and tl.core.is_builtin(member):
                    interpreter._patch_attr(module, name, member, interpreter.interpreter_builder, scope)
        return scope

    interpreter._patch_lang = patch_lang


def _patch_comparison_dtype() -> None:
    """Give comparison results the int1 type.

    The interpreter labels the result of a comparison with the type of its
    left operand (int64 for ``i < T``) although the data is boolean. When
    such a scalar is broadcast against a vector mask, as in
    ``tl.load(p, mask=m & (i < T))``, the splat converts it to that integer
    type and the load fails with "mask has unsupported dtype". Compiled
    Triton types every comparison as int1.
    """
    import triton.language as tl
    from triton.runtime import interpreter

    builder = interpreter.InterpreterBuilder

    def typed(compare):
        def create(self, lhs, rhs):
            out = compare(self, lhs, rhs)
            return interpreter.TensorHandle(np.asarray(out.data).astype(np.bool_), tl.int1)

        return create

    for name in dir(builder):
        if name.startswith(("create_icmp", "create_fcmp")):
            setattr(builder, name, typed(getattr(builder, name)))


def _patch_autotune() -> None:
    import zlib

    from triton.runtime.autotuner import Autotuner

    def _bench(self, *args, config, **meta):
        # Stable across processes (unlike hash()), so replay picks the same config.
        args = {**(self.nargs or {}), **meta}
        key = tuple(args[k] for k in self.keys if k in args and not isinstance(args[k], torch.Tensor))
        text = repr((sorted(config.all_kwargs().items()), key, self.base_fn.__name__))
        return [float(zlib.crc32(text.encode()))] * 3

    Autotuner._bench = _bench


def _patch_float_downcast() -> None:
    """Round float downcasts to nearest-even, as GPUs do.

    The interpreter's _convert_float truncates when no rounding mode is given
    (every fp32 -> bf16 cast and the bf16 arithmetic above), and its
    round-to-nearest-even adds the rounding bit without carrying into the
    exponent and without ties-to-even: fp32 31.08 -> fp8 e4m3 gave 16, not
    32. Downcasts between dtypes PyTorch has are done with PyTorch's correctly
    rounded conversion instead; fp8 results saturate to the largest finite
    value, as Triton's NVIDIA lowering (cvt.rn.satfinite) does. Explicit
    round-toward-zero casts keep the interpreter's truncation.
    """
    import triton.language as tl
    from triton._C.libtriton import ir
    from triton.runtime import interpreter

    original = interpreter._convert_float
    torch_dtypes = {
        tl.float32: torch.float32,
        tl.float16: torch.float16,
        tl.bfloat16: torch.bfloat16,
        tl.float8e4nv: torch.float8_e4m3fn,
        tl.float8e5: torch.float8_e5m2,
    }
    int_views = {32: (np.int32, torch.int32), 16: (np.int16, torch.int16), 8: (np.int8, torch.int8)}
    rtz = getattr(ir.ROUNDING_MODE, "RTZ", None)

    def convert(input, input_dtype, output_dtype, rounding_mode):
        src_t, dst_t = torch_dtypes.get(input_dtype), torch_dtypes.get(output_dtype)
        downcast = (
            src_t is not None
            and dst_t is not None
            and (output_dtype.fp_mantissa_width < input_dtype.fp_mantissa_width or output_dtype.primitive_bitwidth < input_dtype.primitive_bitwidth)
        )
        if not downcast or (rtz is not None and rounding_mode == rtz):
            return original(input, input_dtype, output_dtype, rounding_mode)
        arr = np.asarray(input)
        np_int, torch_int = int_views[input_dtype.primitive_bitwidth]
        bits = np.frombuffer(np.ascontiguousarray(arr).tobytes(), dtype=np_int).copy()
        values = torch.from_numpy(bits).view(src_t)
        if output_dtype.primitive_bitwidth == 8:
            limit = torch.finfo(dst_t).max
            values = values.to(torch.float32).clamp(-limit, limit)
        out = values.to(dst_t)
        out_np_int, out_torch_int = int_views[output_dtype.primitive_bitwidth]
        out_uint = getattr(np, f"uint{output_dtype.primitive_bitwidth}")
        return out.view(out_torch_int).numpy().view(out_uint).reshape(arr.shape)

    interpreter._convert_float = convert


def _patch_nested_calls() -> None:
    """Patch triton.language once per launch, not once per helper call.

    The interpreter swaps every ``tl`` builtin for an interpreted one when a
    launch starts, and again each time a kernel calls another @triton.jit
    function, wrapping the previous wrappers one level deeper every time and
    scanning the whole module on each call. A kernel with one helper spent
    about half its run time there. The swap is on the shared ``tl`` module,
    so inside a launch a helper call finds it already done.
    """
    import inspect

    import triton.language as tl
    from triton.runtime import interpreter

    original = interpreter._patch_lang
    state: dict = {"langs": None}
    lang_cache: dict = {}

    class _Done:
        def restore(self) -> None:
            pass

    def langs_of(fn) -> frozenset:
        g = fn.__globals__
        found = lang_cache.get(id(g))
        if found is None:
            found = frozenset(id(v) for v in g.values() if inspect.ismodule(v) and (v is tl or v is tl.core))
            lang_cache[id(g)] = found
        return found

    def patch_lang(fn):
        langs = langs_of(fn)
        if state["langs"] is not None:
            if langs and langs <= state["langs"]:
                return _Done()
            state["langs"] = state["langs"] | langs
            return original(fn)
        scope = original(fn)
        state["langs"] = langs
        restore = scope.restore

        def restore_and_end():
            state["langs"] = None
            restore()

        scope.restore = restore_and_end
        return scope

    interpreter._patch_lang = patch_lang


# --- FlagGems ------------------------------------------------------------------
# FlagGems wraps its kernels in its own launcher (LibEntry), tuner (LibTuner)
# and code generator (pointwise_dynamic). All three expect real JITFunction
# objects: they read .cache_key, .params and .arg_names, compile through
# JITFunction.run and cache the compiled binaries. Under the interpreter,
# triton.jit returns an InterpretedFunction instead, so `import flag_gems`
# failed. It also picks a vendor by probing for a GPU, and finds none.


def _patch_bool_ops() -> None:
    """Make `and`/`or` on tensors elementwise, as the compiler does.

    Triton compiles `mask = row_mask and col_mask` to logical_and of the two
    tensors (with a deprecation warning). The interpreter runs Python's own
    `and`, which tests the truth of the whole first tensor and returns one of
    the operands, so the other mask is silently dropped (FlagGems' amax and
    argmin kernels then load past the end of their input, but only here).
    Operands that are not tensors short-circuit as in the compiler.
    """
    import ast

    import triton.language as tl
    from triton.runtime import interpreter

    def boolop(op, *operands):
        tensors = []
        value = None
        for thunk in operands:
            value = thunk()
            if isinstance(value, tl.tensor):
                tensors.append(value)
                continue
            if op == "and" and not value:
                return value
            if op == "or" and value:
                return value
        if not tensors:
            return value
        result = tensors[0]
        for t in tensors[1:]:
            result = result.logical_and(t) if op == "and" else result.logical_or(t)
        return result

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        op = "and" if isinstance(node.op, ast.And) else "or"
        thunks = [
            ast.Lambda(
                args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=value,
            )
            for value in node.values
        ]
        call = ast.Call(
            func=ast.Name(id="_gkf_boolop", ctx=ast.Load()), args=[ast.Constant(value=op), *thunks], keywords=[]
        )
        return ast.copy_location(call, node)

    interpreter._gkf_boolop = boolop
    interpreter.ASTTransformer.visit_BoolOp = visit_BoolOp


def _in_flag_gems_file(filename: str) -> bool:
    return f"{os.sep}flag_gems{os.sep}" in filename or f"{os.sep}.flaggems{os.sep}" in filename


def _is_flag_gems(fn) -> bool:
    module = getattr(fn, "__module__", "") or ""
    filename = getattr(getattr(fn, "__code__", None), "co_filename", "") or ""
    return (
        module.startswith(("flag_gems", "_gen_module_"))
        or f"{os.sep}flag_gems{os.sep}" in filename
        or f"{os.sep}.flaggems{os.sep}" in filename
    )


def _patch_flag_gems() -> None:
    import importlib.abc
    import importlib.util
    import sys

    import triton
    from triton.runtime import interpreter
    from triton.runtime import jit as jit_module
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.jit import JITFunction

    # The "arm" vendor is FlagGems' CPU backend: it detects no device and
    # uses the generic ops. Targets call flag_gems.ops directly, so the
    # vendor's own op registry does not change which kernels run.
    if not torch.cuda.is_available():
        os.environ.setdefault("GEMS_VENDOR", "arm")

    class InterpretedJITFunction(InterpretedFunction, JITFunction):
        """A JITFunction (for FlagGems' wrappers) whose launches run in the interpreter."""

        __name__ = None  # InterpretedFunction's read-only property; JITFunction sets it

        def __init__(self, fn, **kwargs):
            JITFunction.__init__(self, fn, **kwargs)
            InterpretedFunction.__init__(self, fn, **kwargs)

        @property
        def cache_key(self):
            # JITFunction's key walks the callees, which are InterpretedFunctions here.
            import hashlib

            return hashlib.sha256((self._fn_name + self.src).encode()).hexdigest()

        run = InterpretedFunction.run
        __call__ = InterpretedFunction.__call__

        def __getitem__(self, grid):
            return lambda *args, **kwargs: self.run(*args, grid=grid, warmup=False, **kwargs)

    original_jit = triton.jit
    if getattr(original_jit, "_gkf_flag_gems", False):
        return

    # Compiled kernels see `x.type.element_ty` as a constexpr, so FlagGems
    # reads `.value` from it; the interpreter hands over the dtype itself.
    if not hasattr(triton.language.dtype, "value"):
        triton.language.dtype.value = property(lambda self: self)

    def jit(fn=None, **kwargs):
        def decorator(f):
            if _is_flag_gems(f):
                return InterpretedJITFunction(f, **kwargs)
            return original_jit(f, **kwargs)

        return decorator(fn) if fn is not None else decorator

    jit._gkf_flag_gems = True
    triton.jit = jit_module.jit = jit

    # pointwise_dynamic hands kernels StridedBuffer views (base tensor, own
    # shape, strides and offset, possibly negative strides). The kernel only
    # needs the address; the interpreter only needs a tensor on the same
    # storage at that address to copy the storage.
    original_unwrap = interpreter._unwrap_tensor

    def _unwrap_tensor(t):
        base = getattr(t, "_base", None)
        if isinstance(base, torch.Tensor) and not isinstance(t, torch.Tensor):
            itemsize = base.element_size()
            offset = (t.data_ptr() - base.untyped_storage().data_ptr()) // itemsize
            return base.new_empty(0).set_(base.untyped_storage(), offset, (1,), (1,))
        return original_unwrap(t)

    interpreter._unwrap_tensor = _unwrap_tensor

    def patch_libentry(module) -> None:
        # Launch through the wrapped tuner or kernel each time instead of
        # caching compiled binaries, and pick configs with the patched
        # Autotuner.run (stable per-case choice, no benchmarking).
        from triton.runtime.autotuner import Autotuner

        def tuner_run(self, *args, **kwargs):
            # LibTuner keeps picks in an on-disk ConfigCache; Autotuner.run
            # (and gpu_kernel_fuzz.tuning, which re-picks per case) want a dict.
            if not isinstance(self.cache, dict):
                self.cache = {}
            return Autotuner.run(self, *args, **kwargs)

        module.LibEntry.run = lambda self, *args, **kwargs: self.fn.run(*args, **kwargs)
        module.LibTuner.run = tuner_run

    class _AfterImport(importlib.abc.MetaPathFinder):
        hooks = {"flag_gems.utils.libentry": patch_libentry}

        def find_spec(self, name, path, target=None):
            if name not in self.hooks:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_module, hook = spec.loader.exec_module, self.hooks[name]

            def run_and_patch(module):
                exec_module(module)
                hook(module)

            spec.loader.exec_module = run_and_patch
            return spec

    _patch_flag_gems_cuda_queries()

    if "flag_gems.utils.libentry" in sys.modules:
        patch_libentry(sys.modules["flag_gems.utils.libentry"])
    else:
        sys.meta_path.insert(0, _AfterImport())


def _patch_flag_gems_cuda_queries() -> None:
    """Answer FlagGems' torch.cuda device queries when there is no GPU.

    FlagGems' launch heuristics size grids from the SM count
    (torch.cuda.get_device_properties(...).multi_processor_count) whatever
    the vendor. Without CUDA these raise "Torch not compiled with CUDA
    enabled". Calls made from FlagGems code get the same A100 numbers as the
    stand-in Triton driver above; every other caller gets PyTorch's answer.
    """
    import sys

    if torch.cuda.is_available():
        return
    props = SimpleNamespace(
        name="NVIDIA A100-SXM4-80GB (gpu-kernel-fuzz CPU stand-in)",
        major=8,
        minor=0,
        multi_processor_count=108,
        total_memory=80 * 1024**3,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=166912,
        shared_memory_per_multiprocessor=167936,
        max_threads_per_multi_processor=2048,
        regs_per_multiprocessor=65536,
        warp_size=32,
        L2_cache_size=40 * 1024**2,
        gcnArchName="",
    )
    answers = {
        "current_device": lambda *a, **k: 0,
        "get_device_properties": lambda *a, **k: props,
        "get_device_capability": lambda *a, **k: (8, 0),
        "get_device_name": lambda *a, **k: props.name,
        "device_count": lambda *a, **k: 1,
    }
    for name, answer in answers.items():
        original = getattr(torch.cuda, name)
        if getattr(original, "_gkf_flag_gems", False):
            continue

        def query(*args, _original=original, _answer=answer, **kwargs):
            frame = sys._getframe(1)
            caller = frame.f_globals.get("__name__", "")
            # Vendor modules load under their own names (_nvidia.heuristics_config_utils).
            if caller.startswith(("flag_gems", "_gen_module_")) or _in_flag_gems_file(frame.f_code.co_filename):
                return _answer(*args, **kwargs)
            return _original(*args, **kwargs)

        query._gkf_flag_gems = True
        setattr(torch.cuda, name, query)


def install() -> bool:
    """Patch the interpreter if TRITON_INTERPRET=1. Returns whether it is active."""
    global _installed
    if os.environ.get("TRITON_INTERPRET") != "1":
        return False
    if not _installed:
        _patch_libdevice()
        _patch_float_args()
        _patch_bfloat16_math()
        _patch_float_downcast()
        _patch_float_upcast()
        _patch_range()
        _patch_builtin_range()
        _patch_comparison_dtype()
        _patch_builtin_aliases()
        _patch_driver()
        _patch_autotune()
        _patch_nested_calls()
        _patch_bool_ops()
        _patch_flag_gems()
        _installed = True
    return True
