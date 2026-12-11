"""Coverage feedback for kernels that run under Triton's CPU interpreter.

With TRITON_INTERPRET=1, a @triton.jit kernel body runs as ordinary Python,
once per program id, and tl.* calls become numpy operations. That lets the
fuzzer see what each case exercised, the way a coverage-guided fuzzer does
for ordinary code. A case yields a set of hashable "features":

- ("arc", where, file, (prev_line, line), hits): a line-to-line transition
  inside a kernel ("kernel") or inside the project's host code ("host"),
  such as the Python wrapper that picks a block size and which kernel to
  launch. `hits` is an AFL-style bucket of how many times the transition
  ran in one call, so loop trip counts (0, 1, 2, 3, 4-7, ...) are distinct.
- ("mask", op, file, line, pattern): for each tl.load / tl.store site, whether
  the mask was all-true ("full"), mixed ("partial") or all-false ("empty").
  Under the interpreter a mask is an array operation rather than a branch,
  so line coverage alone cannot tell a full tile from a ragged tail tile,
  which is where masking bugs live.

Only project code is traced: files under Triton, torch, numpy, the Python
standard library and this package are skipped. GPU runs get no features;
the fuzzer then falls back to input-class keys (see corpus.py).
"""

from __future__ import annotations

import os
import sys
import sysconfig
import types
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np

Feature = tuple


def interpreter_active() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def hit_bucket(n: int) -> int:
    """AFL-style hit-count buckets: 1, 2, 3, 4-7, 8-15, 16-31, 32-127, 128+."""
    if n <= 3:
        return n
    for bound in (8, 16, 32, 128):
        if n < bound:
            return bound // 2 if bound <= 32 else 32
    return 128


def _module_root(name: str) -> Optional[str]:
    mod = sys.modules.get(name)
    path = getattr(mod, "__file__", None)
    return os.path.dirname(os.path.realpath(path)) + os.sep if path else None


def _package_roots() -> tuple[str, ...]:
    roots = {os.path.dirname(os.path.realpath(__file__)) + os.sep}
    for name in ("triton", "torch", "numpy"):
        root = _module_root(name)
        if root:
            roots.add(root)
    return tuple(sorted(roots))


def _stdlib_roots() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    return tuple({os.path.realpath(paths[k]) + os.sep for k in ("stdlib", "platstdlib") if paths.get(k)})


def _site_roots() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    roots = {os.path.realpath(paths[k]) + os.sep for k in ("purelib", "platlib") if paths.get(k)}
    try:
        import site

        roots.update(os.path.realpath(p) + os.sep for p in site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    return tuple(roots)


def _top_package_dir(filename: str) -> str:
    """The outermost package directory containing `filename`."""
    d = os.path.dirname(os.path.realpath(filename))
    while os.path.exists(os.path.join(os.path.dirname(d), "__init__.py")):
        d = os.path.dirname(d)
    return d + os.sep


class CoverageTracer:
    """Collects interpreter coverage features for one case at a time."""

    def __init__(self, roots: tuple[str, ...] = ()) -> None:
        # Host code is traced only under these roots: the directory of the
        # target's own Python file, plus each top-level package that defines
        # a kernel that ran. That keeps lazy imports and unrelated libraries
        # out of the signal.
        self.host_roots: set[str] = {os.path.realpath(r) + os.sep for r in roots}
        self.package_roots = _package_roots()
        self.stdlib_roots = _stdlib_roots()
        self.site_roots = _site_roots()
        self._scope: dict[str, bool] = {}
        self._kernel_codes: set = set()
        self._kernel_fn_count = -1
        self._features: Optional[set] = None
        # Kernel functions seen running, by (file, name), for the report.
        self.launched: set[tuple[str, str]] = set()
        self.files: set[str] = set()

    # -- scope ---------------------------------------------------------------
    def _in_scope(self, filename: str) -> bool:
        """Project code only: not Triton/torch/numpy/this package/stdlib."""
        cached = self._scope.get(filename)
        if cached is None:
            real = os.path.realpath(filename)
            if filename.startswith("<") or real.startswith(self.package_roots):
                cached = False
            elif real.startswith(self.stdlib_roots) and not real.startswith(self.site_roots):
                cached = False
            else:
                cached = True
            self._scope[filename] = cached
        return cached

    def _refresh_kernel_codes(self) -> None:
        try:
            from triton.runtime.interpreter import InterpretedFunction
        except Exception:  # noqa: BLE001
            return
        fns = InterpretedFunction.rewritten_fn
        if len(fns) != self._kernel_fn_count:
            self._kernel_fn_count = len(fns)
            self._kernel_codes = {getattr(f, "__code__", None) for f in fns.values()} - {None}

    def _is_kernel(self, code) -> bool:
        if code not in self._kernel_codes:
            self._refresh_kernel_codes()
        return code in self._kernel_codes

    # -- tracing -------------------------------------------------------------
    def _global_trace(self, frame, event, arg):
        if event != "call":
            return None
        code = frame.f_code
        if code.co_name == "<module>" or not self._in_scope(code.co_filename):
            return None
        features = self._features
        where = "kernel" if self._is_kernel(code) else "host"
        filename = code.co_filename
        if where == "kernel":
            if (filename, code.co_name) not in self.launched:
                self.launched.add((filename, code.co_name))
                self.host_roots.add(_top_package_dir(filename))
        counts: dict[tuple[int, int], int] = {}
        prev = [-code.co_firstlineno]  # negative: "entered the function"

        def local(frame, event, arg):
            if event == "line":
                arc = (prev[0], frame.f_lineno)
                counts[arc] = counts.get(arc, 0) + 1
                prev[0] = frame.f_lineno
            elif event == "return":
                if where == "host" and not os.path.realpath(filename).startswith(tuple(self.host_roots)):
                    return local
                self.files.add(filename)
                if features is not None:
                    for arc, n in counts.items():
                        features.add(("arc", where, filename, arc, hit_bucket(n)))
            return local

        return local

    def _record_mask(self, op: str, mask) -> None:
        features = self._features
        if features is None:
            return
        m = np.asarray(mask)
        pattern = "full" if m.all() else ("empty" if not m.any() else "partial")
        frame = sys._getframe(2)
        while frame is not None and not self._is_kernel(frame.f_code):
            frame = frame.f_back
        site = (frame.f_code.co_filename, frame.f_lineno) if frame is not None else ("?", 0)
        features.add(("mask", op, site[0], site[1], pattern))

    @contextmanager
    def collect(self) -> Iterator[set]:
        """Trace the enclosed code; yields the set that receives its features."""
        features: set = set()
        if not interpreter_active():
            yield features
            return
        self._features = features
        restore = self._patch_builder()
        previous = sys.gettrace()
        sys.settrace(self._global_trace)
        try:
            yield features
        finally:
            sys.settrace(previous)
            restore()
            self._features = None

    def _patch_builder(self):
        try:
            from triton.runtime.interpreter import InterpreterBuilder
        except Exception:  # noqa: BLE001 - other Triton versions: no mask signal
            return lambda: None
        orig_load = InterpreterBuilder.create_masked_load
        orig_store = InterpreterBuilder.create_masked_store
        tracer = self

        def create_masked_load(builder, ptrs, mask, *args, **kwargs):
            tracer._record_mask("load", mask.data)
            return orig_load(builder, ptrs, mask, *args, **kwargs)

        def create_masked_store(builder, ptrs, value, mask, *args, **kwargs):
            tracer._record_mask("store", mask.data)
            return orig_store(builder, ptrs, value, mask, *args, **kwargs)

        InterpreterBuilder.create_masked_load = create_masked_load
        InterpreterBuilder.create_masked_store = create_masked_store

        def restore():
            InterpreterBuilder.create_masked_load = orig_load
            InterpreterBuilder.create_masked_store = orig_store

        return restore

    # -- reporting -----------------------------------------------------------
    def unlaunched_kernels(self) -> list[str]:
        """@triton.jit functions defined next to a kernel that ran, but never run themselves."""
        defined: set[tuple[str, str]] = set()
        files = {os.path.realpath(f) for f, _ in self.launched}
        for mod in list(sys.modules.values()):
            path = getattr(mod, "__file__", None)
            if not path or os.path.realpath(path) not in files:
                continue
            for obj in list(vars(mod).values()):
                if not type(obj).__module__.startswith("triton"):
                    continue
                fn = obj
                for _ in range(5):  # unwrap Autotuner / Heuristics / JIT wrappers
                    if isinstance(fn, types.FunctionType) or not hasattr(fn, "fn"):
                        break
                    fn = fn.fn
                if isinstance(fn, types.FunctionType):
                    defined.add((os.path.realpath(fn.__code__.co_filename), fn.__name__))
        launched = {(os.path.realpath(f), n) for f, n in self.launched}
        return sorted(f"{os.path.basename(f)}:{n}" for f, n in defined - launched)


def summarize(features: set) -> dict[str, int]:
    kernel_lines = {(f[2], f[3][1]) for f in features if f[0] == "arc" and f[1] == "kernel"}
    host_lines = {(f[2], f[3][1]) for f in features if f[0] == "arc" and f[1] == "host"}
    return {
        "features": len(features),
        "kernel_lines": len(kernel_lines),
        "kernel_arcs": len({f[2:4] for f in features if f[0] == "arc" and f[1] == "kernel"}),
        "host_lines": len(host_lines),
        "mask_patterns": sum(1 for f in features if f[0] == "mask"),
    }
