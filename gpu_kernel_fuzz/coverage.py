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
- ("select", file, line, pattern): the same three patterns for the condition
  of each tl.where, the kernel's data-dependent branch (clamps, ignored
  labels, causal masks).

The tracer also collects the size dictionary: integers the kernels use as
block, chunk or fused-size limits, taken from the literals of the traced
files and from the constexpr arguments of each launch. The generator aims
dimension sizes at and around them (generate.sample_dim).

Tracing uses sys.monitoring where Python has it (3.12+): line events are
switched on only for project code, so the interpreter's own machinery runs
at full speed. Older Pythons fall back to sys.settrace.

Only project code is traced: files under Triton, torch, numpy, the Python
standard library and this package are skipped. GPU runs get no features;
the fuzzer then falls back to input-class keys (see corpus.py).
"""

from __future__ import annotations

import ast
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


_MON_TOOL: Optional[int] = None
_mon_checked = False


def _monitoring_tool() -> Optional[int]:
    """Claim a sys.monitoring tool id once per process (None: use sys.settrace)."""
    global _MON_TOOL, _mon_checked
    if _mon_checked:
        return _MON_TOOL
    _mon_checked = True
    mon = getattr(sys, "monitoring", None)
    if mon is None or os.environ.get("GKF_SETTRACE") == "1":
        return None
    for tool in (3, 4, mon.COVERAGE_ID):
        try:
            mon.use_tool_id(tool, "gpu-kernel-fuzz")
        except ValueError:
            continue
        _MON_TOOL = tool
        break
    return _MON_TOOL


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
        # Integer constexpr arguments of the launches seen (memcheck fills it).
        self.constants: set[int] = set()
        self._parsed: set[str] = set()
        self._source_ints: set[int] = set()
        # sys.monitoring state: code objects with line events on, and one
        # [previous line, arc counts] entry per running frame of each.
        self._mon_codes: set = set()
        self._stacks: dict = {}

    def sizes(self) -> list[int]:
        """The size dictionary: launch constants plus integer literals of the kernel files."""
        for filename in {f for f, _ in self.launched} - self._parsed:
            self._parsed.add(filename)
            try:
                with open(filename, encoding="utf-8", errors="replace") as fh:
                    tree = ast.parse(fh.read())
            except (OSError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and type(node.value) is int and 4 <= node.value <= (1 << 20):
                    self._source_ints.add(node.value)
        return sorted(self._source_ints | {c for c in self.constants if 4 <= c <= (1 << 20)})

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
    def _enter(self, code) -> str:
        """Note a traced function starting; returns "kernel" or "host"."""
        where = "kernel" if self._is_kernel(code) else "host"
        if where == "kernel":
            key = (code.co_filename, code.co_name)
            if key not in self.launched:
                self.launched.add(key)
                self.host_roots.add(_top_package_dir(code.co_filename))
        return where

    def _flush(self, code, where: str, counts: dict) -> None:
        filename = code.co_filename
        if where == "host" and not os.path.realpath(filename).startswith(tuple(self.host_roots)):
            return
        self.files.add(filename)
        features = self._features
        if features is not None:
            for arc, n in counts.items():
                features.add(("arc", where, filename, arc, hit_bucket(n)))

    def _global_trace(self, frame, event, arg):
        if event != "call":
            return None
        code = frame.f_code
        if code.co_name == "<module>" or not self._in_scope(code.co_filename):
            return None
        where = self._enter(code)
        counts: dict[tuple[int, int], int] = {}
        prev = [-code.co_firstlineno]  # negative: "entered the function"

        def local(frame, event, arg):
            if event == "line":
                arc = (prev[0], frame.f_lineno)
                counts[arc] = counts.get(arc, 0) + 1
                prev[0] = frame.f_lineno
            elif event == "return":
                self._flush(code, where, counts)
                counts.clear()
            return local

        return local

    # sys.monitoring callbacks (Python 3.12+).
    def _mon_start(self, code, offset):
        stack = self._stacks.get(code)
        if stack is None:
            if code.co_name == "<module>" or not self._in_scope(code.co_filename):
                return sys.monitoring.DISABLE
            mon = sys.monitoring
            events = mon.events
            mon.set_local_events(
                _MON_TOOL, code, events.LINE | events.PY_RETURN | events.PY_YIELD | events.PY_RESUME
            )
            self._mon_codes.add(code)
            stack = self._stacks[code] = []
        stack.append([-code.co_firstlineno, {}, self._enter(code)])
        return None

    def _mon_line(self, code, line):
        stack = self._stacks.get(code)
        if stack:
            top = stack[-1]
            arc = (top[0], line)
            counts = top[1]
            counts[arc] = counts.get(arc, 0) + 1
            top[0] = line
        return None

    def _mon_exit(self, code, offset, value):
        stack = self._stacks.get(code)
        if stack:
            _, counts, where = stack.pop()
            self._flush(code, where, counts)
        return None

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
        if op == "select":
            features.add(("select", site[0], site[1], pattern))
        else:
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
        if _monitoring_tool() is not None:
            mon = sys.monitoring
            events = mon.events
            self._stacks = {}
            for event, callback in (
                (events.PY_START, self._mon_start),
                (events.PY_RESUME, self._mon_start),
                (events.LINE, self._mon_line),
                (events.PY_RETURN, self._mon_exit),
                (events.PY_UNWIND, self._mon_exit),
                (events.PY_YIELD, self._mon_exit),
            ):
                mon.register_callback(_MON_TOOL, event, callback)
            mon.set_events(_MON_TOOL, events.PY_START | events.PY_UNWIND)
            try:
                yield features
            finally:
                mon.set_events(_MON_TOOL, 0)
                for code in self._mon_codes:
                    mon.set_local_events(_MON_TOOL, code, 0)
                # Frames still running (the caller of collect) never return
                # inside the block: count what they ran so far.
                for code, stack in self._stacks.items():
                    for _, counts, where in stack:
                        self._flush(code, where, counts)
                self._mon_codes = set()
                self._stacks = {}
                restore()
                self._features = None
            return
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
        orig_select = InterpreterBuilder.create_select
        tracer = self

        def create_select(builder, cond, lhs, rhs):
            tracer._record_mask("select", cond.data)
            return orig_select(builder, cond, lhs, rhs)

        def create_masked_load(builder, ptrs, mask, *args, **kwargs):
            tracer._record_mask("load", mask.data)
            return orig_load(builder, ptrs, mask, *args, **kwargs)

        def create_masked_store(builder, ptrs, value, mask, *args, **kwargs):
            tracer._record_mask("store", mask.data)
            return orig_store(builder, ptrs, value, mask, *args, **kwargs)

        InterpreterBuilder.create_masked_load = create_masked_load
        InterpreterBuilder.create_masked_store = create_masked_store
        InterpreterBuilder.create_select = create_select

        def restore():
            InterpreterBuilder.create_masked_load = orig_load
            InterpreterBuilder.create_masked_store = orig_store
            InterpreterBuilder.create_select = orig_select

        return restore

    # -- reporting -----------------------------------------------------------
    def kernel_roots(self) -> list[str]:
        """Top-level package directory of every kernel that ran."""
        return sorted({_top_package_dir(f).rstrip(os.sep) for f, _ in self.launched})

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


def kernel_line_hits(features: set) -> dict[str, set[int]]:
    """Kernel source lines that ran, per file."""
    out: dict[str, set[int]] = {}
    for f in features:
        if f[0] == "arc" and f[1] == "kernel" and f[3][1] > 0:
            out.setdefault(f[2], set()).add(f[3][1])
    return out


def summarize(features: set) -> dict[str, int]:
    kernel_lines = {(f[2], f[3][1]) for f in features if f[0] == "arc" and f[1] == "kernel"}
    host_lines = {(f[2], f[3][1]) for f in features if f[0] == "arc" and f[1] == "host"}
    return {
        "features": len(features),
        "kernel_lines": len(kernel_lines),
        "kernel_arcs": len({f[2:4] for f in features if f[0] == "arc" and f[1] == "kernel"}),
        "host_lines": len(host_lines),
        "mask_patterns": sum(1 for f in features if f[0] == "mask"),
        "select_patterns": sum(1 for f in features if f[0] == "select"),
    }
