"""Memory and race checks for kernels that run under Triton's CPU interpreter.

A GPU kernel that reads past a buffer, or two programs of one launch that
write the same element, usually still returns plausible numbers. On a GPU
those bugs need Compute Sanitizer (``run --sanitize``). Under the interpreter
every ``tl.load`` / ``tl.store`` is a Python call on arrays of addresses, so
both can be checked exactly, on every case, on a CPU runner:

- ``out_of_bounds``: an unmasked lane of a load, store or atomic touches an
  address outside every tensor the launch was given. The span of a tensor is
  its own view (first to last element), not its whole storage. The access is
  dropped (a load yields its ``other`` value), so the interpreter does not
  read garbage or crash, and the case is reported.
- ``data_race``: within one launch, two different program ids store different
  values to one address, or one program loads an address another program
  stores. The interpreter runs programs one after another, so such a launch
  looks deterministic here; on a GPU its result depends on timing. Atomic
  operations are meant to be shared and are not counted.

``watch()`` turns the checks on for one case and yields the list that
receives its violations. Launch arguments also feed ``constants()``: the
integer constexpr arguments a kernel was launched with (block sizes, chunk
sizes), which the generator aims sizes at (see generate.py).
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

# Stop recording addresses for the race check after this many elements per
# launch (the bounds check always runs).
MAX_TRACKED = 1 << 23

_installed = False
_violations: Optional[list] = None
_launch: Optional["_Launch"] = None
# Integer launch arguments seen while watching, for the size dictionary.
_constants: Optional[set] = None
_PACKAGE_DIR = os.path.dirname(os.path.realpath(__file__)) + os.sep


def _as_u64(v: "np.ndarray") -> "np.ndarray":
    """Raw element bytes (a void array, itemsize <= 8) as uint64 values."""
    size = v.dtype.itemsize
    raw = np.zeros((v.size, 8), dtype=np.uint8)
    raw[:, :size] = v.view(np.uint8).reshape(-1, size)
    return raw.view(np.uint64).reshape(-1)


@dataclass
class Violation:
    kind: str  # "out_of_bounds" | "data_race"
    detail: str


@dataclass
class _Region:
    name: str
    lo: int
    hi: int  # one past the last byte of the view
    itemsize: int
    shape: tuple
    dtype: str


def _tensor_span(t) -> Optional[tuple[int, int]]:
    """Byte span [lo, hi) of the elements a tensor view can address."""
    try:
        if t.device.type != "cpu":
            return None
        itemsize = t.element_size()
        base = t.data_ptr()
        if t.numel() == 0:
            return base, base
        if any(st == 0 and n > 1 for n, st in zip(t.shape, t.stride())) and hasattr(t, "untyped_storage"):
            # A stride-0 view (expand, or FlagGems' restride_dim for gather
            # and scatter) is a base pointer, not the memory the kernel may
            # touch: the kernel adds its own offsets along that dim. Allow
            # the whole storage.
            storage = t.untyped_storage()
            return storage.data_ptr(), storage.data_ptr() + storage.nbytes()
        lo = hi = 0
        for n, s in zip(t.shape, t.stride()):
            step = (n - 1) * s * itemsize
            if step < 0:
                lo += step
            else:
                hi += step
        return base + lo, base + hi + itemsize
    except Exception:  # noqa: BLE001 - not a plain tensor
        return None


def _collect(name: str, arg, out: list, unknown: list) -> None:
    if isinstance(arg, (tuple, list)):
        for i, a in enumerate(arg):
            _collect(f"{name}[{i}]", a, out, unknown)
        return
    base = getattr(arg, "base", None)
    if base is not None and hasattr(base, "data_ptr") and not hasattr(arg, "data_ptr"):
        arg = base  # TensorDescriptor
    if not hasattr(arg, "data_ptr"):
        return
    span = _tensor_span(arg)
    if span is None:
        unknown.append(name)
        return
    out.append(_Region(name, span[0], span[1], arg.element_size(), tuple(arg.shape), str(arg.dtype).replace("torch.", "")))


class _Launch:
    """One kernel launch: the tensors it was given and what its programs touched."""

    def __init__(self, kernel: str, regions: list[_Region], builder) -> None:
        self.kernel = kernel
        self.regions = sorted(regions, key=lambda r: r.lo)
        # Merged spans, for the membership test.
        starts: list[int] = []
        ends: list[int] = []
        for r in self.regions:
            if r.hi <= r.lo:
                continue
            if starts and r.lo <= ends[-1]:
                ends[-1] = max(ends[-1], r.hi)
            else:
                starts.append(r.lo)
                ends.append(r.hi)
        self.starts = np.array(starts, dtype=np.uint64)
        self.ends = np.array(ends, dtype=np.uint64)
        self.builder = builder
        self.stores: list[tuple[int, np.ndarray, object, object]] = []
        self.loads: list[tuple[int, np.ndarray]] = []
        self.tracked = 0
        self.reported: set[str] = set()

    # -- bounds ---------------------------------------------------------------
    def pid(self) -> tuple[int, tuple]:
        idx = getattr(self.builder, "grid_idx", None) or (0, 0, 0)
        dim = getattr(self.builder, "grid_dim", None) or (1, 1, 1)
        idx = tuple(_as_int(v) for v in idx)
        dim = tuple(_as_int(v, 1) for v in dim)
        return idx[0] + dim[0] * (idx[1] + dim[1] * idx[2]), idx

    def check(self, op: str, ptrs, mask, value=None):
        """Bounds-check one access; returns the mask to use (narrowed if needed)."""
        p = np.asarray(ptrs.data)
        m = np.asarray(mask.data).astype(bool, copy=False) if mask is not None else np.ones(p.shape, dtype=bool)
        if p.shape != m.shape:
            p, m = np.broadcast_arrays(p, m)
        full = bool(m.all())
        sel = p.reshape(-1) if full else p[m]
        if sel.size == 0:
            return None
        sel = sel.astype(np.uint64, copy=False)
        try:
            size = max(1, ptrs.dtype.element_ty.primitive_bitwidth // 8)
        except Exception:  # noqa: BLE001
            size = 1
        lo, hi = int(sel.min()), int(sel.max())
        new_mask = None
        ok_all = False
        if len(self.starts):
            i = int(np.searchsorted(self.starts, np.uint64(lo), side="right")) - 1
            ok_all = i >= 0 and hi + size <= int(self.ends[i])
        if not ok_all:
            if len(self.starts):
                idx = np.searchsorted(self.starts, sel, side="right").astype(np.int64) - 1
                ok = (idx >= 0) & (sel + np.uint64(size) <= self.ends[np.clip(idx, 0, None)])
            else:
                ok = np.zeros(sel.shape, dtype=bool)
            if not ok.all():
                self._report_oob(op, sel[~ok], size)
                new_mask = np.array(m, dtype=bool, copy=True)
                if full:
                    new_mask = ok.reshape(p.shape).copy()
                else:
                    new_mask[m] = ok
                sel = sel[ok]
        if op in ("load", "store") and sel.size and self.tracked < MAX_TRACKED:
            self.tracked += sel.size
            pid = self.pid()[0]
            if op == "load":
                self.loads.append((pid, sel))
            else:
                keep = None if new_mask is None and full else (new_mask if new_mask is not None else m)
                self.stores.append((pid, sel, value, keep))
        return new_mask

    def _where(self, addr: int) -> str:
        """Describe an address relative to the nearest tensor argument."""
        best = None
        for r in self.regions:
            if addr >= r.hi:
                dist, text = addr - r.hi, "past the end of"
            elif addr < r.lo:
                dist, text = r.lo - addr, "before the start of"
            else:
                return f"inside '{r.name}' (shape {r.shape}, {r.dtype}), element {(addr - r.lo) // r.itemsize} of its span"
            n = dist // r.itemsize + (1 if text.startswith("past") else 0)
            if best is None or dist < best[0]:
                best = (dist, f"{max(1, n)} element(s) {text} '{r.name}' (shape {r.shape}, {r.dtype})")
        return best[1] if best else "no tensor argument"

    def _report_oob(self, op: str, bad: np.ndarray, size: int) -> None:
        site = _kernel_site()
        key = f"{op}@{site}"
        if key in self.reported or _violations is None:
            return
        self.reported.add(key)
        verb = {"load": "loads", "store": "stores", "atomic": "atomically updates"}[op]
        _violations.append(
            Violation(
                "out_of_bounds",
                f"{self.kernel} ({site}) {verb} {bad.size} element(s) outside every tensor it was given; "
                f"the first is {self._where(int(bad.min()))}; program id {self.pid()[1]}",
            )
        )

    # -- races ----------------------------------------------------------------
    def finish(self) -> None:
        if _violations is None or not self.stores:
            return
        pids = {pid for pid, *_ in self.stores}
        if len(pids) > 1 and self._intervals_overlap():
            self._check_write_write()
        self._check_read_write()

    def _intervals_overlap(self) -> bool:
        span: dict[int, tuple[int, int]] = {}
        for pid, addrs, _, _ in self.stores:
            lo, hi = int(addrs.min()), int(addrs.max())
            if pid in span:
                lo, hi = min(lo, span[pid][0]), max(hi, span[pid][1])
            span[pid] = (lo, hi)
        ordered = sorted(span.values())
        return any(a[1] >= b[0] for a, b in zip(ordered, ordered[1:]))

    @staticmethod
    def _stored_values(addrs: np.ndarray, value, keep) -> Optional[np.ndarray]:
        """The stored elements as raw bytes per element (None: unknown)."""
        try:
            v = np.asarray(value.data)
            if keep is None:
                v = np.broadcast_to(v, (addrs.size,)) if v.size == 1 else v.reshape(-1)
            else:
                v = np.broadcast_to(v, keep.shape)[keep]
            if v.size != addrs.size:
                return None
            v = np.ascontiguousarray(v)
            return v.view(np.dtype((np.void, v.dtype.itemsize))).reshape(-1)
        except Exception:  # noqa: BLE001
            return None

    def _check_write_write(self) -> None:
        addrs = np.concatenate([a for _, a, _, _ in self.stores])
        pids = np.concatenate([np.full(a.size, pid, dtype=np.int64) for pid, a, _, _ in self.stores])
        order = np.argsort(addrs, kind="stable")
        addrs, pids = addrs[order], pids[order]
        clash = (addrs[1:] == addrs[:-1]) & (pids[1:] != pids[:-1])
        if not clash.any():
            return
        values = [self._stored_values(a, v, k) for _, a, v, k in self.stores]
        if all(v is not None for v in values):
            # One launch can store several dtypes (fp16 dx next to fp32 dw):
            # compare raw bytes widened to 8, since an address always holds
            # one tensor's dtype.
            vals = np.concatenate([_as_u64(v) for v in values])[order]
            clash &= vals[1:] != vals[:-1]
            if not clash.any():
                return  # every program writes the same value: benign
        i = int(np.argmax(clash))
        _violations.append(
            Violation(
                "data_race",
                f"{self.kernel}: {int(clash.sum())} element(s) are stored with different values by more than one program "
                f"of the same launch (for example programs {int(pids[i])} and {int(pids[i + 1])} both store "
                f"{self._where(int(addrs[i]))}); on a GPU the result depends on which program writes last",
            )
        )

    def _check_read_write(self) -> None:
        if not self.loads:
            return
        addrs = np.concatenate([a for _, a, _, _ in self.stores])
        pids = np.concatenate([np.full(a.size, pid, dtype=np.int64) for pid, a, _, _ in self.stores])
        addrs, first = np.unique(addrs, return_index=True)
        pids = pids[first]
        lo, hi = int(addrs[0]), int(addrs[-1])
        for pid, loaded in self.loads:
            if int(loaded.max()) < lo or int(loaded.min()) > hi:
                continue
            idx = np.clip(np.searchsorted(addrs, loaded), 0, len(addrs) - 1)
            clash = (addrs[idx] == loaded) & (pids[idx] != pid)
            if clash.any():
                i = int(np.argmax(clash))
                _violations.append(
                    Violation(
                        "data_race",
                        f"{self.kernel}: program {pid} loads {int(clash.sum())} element(s) that program "
                        f"{int(pids[idx[i]])} of the same launch stores (for example {self._where(int(loaded[i]))}); "
                        "on a GPU the loaded value depends on which program runs first",
                    )
                )
                return


def _kernel_site() -> str:
    """file:line of the kernel statement being interpreted."""
    frame = sys._getframe(1)
    triton_dir = None
    mod = sys.modules.get("triton")
    if mod is not None and getattr(mod, "__file__", None):
        triton_dir = os.path.dirname(os.path.realpath(mod.__file__)) + os.sep
    while frame is not None:
        real = os.path.realpath(frame.f_code.co_filename)
        if not real.startswith(_PACKAGE_DIR) and not (triton_dir and real.startswith(triton_dir)):
            return f"{os.path.basename(real)}:{frame.f_lineno}"
        frame = frame.f_back
    return "?"


@contextmanager
def watch(constants: Optional[set] = None) -> Iterator[list]:
    """Check every launch in the block; yields the list of Violations found."""
    global _violations, _constants
    previous = (_violations, _constants)
    found: list[Violation] = []
    _violations, _constants = (found if _installed else None), constants
    try:
        yield found
    finally:
        _violations, _constants = previous


def _as_int(value, default: int = 0) -> int:
    """A grid index or size as a plain int (grid lambdas can return wrapped values)."""
    for _ in range(4):
        if isinstance(value, (int, np.integer)):
            return int(value)
        if hasattr(value, "value"):  # tl.constexpr or an interpreter tensor
            value = value.value
        elif hasattr(value, "handle"):
            value = value.handle
        elif hasattr(value, "data"):
            value = np.asarray(value.data).reshape(-1)[0]
        else:
            break
    try:
        return int(value)
    except Exception:  # noqa: BLE001
        return default


def _note_constants(executor, args, kwargs) -> None:
    """Record the integer constexpr arguments of a launch (block and chunk sizes)."""
    if _constants is None:
        return
    constexprs = set(getattr(executor, "constexprs", ()))
    named = list(zip(executor.arg_names, args)) + list(kwargs.items())
    for name, value in named:
        if name in constexprs and isinstance(value, int) and not isinstance(value, bool) and 2 <= value <= (1 << 24):
            _constants.add(value)


def install() -> bool:
    """Wrap the interpreter's launch and memory operations (idempotent)."""
    global _installed
    if _installed:
        return True
    if os.environ.get("TRITON_INTERPRET") != "1":
        return False
    try:
        from triton.runtime.interpreter import GridExecutor, InterpreterBuilder, TensorHandle
        import triton.language as tl
    except Exception:  # noqa: BLE001 - other Triton versions: no checks
        return False

    original_call = GridExecutor.__call__
    original_load = InterpreterBuilder.create_masked_load
    original_store = InterpreterBuilder.create_masked_store
    original_rmw = InterpreterBuilder.create_atomic_rmw
    original_cas = InterpreterBuilder.create_atomic_cas

    def call(self, *args_dev, **kwargs):
        global _launch
        if _violations is None and _constants is None:
            return original_call(self, *args_dev, **kwargs)
        _note_constants(self, args_dev, kwargs)
        if _violations is None:
            return original_call(self, *args_dev, **kwargs)
        regions: list[_Region] = []
        unknown: list[str] = []
        for name, arg in list(zip(self.arg_names, args_dev)) + list(kwargs.items()):
            _collect(name, arg, regions, unknown)
        if unknown:  # a tensor whose memory we cannot see: do not guess
            return original_call(self, *args_dev, **kwargs)
        from triton.runtime import interpreter as _interp

        outer = _launch
        _launch = _Launch(getattr(self.fn, "__name__", "kernel"), regions, _interp.interpreter_builder)
        try:
            out = original_call(self, *args_dev, **kwargs)
            _launch.finish()
            return out
        finally:
            _launch = outer

    def _handle(mask_array):
        return TensorHandle(mask_array, tl.int1)

    def create_masked_load(self, ptrs, mask, other, cache_policy, is_volatile):
        if _launch is not None:
            narrowed = _launch.check("load", ptrs, mask)
            if narrowed is not None:
                mask = _handle(narrowed)
        return original_load(self, ptrs, mask, other, cache_policy, is_volatile)

    def create_masked_store(self, ptrs, value, mask, cache_policy):
        if _launch is not None:
            narrowed = _launch.check("store", ptrs, mask, value)
            if narrowed is not None:
                mask = _handle(narrowed)
        return original_store(self, ptrs, value, mask, cache_policy)

    def create_atomic_rmw(self, rmwOp, ptr, val, mask, sem, scope):
        if _launch is not None:
            narrowed = _launch.check("atomic", ptr, mask)
            if narrowed is not None:
                mask = _handle(narrowed)
        return original_rmw(self, rmwOp, ptr, val, mask, sem, scope)

    def create_atomic_cas(self, ptr, cmp, val, sem, scope):
        if _launch is not None:
            _launch.check("atomic", ptr, None)
        return original_cas(self, ptr, cmp, val, sem, scope)

    GridExecutor.__call__ = call
    InterpreterBuilder.create_masked_load = create_masked_load
    InterpreterBuilder.create_masked_store = create_masked_store
    InterpreterBuilder.create_atomic_rmw = create_atomic_rmw
    InterpreterBuilder.create_atomic_cas = create_atomic_cas
    _installed = True
    return True
