"""Fuzz the launch configuration of autotuned kernels as a case setting.

``@triton.autotune`` kernels list configs (block sizes, num_warps,
num_stages, split factors) and run whichever was fastest for the shape on the
machine at hand. Production runs only that one config; a test suite on one GPU
model sees the same handful. Yet every config is a different program: a
BLOCK_K that does not divide K, a split-K reduction or a deeper pipeline each
take their own masking and indexing paths, and another GPU (or another shape
on the same GPU) will pick them.

So each case carries ``tune``, a seed. While a case runs, every autotuned
kernel it launches picks its config from a stable hash of (tune, kernel,
config) instead of benchmarking, on a GPU as well as under the CPU
interpreter. The pick does not depend on the shape, so shrinking a failing
case keeps its config; mutating ``tune`` alone changes the config at the same
shape. A case without ``tune`` (corpus entries from before this existed)
autotunes as before: benchmarking on a GPU, interpreter_compat's
shape-keyed hash on CPU.

On a GPU a config can be too big for the device (shared memory, registers).
Real autotuning skips such configs by timing them as infinite; here the
config is marked bad and the next pick is taken, so no false finding comes
from it.

The configs each case ran are returned by ``case_tuning`` and recorded as
coverage features and settings coverage; reproducer scripts pin them.
"""

from __future__ import annotations

import zlib
from contextlib import contextmanager
from typing import Iterator, Optional

_tune: Optional[int] = None
# kernel name -> (config description, number of configs), for the running case.
_chosen: Optional[dict[str, tuple[str, int]]] = None
# (kernel name, config description) that failed to compile or launch on this device.
_bad: set[tuple[str, str]] = set()
_installed = False


def describe(config) -> str:
    """A stable, readable description of a triton.Config."""
    parts = [f"{k}={v}" for k, v in sorted(config.kwargs.items())]
    for attr in ("num_warps", "num_stages", "num_ctas"):
        value = getattr(config, attr, None)
        if value is not None and not (attr == "num_ctas" and value == 1):
            parts.append(f"{attr}={value}")
    return ", ".join(parts)


def kernel_name(tuner) -> str:
    fn = tuner.base_fn
    return f"{fn.__module__}.{fn.__name__}"


@contextmanager
def case_tuning(tune: Optional[int]) -> Iterator[dict[str, tuple[str, int]]]:
    """Pick autotune configs from `tune` while the block runs; yields the configs picked."""
    global _tune, _chosen
    previous = (_tune, _chosen)
    _tune, _chosen = tune, {}
    try:
        yield _chosen
    finally:
        _tune, _chosen = previous


def _is_resource_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    text = str(exc)
    return name in ("OutOfResources", "PTXASError") or "out of resource" in text.lower()


def install() -> None:
    """Wrap Triton's Autotuner (idempotent). Call after interpreter_compat.install()."""
    global _installed
    if _installed:
        return
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:  # noqa: BLE001 - no Triton: nothing to tune
        return
    original_run = Autotuner.run
    original_bench = Autotuner._bench

    def _bench(self, *args, config, **meta):
        if _tune is None:
            return original_bench(self, *args, config=config, **meta)
        desc = describe(config)
        if (kernel_name(self), desc) in _bad:
            return [float("inf")] * 3
        text = repr((_tune, self.base_fn.__name__, desc))
        return [float(zlib.crc32(text.encode()))] * 3

    def run(self, *args, **kwargs):
        if _tune is None or len(self.configs) <= 1:
            out = original_run(self, *args, **kwargs)
            _record(self)
            return out
        name = kernel_name(self)
        cache_results = getattr(self, "cache_results", False)
        self.cache_results = False  # never read or write the on-disk tuning cache
        try:
            for _ in range(len(self.configs)):
                # Pick again for this case: a cached pick belongs to another case.
                self.cache.clear()
                self.best_config = None
                try:
                    out = original_run(self, *args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    best = getattr(self, "best_config", None)
                    if best is None or not _is_resource_error(exc):
                        raise
                    _bad.add((name, describe(best)))
                    continue
                _record(self)
                return out
            raise RuntimeError(f"no config of {name} fits this device")
        finally:
            self.cache_results = cache_results
            self.cache.clear()

    Autotuner._bench = _bench
    Autotuner.run = run
    _installed = True


def _record(tuner) -> None:
    if _chosen is None:
        return
    best = getattr(tuner, "best_config", None)
    if best is not None:
        _chosen[kernel_name(tuner)] = (describe(best), len(tuner.configs))


PIN_HELPER = '''\
def pin_autotune_config(module, name, config):
    """Run an @triton.autotune kernel with one config (the one the failing run used)."""
    import importlib
    from triton.runtime.autotuner import Autotuner

    def describe(c):
        parts = [f"{k}={v}" for k, v in sorted(c.kwargs.items())]
        for attr in ("num_warps", "num_stages", "num_ctas"):
            value = getattr(c, attr, None)
            if value is not None and not (attr == "num_ctas" and value == 1):
                parts.append(f"{attr}={value}")
        return ", ".join(parts)

    def unwrap(obj):
        for _ in range(8):
            if isinstance(obj, Autotuner):
                return obj
            obj = getattr(obj, "fn", None)
        return None

    # The kernel can be autotuned under other names (several config lists
    # for one kernel): pin every autotuner in the module that wraps it.
    tuners = [t for t in map(unwrap, vars(importlib.import_module(module)).values()) if t is not None]
    for tuner in tuners:
        if getattr(tuner.base_fn, "__name__", None) == name:
            tuner.configs = [c for c in tuner.configs if describe(c) == config] or tuner.configs
            tuner.cache.clear()
'''


def pin_code(chosen: dict[str, tuple[str, int]]) -> list[str]:
    """Script lines that pin each autotuned kernel to the config the case ran."""
    if not chosen:
        return []
    lines = ["# The fuzzer ran these autotuned kernels with these configs; the failure may depend on them.", PIN_HELPER]
    for kernel, (config, _) in sorted(chosen.items()):
        module, _, name = kernel.rpartition(".")
        lines.append(f"pin_autotune_config({module!r}, {name!r}, {config!r})")
    return lines
