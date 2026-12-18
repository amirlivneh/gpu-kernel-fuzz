"""Reduce a failing case to the smallest one that fails the same way."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable

from .case import Case
from .oracle import Verdict
from .spec import Params, Target


def _smaller_values(current: int, lo: int) -> list[int]:
    cands = {lo, lo + 1, current // 2, current - 1, current // 2 + 1}
    # Also try nearby powers of two and "power of two plus one", the classic
    # boundary on either side of a block size.
    p = 1
    while p < current:
        cands.update({p, p + 1})
        p *= 2
    return sorted(c for c in cands if lo <= c < current)


def shrink(
    target: Target,
    case: Case,
    verdict: Verdict,
    run: Callable[[Target, Case], Verdict],
    max_attempts: int = 200,
    deadline: float | None = None,
) -> tuple[Case, Verdict]:
    """Greedy shrinking: keep any simplification that fails with the same kind.

    Stops after max_attempts runs, or once time.time() passes deadline, and
    returns the smallest failing case found so far.
    """
    attempts = 0

    def exhausted() -> bool:
        return attempts >= max_attempts or (deadline is not None and time.time() > deadline)
    if case.view is not None:
        # A failure on a special view (NaN padding, strides, transposed) that
        # also fails on plain zero-padded rows is that simpler bug, whatever
        # kind it shows as there: report it once, under that kind.
        # Zero padding hides a stray read when the values are zero too, so
        # ordinary values are tried as well.
        for plain in (replace(case, view=None), replace(case, view=None, values="normal")):
            if plain == case:
                continue
            v = run(target, plain)
            attempts += 1
            if not v.ok and v.kind != "invalid":
                case, verdict = plain, v
                break

    def still_fails(candidate: Case) -> Verdict | None:
        nonlocal attempts
        attempts += 1
        v = run(target, candidate)
        return v if (not v.ok and v.kind == verdict.kind) else None

    best, best_v = case, verdict
    improved = True
    while improved and not exhausted():
        improved = False
        # Simplify the environment first, then the sizes.
        for simpler in (
            replace(best, layout="contiguous", view=None) if best.layout != "contiguous" else None,
            replace(best, view=None) if best.view is not None else None,
            replace(best, values="normal") if best.values != "normal" else None,
        ):
            if simpler is not None and not exhausted():
                v = still_fails(simpler)
                if v:
                    best, best_v, improved = simpler, v, True
        # Put settings back to their defaults where the failure does not need them.
        if isinstance(target.params, Params):
            for name in target.params.settings():
                default = target.params.space[name][0]
                if exhausted() or name not in best.params or best.params[name] == default:
                    continue
                cand = replace(best, params={**best.params, name: default})
                v = still_fails(cand)
                if v:
                    best, best_v, improved = cand, v, True
        for name in sorted(best.dims):
            dim = target.dims[name]
            if dim.choices:
                values = sorted(c for c in dim.choices if c < best.dims[name])
            else:
                values = _smaller_values(best.dims[name], dim.min)
            for value in values:
                if exhausted():
                    break
                cand = replace(best, dims={**best.dims, name: value})
                v = still_fails(cand)
                if v:
                    best, best_v, improved = cand, v, True
                    break
    return best, best_v
