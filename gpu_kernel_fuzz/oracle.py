"""Run one case and decide whether the kernel misbehaved."""

from __future__ import annotations

import re
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from .case import Case, build_inputs
from .spec import Target

_LAYOUT_REJECTION = re.compile(r"contiguous|view size is not compatible|stride", re.IGNORECASE)


@dataclass
class Verdict:
    ok: bool
    kind: str = "pass"  # pass | invalid | exception | shape | nan_mismatch | numeric | input_mutated | nondeterministic
    detail: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    # Interpreter coverage features of the first kernel run (see coverage.py);
    # empty when not traced.
    features: frozenset = frozenset()


def _as_tuple(out: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(out, torch.Tensor):
        return (out,)
    return tuple(o for o in out if isinstance(o, torch.Tensor))


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    same = (a == b) | (torch.isnan(a) & torch.isnan(b)) if a.dtype.is_floating_point else (a == b)
    return bool(same.all())


def compare(out: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> Optional[Verdict]:
    """Return a failing Verdict, or None if `out` matches `ref`."""
    if tuple(out.shape) != tuple(ref.shape):
        return Verdict(False, "shape", f"got shape {tuple(out.shape)}, expected {tuple(ref.shape)}")
    o = out.detach().to("cpu", torch.float64)
    r = ref.detach().to("cpu")
    if out.dtype.is_floating_point and r.dtype.is_floating_point:
        # Round the exact answer to the output dtype first: a result too large
        # for float16 is correctly returned as inf, not a NaN/inf mismatch.
        r = r.to(out.dtype)
    r = r.to(torch.float64)
    nan_o, nan_r = torch.isnan(o), torch.isnan(r)
    inf_o, inf_r = torch.isinf(o), torch.isinf(r)
    if not torch.equal(nan_o, nan_r) or not torch.equal(inf_o, inf_r):
        bad = int(((nan_o != nan_r) | (inf_o != inf_r)).sum())
        return Verdict(False, "nan_mismatch", f"{bad} elements differ in NaN/inf pattern")
    if inf_o.any() and not torch.equal(o[inf_o], r[inf_r]):
        return Verdict(False, "nan_mismatch", "infinities have different signs")
    finite = ~(nan_r | inf_r)
    if not finite.any():
        return None
    err = (o - r).abs()[finite]
    allowed = atol + rtol * r.abs()[finite]
    bad = err > allowed
    if bad.any():
        n_bad = int(bad.sum())
        flat_idx = int(torch.nonzero(finite.flatten())[bad.nonzero()[0, 0]])
        idx = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat_idx), r.shape))
        rel = (err / r.abs()[finite].clamp_min(1e-30)).max()
        return Verdict(
            False,
            "numeric",
            f"{n_bad}/{err.numel()} elements outside atol={atol:g} rtol={rtol:g}; "
            f"max abs err {float(err.max()):.3g}; first bad index {idx}: "
            f"got {float(o[idx]):.6g}, expected {float(r[idx]):.6g}",
            {"max_abs_err": float(err.max()), "max_rel_err": float(rel), "bad_fraction": n_bad / err.numel()},
        )
    return None


def check(target: Target, case: Case, device: str, tracer=None) -> Verdict:
    verdict, features = _check(target, case, device, tracer)
    verdict.features = frozenset(features)
    return verdict


def _check(target: Target, case: Case, device: str, tracer) -> tuple[Verdict, set]:
    inputs = build_inputs(target, case, device)
    ref_inputs = {k: v.detach().to("cpu", torch.float64) if v.dtype.is_floating_point else v.cpu() for k, v in inputs.items()}

    # Reference first: if the reference rejects the input, the case is invalid,
    # not a kernel bug.
    features: set = set()
    try:
        refs = _as_tuple(target.reference(**ref_inputs, **case.params))
    except Exception as exc:  # noqa: BLE001
        return Verdict(True, "invalid", f"reference rejected input: {exc!r}"), features

    try:
        if tracer is not None:
            with tracer.collect() as features:
                outs = _as_tuple(target.kernel(**inputs, **case.params))
        else:
            outs = _as_tuple(target.kernel(**inputs, **case.params))
        _sync(device)
    except Exception as exc:  # noqa: BLE001
        # Loudly refusing a non-contiguous input is a documented limitation,
        # not a bug. Silently wrong answers on such inputs are still caught.
        if case.layout == "padded" and _LAYOUT_REJECTION.search(str(exc)):
            return Verdict(True, "invalid", f"kernel rejects non-contiguous input: {exc}"), features
        return Verdict(False, "exception", traceback.format_exc(limit=6)), features

    if len(outs) != len(refs):
        return Verdict(False, "shape", f"kernel returned {len(outs)} tensors, reference {len(refs)}"), features

    atol, rtol = target.tolerance(case.torch_dtype)
    for i, (out, ref) in enumerate(zip(outs, refs)):
        failure = compare(out, ref, atol, rtol)
        if failure:
            if len(outs) > 1:
                failure.detail = f"output {i}: {failure.detail}"
            return failure, features

    if not target.mutates_inputs:
        pristine = build_inputs(target, case, device)
        for name, tensor in inputs.items():
            if not _bitwise_equal(tensor, pristine[name]):
                return Verdict(False, "input_mutated", f"kernel modified its input '{name}' in place"), features

    if target.check_determinism:
        # Rebuild rather than clone: clone() would make padded inputs contiguous.
        rerun_inputs = build_inputs(target, case, device)
        try:
            outs2 = _as_tuple(target.kernel(**rerun_inputs, **case.params))
            _sync(device)
        except Exception:  # noqa: BLE001
            return Verdict(False, "exception", "second run raised:\n" + traceback.format_exc(limit=6)), features
        for i, (a, b) in enumerate(zip(outs, outs2)):
            if not _bitwise_equal(a, b):
                return Verdict(False, "nondeterministic", f"output {i} differs between two runs on identical input"), features

    return Verdict(True), features
