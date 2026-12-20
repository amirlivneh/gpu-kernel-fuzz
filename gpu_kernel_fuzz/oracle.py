"""Run one case and decide whether the kernel misbehaved."""

from __future__ import annotations

import re
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from . import memcheck, tuning
from .case import Case, _values, build_inputs
from .spec import DEFAULT_GRAD_TOLERANCES, DEFAULT_TOLERANCES, Target

_LAYOUT_REJECTION = re.compile(r"contiguous|view size is not compatible|stride", re.IGNORECASE)


def _rejects_layout(case: Case, exc: BaseException) -> bool:
    """Whether an exception is the kernel loudly refusing a non-contiguous input.

    That is a documented limitation, not a bug: an error that names
    contiguity or strides, or a failed assertion (the usual
    ``assert x.is_contiguous()``), on a padded case. Silently wrong answers
    on such inputs are still caught.
    """
    if case.layout != "padded":
        return False
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, AssertionError) or _LAYOUT_REJECTION.search(str(exc)):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


def _documented_limit(target: Target, exc: BaseException) -> bool:
    """Whether an exception is one the target declares as a documented limit (Target.unsupported)."""
    seen = 0
    while exc is not None and seen < 8:
        if any(re.search(pattern, str(exc)) for pattern in target.unsupported):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


@dataclass
class Verdict:
    ok: bool
    # pass | invalid | exception | shape | nan_mismatch | numeric | input_mutated | nondeterministic
    # | out_of_bounds | data_race (memcheck.py, CPU interpreter only)
    kind: str = "pass"
    detail: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    # Interpreter coverage features of the first kernel run (see coverage.py);
    # empty when not traced.
    features: frozenset = frozenset()
    # Autotuned kernels the case launched: name -> (config run, configs listed).
    configs: dict = field(default_factory=dict)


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


def compare(
    out: torch.Tensor,
    ref: torch.Tensor,
    atol: float,
    rtol: float,
    atol_scale: Any = 1.0,
    slack: Optional[torch.Tensor] = None,
) -> Optional[Verdict]:
    """Return a failing Verdict, or None if `out` matches `ref`.

    atol is multiplied by atol_scale, a float or a tensor broadcastable to
    `ref` (used for gradients, see _check_backward, and Target.atol_scale).
    slack, a tensor shaped like `ref`, is added to the allowed error per
    element (see input_rounding_spread).
    """
    if tuple(out.shape) != tuple(ref.shape):
        return Verdict(False, "shape", f"got shape {tuple(out.shape)}, expected {tuple(ref.shape)}")
    o = out.detach().to("cpu", torch.float64)
    r = ref.detach().to("cpu")
    exact = r.to(torch.float64)
    if isinstance(atol_scale, torch.Tensor):
        atol_scale = atol_scale.detach().to("cpu", torch.float64).expand(exact.shape)
    if out.dtype.is_floating_point and r.dtype.is_floating_point:
        # Round the exact answer to the output dtype first: a result too large
        # for float16 is correctly returned as inf, not a NaN/inf mismatch.
        r = r.to(out.dtype)
    r = r.to(torch.float64)
    if out.dtype.is_floating_point and out.dtype != torch.float64:
        # Near the overflow threshold a result within tolerance may round to
        # the largest finite value or to inf; accept either.
        fi = torch.finfo(out.dtype)
        threshold = fi.max + fi.max / (2 - fi.eps) * fi.eps / 2
        margin = atol * atol_scale + rtol * exact.abs()
        edge = torch.isfinite(exact) & (exact.abs() + margin >= threshold) & (exact.abs() - margin < threshold)
        if edge.any():
            same_inf = torch.isinf(o) & (torch.sign(o) == torch.sign(exact))
            close = torch.isfinite(o) & ((o - exact).abs() <= margin)
            ok = edge & (same_inf | close)
            o = torch.where(ok, r, o)
    if out.dtype.is_floating_point:
        # Where the exact answer is NaN on finite inputs (such as a mean over
        # zero elements), the result is undefined: any output is accepted.
        undefined = torch.isnan(exact)
        if undefined.any():
            o = torch.where(undefined, r, o)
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
    if isinstance(atol_scale, torch.Tensor):
        atol_scale = atol_scale[finite]
    atol = atol * atol_scale
    allowed = atol + rtol * r.abs()[finite]
    if out.dtype.is_floating_point:
        # GPUs flush subnormal results to zero: a difference below the
        # dtype's smallest normal number is not a finding.
        allowed = allowed + float(torch.finfo(out.dtype).smallest_normal)
    if slack is not None:
        allowed = allowed + slack.detach().to("cpu", torch.float64).expand(exact.shape)[finite]
    bad = err > allowed
    if bad.any():
        n_bad = int(bad.sum())
        flat_idx = int(torch.nonzero(finite.flatten())[bad.nonzero()[0, 0]])
        idx = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat_idx), r.shape))
        rel = (err / r.abs()[finite].clamp_min(1e-30)).max()
        if isinstance(atol, torch.Tensor):
            atol_desc = f"{float(atol[bad.nonzero()[0, 0]]):g} (scaled, at first bad index)"
        else:
            atol_desc = f"{atol:g}"
        return Verdict(
            False,
            "numeric",
            f"{n_bad}/{err.numel()} elements outside atol={atol_desc} rtol={rtol:g}; "
            f"max abs err {float(err.max()):.3g}; first bad index {idx}: "
            f"got {float(o[idx]):.6g}, expected {float(r[idx]):.6g}",
            {"max_abs_err": float(err.max()), "max_rel_err": float(rel), "bad_fraction": n_bad / err.numel()},
        )
    return None


def _max_finite(t: torch.Tensor) -> float:
    """Largest finite magnitude in a tensor (0.0 if there is none)."""
    t = t.detach().to("cpu", torch.float64).abs()
    t = t[torch.isfinite(t)]
    return float(t.max()) if t.numel() else 0.0


# --- Input rounding -----------------------------------------------------------
# A kernel computes from inputs, and usually intermediates, held in the case
# dtype. Where the exact answer is ill-conditioned (terms that cancel, values
# near zero, constant rows under a normalization) any correct implementation
# can be off by about as much as the exact answer moves when the inputs move
# by one rounding step. A numeric failure is accepted when its error is
# within INPUT_ROUNDING_FACTOR times that movement, measured per element over
# INPUT_ROUNDING_SAMPLES random perturbations of every floating input.
INPUT_ROUNDING_SAMPLES = 4
INPUT_ROUNDING_FACTOR = 4.0
_PERTURB_SEED_OFFSET = 0x52D7


def _perturb(t: torch.Tensor, eps: float, gen: torch.Generator) -> torch.Tensor:
    """t (float64) with every element moved by up to eps relative, at random."""
    t = t.detach()
    u = torch.rand(t.shape, generator=gen, dtype=torch.float64) * 2 - 1
    return t * (1 + eps * u)


def _perturbed_inputs(inputs: dict, eps: float, gen: torch.Generator) -> dict:
    return {
        k: _perturb(v, eps, gen) if isinstance(v, torch.Tensor) and v.dtype.is_floating_point else v
        for k, v in inputs.items()
    }


def _accumulate_spread(spreads: list, i: int, moved: torch.Tensor, exact: torch.Tensor) -> None:
    d = (moved.detach().to("cpu", torch.float64) - exact.detach().to("cpu", torch.float64)).abs()
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    spreads[i] = d if spreads[i] is None else torch.maximum(spreads[i], d)


def _rounding_eps(case: Case) -> Optional[float]:
    dtype = case.torch_dtype
    return float(torch.finfo(dtype).eps) if dtype.is_floating_point else None


def same_dtype_forward_errors(target: Target, case: Case, refs) -> list[Optional[float]]:
    """Max abs error, per output, of the reference evaluated in the case dtype on CPU."""
    try:
        outs = _as_tuple(target.reference(**build_inputs(target, case, "cpu"), **case.params))
    except Exception:  # noqa: BLE001
        return [None] * len(refs)
    errs: list[Optional[float]] = []
    for i, r in enumerate(refs):
        o = outs[i] if i < len(outs) else None
        if o is None or not o.dtype.is_floating_point or o.shape != r.shape or o.dtype == torch.float64:
            errs.append(None)
            continue
        d = (o.detach().to(torch.float64) - r.detach().to("cpu", torch.float64)).abs()
        d = d[torch.isfinite(d)]
        errs.append(float(d.max()) if d.numel() else None)
    return errs


def forward_rounding_spread(target: Target, case: Case, ref_inputs: dict, refs) -> Optional[list]:
    """Per output, INPUT_ROUNDING_FACTOR times how far the exact answer moves
    per element when the inputs move by one rounding step of the case dtype.
    None when the reference cannot be re-run."""
    eps = _rounding_eps(case)
    if eps is None:
        return None
    gen = torch.Generator().manual_seed(case.seed + _PERTURB_SEED_OFFSET)
    spreads: list = [None] * len(refs)
    try:
        for _ in range(INPUT_ROUNDING_SAMPLES):
            moved = _as_tuple(target.reference(**_perturbed_inputs(ref_inputs, eps, gen), **case.params))
            if len(moved) != len(refs):
                return None
            for i, (m, r) in enumerate(zip(moved, refs)):
                if m.dtype.is_floating_point and r.dtype.is_floating_point and m.shape == r.shape:
                    _accumulate_spread(spreads, i, m, r)
    except Exception:  # noqa: BLE001
        return None
    return [None if s is None else INPUT_ROUNDING_FACTOR * s for s in spreads]


def backward_rounding_spread(target: Target, case: Case, names, ref_inputs: dict, upstream, ref_grads) -> Optional[list]:
    """forward_rounding_spread for the input gradients: inputs and upstream
    gradients both move by one rounding step."""
    eps = _rounding_eps(case)
    if eps is None:
        return None
    gen = torch.Generator().manual_seed(case.seed + _PERTURB_SEED_OFFSET)
    spreads: list = [None] * len(names)
    try:
        for _ in range(INPUT_ROUNDING_SAMPLES):
            moved_inputs = _perturbed_inputs(ref_inputs, eps, gen)
            leaves = {k: (v.requires_grad_(True) if k in names else v) for k, v in moved_inputs.items()}
            with torch.enable_grad():
                outs = _as_tuple(target.reference(**leaves, **case.params))
                pairs = [(o, _perturb(g.to("cpu", torch.float64), eps, gen)) for o, g in zip(outs, upstream) if g is not None]
                grads = torch.autograd.grad(
                    [o for o, _ in pairs], [leaves[n] for n in names], [g for _, g in pairs], allow_unused=True
                )
            for i, (g, r) in enumerate(zip(grads, ref_grads)):
                _accumulate_spread(spreads, i, torch.zeros_like(r) if g is None else g, r)
    except Exception:  # noqa: BLE001
        return None
    return [None if s is None else INPUT_ROUNDING_FACTOR * s for s in spreads]


def _rounding_note(slack: Optional[torch.Tensor]) -> str:
    if slack is None:
        return ""
    return f"; rounding the inputs moves the exact answer by at most {float(slack.max()) / INPUT_ROUNDING_FACTOR:.3g}"


def check(target: Target, case: Case, device: str, tracer=None) -> Verdict:
    constants = getattr(tracer, "constants", None)
    with tuning.case_tuning(case.tune) as configs, memcheck.watch(constants) as violations:
        verdict, features = _check(target, case, device, tracer, violations)
    verdict.features = frozenset(features)
    verdict.configs = dict(configs)
    return verdict


def _memory_verdict(violations: list, exc_text: str = "") -> Optional[Verdict]:
    """A failing Verdict for the first memory or race violation of the kernel run."""
    if not violations:
        return None
    first = violations[0]
    detail = first.detail
    if len(violations) > 1:
        detail += f"\n({len(violations) - 1} more violation(s) in the same run)"
    if exc_text:
        detail += "\nthe run then raised:\n" + exc_text
    return Verdict(False, first.kind, detail)


def _check(target: Target, case: Case, device: str, tracer, violations: list) -> tuple[Verdict, set]:
    if target.mode == "backward":
        return _check_backward(target, case, device, tracer, violations)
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
        memory = _memory_verdict(violations, traceback.format_exc(limit=6))
        if memory:
            return memory, features
        if _rejects_layout(case, exc):
            return Verdict(True, "invalid", f"kernel rejects non-contiguous input: {exc}"), features
        if _documented_limit(target, exc):
            return Verdict(True, "invalid", f"kernel does not support this case: {exc}"), features
        return Verdict(False, "exception", traceback.format_exc(limit=6)), features

    # An illegal access or a race comes first: the values after it mean little.
    memory = _memory_verdict(violations)
    if memory:
        return memory, features

    if len(outs) != len(refs):
        return Verdict(False, "shape", f"kernel returned {len(outs)} tensors, reference {len(refs)}"), features

    atol, rtol = target.tolerance(case.torch_dtype)
    scales: Any = 1.0
    if target.atol_scale == "output":
        scales = [_max_finite(r) for r in refs]
    elif target.atol_scale is not None:
        scales = target.atol_scale(**ref_inputs, **case.params)
    spreads: Optional[list] = None
    same_dtype_errs: Optional[list] = None
    underflow = None
    if target.underflow_slack is not None:
        underflow = torch.tensor(float(target.underflow_slack(**ref_inputs, **case.params)), dtype=torch.float64)
    for i, (out, ref) in enumerate(zip(outs, refs)):
        scale = scales[i] if isinstance(scales, (tuple, list)) else scales
        # An output stored in a lower precision than the case dtype (a
        # setting such as output_dtype or loss_dtype) is allowed its dtype's
        # rounding.
        o_atol, o_rtol = DEFAULT_TOLERANCES.get(out.dtype, (0.0, 0.0)) if isinstance(out, torch.Tensor) else (0.0, 0.0)
        if target.atol_scale == "output" and out.dtype.is_floating_point:
            # Never ask for more than the dtype can hold near zero: a few
            # steps of its subnormal spacing.
            fi = torch.finfo(out.dtype)
            scale = max(scale, 8 * fi.smallest_normal * fi.eps / max(atol, o_atol))
        failure = compare(out, ref, max(atol, o_atol), max(rtol, o_rtol), atol_scale=scale, slack=underflow)
        if failure and failure.kind == "numeric":
            if same_dtype_errs is None:
                same_dtype_errs = same_dtype_forward_errors(target, case, refs)
            limit = same_dtype_errs[i]
            if limit is not None and failure.stats["max_abs_err"] <= SAME_DTYPE_ERROR_FACTOR * limit:
                continue
        if failure and failure.kind == "numeric":
            if spreads is None:
                spreads = forward_rounding_spread(target, case, ref_inputs, refs) or [None] * len(refs)
            if spreads[i] is not None:
                slack = spreads[i] if underflow is None else spreads[i] + underflow
                failure = compare(out, ref, max(atol, o_atol), max(rtol, o_rtol), atol_scale=scale, slack=slack)
                if failure:
                    failure.detail += _rounding_note(spreads[i])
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


# --- Backward passes ---------------------------------------------------------
# Seed offset for the upstream gradient, so it is independent of the inputs.
_GRAD_SEED_OFFSET = 0x6B1D


def _upstream_grads(case: Case, specs: list, device: str) -> list[Optional[torch.Tensor]]:
    """A random upstream gradient per (shape, dtype) spec (None: no gradient).

    Values come from the case seed and value distribution, rounded to the
    output's dtype, so the kernel and the reference see the same numbers.
    """
    gen = torch.Generator().manual_seed(case.seed + _GRAD_SEED_OFFSET)
    grads: list[Optional[torch.Tensor]] = []
    for spec in specs:
        if spec is None:
            grads.append(None)
            continue
        shape, dtype = spec
        grads.append(_values(tuple(shape), case.values, gen).to(dtype).to(device))
    return grads


def _grad_specs(tensors) -> list:
    return [(t.shape, t.dtype) if t is not None and t.dtype.is_floating_point and t.requires_grad else None for t in tensors]


def _forward_backward(fn, inputs, params, names, case: Case, device: str):
    """Run fn with grads enabled on `names`; return (grads, upstream grads)."""
    # detach() keeps the storage and strides, so padded inputs stay padded
    # and in-place writes to them are still visible to the mutation check.
    leaves = {k: (v.detach().requires_grad_(True) if k in names else v) for k, v in inputs.items()}
    with torch.enable_grad():
        outs = _as_tuple(fn(**leaves, **params))
        upstream = _upstream_grads(case, _grad_specs(outs), device)
        pairs = [(o, g) for o, g in zip(outs, upstream) if g is not None]
        if not pairs:
            raise RuntimeError("no output requires grad; is the backward wired to autograd?")
        grads = torch.autograd.grad(
            [o for o, _ in pairs], [leaves[n] for n in names], [g for _, g in pairs], allow_unused=True
        )
    # An unused input has a zero gradient.
    grads = tuple(torch.zeros_like(leaves[n]) if g is None else g for n, g in zip(names, grads))
    return grads, upstream


# A result passes if its max error is at most this many times the max error
# of the reference (or PyTorch's own autograd through it) evaluated in the
# case dtype on CPU. A kernel that sums in another order or keeps another
# intermediate in that dtype is routinely a few times worse than eager
# PyTorch without being wrong.
SAME_DTYPE_ERROR_FACTOR = 4.0


# PyTorch's error at one input can be luck: where a gradient is a sum of
# large terms that cancel, whether its intermediates (an rsqrt, a normalized
# key) happen to round the same way decides the result. The backward
# same-dtype limit is therefore PyTorch's worst error over the case's inputs
# and SAME_DTYPE_NEIGHBORS nearby inputs, each floating element moved by up to
# one step of its dtype, every one compared against the float64 reference on
# the same inputs (issue 191).
SAME_DTYPE_NEIGHBORS = 4
_NEIGHBOR_SEED_OFFSET = 0x6E31


def _neighbor_inputs(inputs: dict, gen: torch.Generator) -> dict:
    """inputs with every floating element moved by up to one step of its dtype,
    rounded back to that dtype, so the result is a representable nearby input."""
    out = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor) and v.dtype.is_floating_point and v.dtype != torch.float64:
            out[k] = _perturb(v.to(torch.float64), float(torch.finfo(v.dtype).eps), gen).to(v.dtype)
        else:
            out[k] = v
    return out


def _grad_errors(target: Target, case: Case, names, inputs: dict, upstream, exact_grads=None) -> list[Optional[float]]:
    """Max abs error, per input grad, of autograd through the reference on
    inputs (in their own dtypes) against float64 autograd on the same inputs
    (or exact_grads when given)."""
    leaves = {k: (v.detach().clone().requires_grad_(True) if k in names else v) for k, v in inputs.items()}
    with torch.enable_grad():
        outs = _as_tuple(target.reference(**leaves, **case.params))
        pairs = [(o, g) for o, g in zip(outs, upstream) if g is not None]
        grads = torch.autograd.grad(
            [o for o, _ in pairs], [leaves[n] for n in names], [g.detach().to("cpu", o.dtype) for o, g in pairs], allow_unused=True
        )
    if exact_grads is None:
        exact = {k: v.detach().to(torch.float64) if v.dtype.is_floating_point else v for k, v in inputs.items()}
        exact_leaves = {k: (v.requires_grad_(True) if k in names else v) for k, v in exact.items()}
        with torch.enable_grad():
            outs = _as_tuple(target.reference(**exact_leaves, **case.params))
            pairs = [(o, g) for o, g in zip(outs, upstream) if g is not None]
            exact_grads = torch.autograd.grad(
                [o for o, _ in pairs], [exact_leaves[n] for n in names], [g.detach().to("cpu", torch.float64) for _, g in pairs], allow_unused=True
            )
        exact_grads = [torch.zeros_like(exact_leaves[n]) if r is None else r for n, r in zip(names, exact_grads)]
    errs: list[Optional[float]] = []
    for g, r in zip(grads, exact_grads):
        if g is None:
            errs.append(None)
            continue
        finite = torch.isfinite(g) & torch.isfinite(r)
        if not finite.any():
            errs.append(None)
            continue
        errs.append(float((g.detach().to(torch.float64) - r.detach())[finite].abs().max()))
    return errs


def _same_dtype_reference_errors(target: Target, case: Case, names, upstream, ref_grads) -> list[Optional[float]]:
    """Max abs error, per input grad, of PyTorch autograd in the case dtype on
    CPU, over the case's inputs and SAME_DTYPE_NEIGHBORS nearby inputs.

    None for a grad when the reference cannot run in that dtype, or when its
    result has no finite elements to compare.
    """
    try:
        inputs = build_inputs(target, case, "cpu")
        errs = _grad_errors(target, case, names, inputs, upstream, ref_grads)
    except Exception:  # noqa: BLE001
        return [None] * len(names)
    gen = torch.Generator().manual_seed(case.seed + _NEIGHBOR_SEED_OFFSET)
    for _ in range(SAME_DTYPE_NEIGHBORS):
        try:
            moved = _grad_errors(target, case, names, _neighbor_inputs(inputs, gen), upstream)
        except Exception:  # noqa: BLE001
            continue
        errs = [e if m is None else (m if e is None else max(e, m)) for e, m in zip(errs, moved)]
    return errs


def _check_backward(target: Target, case: Case, device: str, tracer, violations: list) -> tuple[Verdict, set]:
    names = target.differentiable_inputs()
    inputs = build_inputs(target, case, device)
    ref_inputs = {k: v.detach().to("cpu", torch.float64) if v.dtype.is_floating_point else v.cpu() for k, v in inputs.items()}
    features: set = set()

    # Reference forward first: rejecting the input makes the case invalid.
    ref_leaves = {k: (v.requires_grad_(True) if k in names else v) for k, v in ref_inputs.items()}
    try:
        with torch.enable_grad():
            ref_outs = _as_tuple(target.reference(**ref_leaves, **case.params))
    except Exception as exc:  # noqa: BLE001
        return Verdict(True, "invalid", f"reference rejected input: {exc!r}"), features

    try:
        if tracer is not None:
            with tracer.collect() as features:
                grads, upstream = _forward_backward(target.kernel, inputs, case.params, names, case, device)
        else:
            grads, upstream = _forward_backward(target.kernel, inputs, case.params, names, case, device)
        _sync(device)
    except Exception as exc:  # noqa: BLE001
        memory = _memory_verdict(violations, traceback.format_exc(limit=6))
        if memory:
            return memory, features
        if _rejects_layout(case, exc):
            return Verdict(True, "invalid", f"kernel rejects non-contiguous input: {exc}"), features
        if _documented_limit(target, exc):
            return Verdict(True, "invalid", f"kernel does not support this case: {exc}"), features
        return Verdict(False, "exception", traceback.format_exc(limit=6)), features

    memory = _memory_verdict(violations)
    if memory:
        return memory, features

    # The upstream grads as generated: the kernel may have overwritten its copy.
    seen_upstream = upstream
    upstream = _upstream_grads(case, [None if g is None else (g.shape, g.dtype) for g in seen_upstream], "cpu")
    if len(ref_outs) != len(upstream):
        return Verdict(False, "shape", f"kernel returned {len(upstream)} tensors, reference {len(ref_outs)}"), features
    pairs = [(r, g) for r, g in zip(ref_outs, upstream) if g is not None]
    for r, g in pairs:
        if tuple(r.shape) != tuple(g.shape):
            return Verdict(False, "shape", f"forward output shape {tuple(g.shape)}, expected {tuple(r.shape)}"), features
    try:
        ref_grads = torch.autograd.grad(
            [r for r, _ in pairs],
            [ref_leaves[n] for n in names],
            [g.detach().to("cpu", torch.float64) for _, g in pairs],
            allow_unused=True,
        )
    except Exception as exc:  # noqa: BLE001
        return Verdict(True, "invalid", f"reference backward failed: {exc!r}"), features
    ref_grads = tuple(torch.zeros_like(ref_leaves[n]) if g is None else g for n, g in zip(names, ref_grads))

    atol, rtol = target.tolerance(case.torch_dtype)
    # A forward output stored in a lower precision than the case dtype (a
    # setting such as output_dtype) is what the backward starts from: allow
    # that dtype's gradient rounding.
    for g in upstream:
        if g is not None and g.dtype in DEFAULT_GRAD_TOLERANCES:
            o_atol, o_rtol = DEFAULT_GRAD_TOLERANCES[g.dtype]
            atol, rtol = max(atol, o_atol), max(rtol, o_rtol)
    # Gradient elements are sums of products of upstream grads and saved
    # activations, which cancel. Measure atol against the largest finite
    # magnitude of the upstream grad and of the expected gradient.
    upstream_scale = max([_max_finite(g) for g in upstream if g is not None] + [0.0])
    same_dtype_errs = None
    grad_spreads: Optional[list] = None
    for i, (name, got, want) in enumerate(zip(names, grads, ref_grads)):
        scale = max(1.0, upstream_scale, _max_finite(want))
        failure = compare(got, want, atol, rtol, atol_scale=scale)
        if failure and failure.kind == "numeric":
            # A backward that saves its forward output in a low-precision
            # dtype (as nearly all do) inherits that rounding. Accept the
            # gradient when it is no worse than the reference evaluated
            # by PyTorch in the case dtype, within a factor.
            if same_dtype_errs is None:
                same_dtype_errs = _same_dtype_reference_errors(target, case, names, upstream, ref_grads)
            limit = same_dtype_errs[i]
            if limit is not None and failure.stats["max_abs_err"] <= SAME_DTYPE_ERROR_FACTOR * limit:
                continue
            if grad_spreads is None:
                grad_spreads = backward_rounding_spread(target, case, names, ref_inputs, upstream, ref_grads) or [None] * len(names)
            if grad_spreads[i] is not None:
                rechecked = compare(got, want, atol, rtol, atol_scale=scale, slack=grad_spreads[i])
                if rechecked is None:
                    continue
                failure = rechecked
                failure.detail += _rounding_note(grad_spreads[i])
            if limit is not None:
                failure.detail += f"; PyTorch in {case.dtype} is off by at most {limit:.3g}"
        if failure:
            failure.detail = f"grad of '{name}': {failure.detail}"
            return failure, features

    # Determinism first: the rerun rebuilds its inputs, so it does not
    # depend on whether this run overwrote them.
    if target.check_determinism:
        try:
            grads2, _ = _forward_backward(target.kernel, build_inputs(target, case, device), case.params, names, case, device)
            _sync(device)
        except Exception:  # noqa: BLE001
            return Verdict(False, "exception", "second run raised:\n" + traceback.format_exc(limit=6)), features
        for name, a, b in zip(names, grads, grads2):
            if not _bitwise_equal(a, b):
                return Verdict(False, "nondeterministic", f"grad of '{name}' differs between two runs on identical input"), features

    if not target.mutates_inputs:
        pristine = build_inputs(target, case, device)
        for name, tensor in inputs.items():
            if not _bitwise_equal(tensor, pristine[name]):
                return Verdict(False, "input_mutated", f"forward+backward modified the input '{name}' in place"), features

    if not target.mutates_grad_output:
        for i, (g, f) in enumerate(zip(seen_upstream, upstream)):
            if g is not None and not _bitwise_equal(g.cpu(), f):
                return Verdict(False, "grad_output_mutated", f"backward modified the upstream gradient of output {i} in place"), features

    return Verdict(True), features

