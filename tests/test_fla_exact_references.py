"""Every fla reference computes the exact answer in float64.

fla's naive functions cast to float32 whatever they are given. On float64
inputs such a reference returns float32 rounding noise as the "exact" answer,
and the noise was filed as findings (issues 105, 157, 180). A new reference
that calls a naive function needs the _exact decorator to pass these tests.

These need flash-linear-attention installed (CI installs it after the unit
tests), so they are skipped without it.
"""

import random
from dataclasses import replace
from pathlib import Path

import pytest
import torch

pytest.importorskip("fla")

from gpu_kernel_fuzz.case import Case, build_inputs  # noqa: E402
from gpu_kernel_fuzz.generate import sample_case  # noqa: E402
from gpu_kernel_fuzz.oracle import _as_tuple, check  # noqa: E402
from gpu_kernel_fuzz.project import load_project  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGETS = {t.name: t for t in load_project(ROOT / "projects" / "flash-linear-attention").targets}
# One target per reference and mode: chunked and recurrent kernels share theirs.
UNIQUE = {(t.reference, t.mode): t.name for t in reversed(TARGETS.values())}
# Relative step of the inputs. A float64 answer moves linearly with it, up to
# a curvature of order STEP ** 2; float32 anywhere adds steps of about 6e-8.
STEP = 1e-8
SAMPLES = 2


def _small_case(target, rng):
    case = replace(sample_case(target, rng), values="normal", layout="contiguous", view=None)
    case.dims.update({name: target.dims[name].snap(min(size, 16)) for name, size in case.dims.items()})
    # An explicit output dtype rounds the result on purpose.
    case.params.update({name: None for name in ("output_dtype", "dtype") if name in case.params})
    return case


def _answers(target, case, inputs):
    """The reference's outputs, or its gradients for a backward target."""
    if target.mode != "backward":
        return _as_tuple(target.reference(**inputs, **case.params))
    names = target.differentiable_inputs()
    leaves = {k: v.clone().requires_grad_() if k in names else v for k, v in inputs.items()}
    outs = [o for o in _as_tuple(target.reference(**leaves, **case.params)) if o.requires_grad]
    gen = torch.Generator().manual_seed(7)
    upstream = [torch.randn(o.shape, generator=gen, dtype=o.dtype) for o in outs]
    grads = torch.autograd.grad(outs, [leaves[n] for n in names], upstream, allow_unused=True)
    return [g for g in grads if g is not None]


@pytest.mark.parametrize("name", UNIQUE.values())
def test_reference_is_float64_throughout(name):
    target = TARGETS[name]
    rng = random.Random(3)
    done = 0
    for _ in range(40):
        case = _small_case(target, rng)
        inputs = {k: v.double() if v.is_floating_point() else v for k, v in build_inputs(target, case, "cpu").items()}
        gen = torch.Generator().manual_seed(5)
        moves = {k: torch.randn(v.shape, generator=gen, dtype=v.dtype) for k, v in inputs.items() if v.is_floating_point()}
        pristine = {k: v.clone() for k, v in inputs.items()}
        try:
            at, near, far = (
                _answers(target, case, {k: v * (1 + n * STEP * moves[k]) if k in moves else v for k, v in inputs.items()})
                for n in (0, 1, 2)
            )
            _answers(target, case, inputs)
        except ValueError:  # settings the reference rejects, such as reverse GSA without gates
            continue
        assert all(torch.equal(v, pristine[k]) for k, v in inputs.items()), "the reference changed its inputs"
        for a, b, c in zip(at, near, far):
            assert a.dtype == torch.float64
            bend = float(((c - b) - (b - a)).abs().max())
            assert bend <= 1e-9 * max(1.0, float(a.abs().max())), f"{case}: moves in steps of {bend:.2g}"
        done += 1
        if done == SAMPLES:
            break
    assert done == SAMPLES
    assert torch.get_default_dtype() == torch.float32


def test_same_dtype_reference_still_runs_as_fla_wrote_it():
    target = TARGETS["gla-chunk"]
    case = replace(_small_case(target, random.Random(3)), dtype="float32")
    case.params["output_final_state"] = True
    outs = _as_tuple(target.reference(**build_inputs(target, case, "cpu"), **case.params))
    assert {o.dtype for o in outs} == {torch.float32}


# Normalized linear attention divides by q . (sum of keys). On "ties" values
# that sum can be exactly 0, which leaves only the 1e-10 fla adds. In float32
# it was a rounding error instead, so the "exact" answer was off by orders of
# magnitude and the same-dtype error was 0.
_CASES = {
    157: Case(
        target="linear-attn-fused-recurrent-backward", dtype="float32", values="ties", layout="contiguous",
        dims={"B": 1, "H": 3, "K": 11, "T": 2, "V": 2}, seed=27602829, tune=102827235,
        params={
            "normalize": True, "output_final_state": True, "reverse": False, "scale": None, "split_seed": 94884436,
            "use_initial_state": False, "varlen": False,
        },
    ),
    180: Case(
        target="linear-attn-fused-recurrent", dtype="bfloat16", values="ties", layout="padded", view="transposed",
        dims={"B": 1, "H": 3, "K": 8, "T": 2, "V": 4}, seed=548827184, tune=2052475788,
        params={
            "normalize": True, "output_final_state": True, "reverse": True, "scale": None, "split_seed": 697379565,
            "use_initial_state": True, "varlen": False,
        },
    ),
}  # fmt: skip


@pytest.mark.parametrize("issue", _CASES)
def test_rounding_noise_is_not_a_finding(issue):
    case = _CASES[issue]
    verdict = check(TARGETS[case.target], case, DEVICE)
    assert verdict.ok, verdict.detail


@pytest.mark.parametrize("name", ["linear-attn-fused-recurrent", "gla-chunk", "kda-fused-recurrent", "wall-attn-parallel"])
def test_scaled_output_is_still_caught(name):
    target = TARGETS[name]
    case = replace(_small_case(target, random.Random(3)), dtype="float32")
    assert check(target, case, DEVICE).ok

    def scaled(**kwargs):
        out = target.kernel(**kwargs)
        return out * 1.01 if isinstance(out, torch.Tensor) else (out[0] * 1.01, *out[1:])

    verdict = check(replace(target, kernel=scaled), case, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail
