"""fla GDN-2: the exact reference runs in float64.

Issue 105: q and k are orthogonal, so the exact output of one step is 0.
fla's naive_recurrent_gdn2 casts to float32 whatever it is given, so the
"exact" answer was rounding noise of up to 1.1e-8, larger than the kernel's
own 5.6e-9, and the noise was filed as a finding.

These need flash-linear-attention installed (CI installs it after the unit
tests), so they are skipped without it.
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

pytest.importorskip("fla")

from gpu_kernel_fuzz.case import Case, build_inputs  # noqa: E402
from gpu_kernel_fuzz.oracle import check  # noqa: E402
from gpu_kernel_fuzz.project import load_project  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ISSUE_105 = Case(
    dims={"B": 1, "H": 1, "K": 68, "T": 1, "V": 61}, dtype="float32", layout="contiguous",
    params={
        "output_final_state": True, "scale": None, "split_seed": 1091573713, "state_v_first": False,
        "use_initial_state": False, "use_qk_l2norm_in_kernel": False, "varlen": False,
    },
    seed=2035003290, target="gdn2-fused-recurrent", tune=1836151365, values="ties",
)  # fmt: skip


@pytest.fixture(scope="module")
def targets():
    project = load_project(ROOT / "projects" / "flash-linear-attention")
    return {t.name: t for t in project.targets}


def _changed(target, change):
    """target with change applied to its kernel's first output."""

    def kernel(**kwargs):
        o, *rest = target.kernel(**kwargs)
        return (change(o), *rest)

    return replace(target, kernel=kernel)


def test_orthogonal_query_and_key_are_not_a_finding(targets):
    verdict = check(targets["gdn2-fused-recurrent"], ISSUE_105, DEVICE)
    assert verdict.ok, verdict.detail


def test_wrong_output_is_still_caught_on_the_issue_case(targets):
    verdict = check(_changed(targets["gdn2-fused-recurrent"], lambda o: o + 1e-6), ISSUE_105, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail


@pytest.mark.parametrize("name", ["gdn2-fused-recurrent", "gdn2-chunk"])
def test_scaled_output_is_caught_on_ordinary_values(targets, name):
    case = replace(ISSUE_105, target=name, values="normal", dims={"B": 2, "H": 2, "K": 16, "T": 20, "V": 16})
    assert check(targets[name], case, DEVICE).ok
    verdict = check(_changed(targets[name], lambda o: o * 1.01), case, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail


@pytest.mark.parametrize("use_initial_state", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
def test_reference_is_exact_only_on_float64_inputs(targets, use_initial_state, varlen):
    target = targets["gdn2-fused-recurrent"]
    params = {**ISSUE_105.params, "use_initial_state": use_initial_state, "varlen": varlen}
    case = replace(ISSUE_105, params=params, values="normal", dims={"B": 2, "H": 2, "K": 8, "T": 9, "V": 6})
    inputs = build_inputs(target, case, "cpu")
    in_float32 = target.reference(**inputs, **params)
    exact = target.reference(**{k: t.double() for k, t in inputs.items()}, **params)
    assert {t.dtype for t in in_float32} == {torch.float32}
    assert {t.dtype for t in exact} == {torch.float64}
    for a, b in zip(in_float32, exact):
        assert not torch.equal(a.double(), b)
        torch.testing.assert_close(a.double(), b, atol=1e-5, rtol=1e-5)
