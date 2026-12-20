"""fla rms_norm with a residual: the fp16/bf16 reference mirrors fla's rounding.

Issue 56: fla adds x + residual in float32, takes rstd from that sum, and
saves the sum rounded to float16. Its backward rebuilds xhat from the rounded
sum and the float32 rstd. With one column, dx = w * dy * rstd * (1 - xhat^2)
cancels, so that one rounding step moved dx by 8% (0.758 of 9.08). The step is
4.9e-4 of w * dy * rstd, one float16 rounding of the cancelling terms.

These need flash-linear-attention installed (CI installs it after the unit
tests), so they are skipped without it.
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

pytest.importorskip("fla")

from gpu_kernel_fuzz.case import Case  # noqa: E402
from gpu_kernel_fuzz.oracle import check  # noqa: E402
from gpu_kernel_fuzz.project import load_project  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ISSUE_56 = Case(
    dims={"M": 18, "N": 1}, dtype="float16", layout="contiguous",
    params={"eps": 1e-06, "prenorm": False, "residual_in_fp32": False, "use_bias": False, "use_residual": True},
    seed=1903629741, target="rms_norm-backward", tune=135558036, values="mixed_scale",
)  # fmt: skip


@pytest.fixture(scope="module")
def targets():
    project = load_project(ROOT / "projects" / "flash-linear-attention")
    return {t.name: t for t in project.targets}


def _scaled_grad(target, factor):
    """target with an unchanged forward and its gradients scaled by 1 + factor."""

    def kernel(**kwargs):
        out = target.kernel(**kwargs)
        scale = lambda y: y + (y - y.detach()) * factor  # noqa: E731
        return tuple(map(scale, out)) if isinstance(out, tuple) else scale(out)

    return replace(target, kernel=kernel)


def test_rounded_residual_sum_cancellation_is_not_a_finding(targets):
    verdict = check(targets["rms_norm-backward"], ISSUE_56, DEVICE)
    assert verdict.ok, verdict.detail


def test_wrong_gradient_is_still_caught_on_the_issue_case(targets):
    verdict = check(_scaled_grad(targets["rms_norm-backward"], 0.05), ISSUE_56, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("prenorm,use_bias", [(False, False), (True, True)])
def test_reference_matches_fla_arithmetic(targets, dtype, prenorm, use_bias):
    target = targets["rms_norm-backward"]
    gen = torch.Generator().manual_seed(0)
    x, residual = (torch.randn(7, 1, generator=gen).to(dtype) for _ in range(2))
    weight, bias = (torch.randn(1, generator=gen).to(dtype) for _ in range(2))
    kwargs = dict(eps=1e-6, use_bias=use_bias, use_residual=True, prenorm=prenorm, residual_in_fp32=False)

    def grads(fn, device):
        leaves = [t.clone().to(device).requires_grad_() for t in (x, weight, bias, residual)]
        out = fn(*leaves, **kwargs)
        outs = out if isinstance(out, tuple) else (out,)
        torch.autograd.backward(outs, [torch.ones_like(o) for o in outs])
        return [torch.zeros_like(t) if t.grad is None else t.grad.cpu() for t in leaves]

    for got, want in zip(grads(target.kernel, DEVICE), grads(target.reference, "cpu")):
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
