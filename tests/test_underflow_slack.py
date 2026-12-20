"""Target.underflow_slack: float32 intermediates below the smallest normal number.

Issue 113: fla parallel_attn with a sink logit far above every score
returns 0 where the exact output is 1.25e-38, just above float32's smallest
normal number, because every key weight is below it.
"""

import torch

from gpu_kernel_fuzz import Params, Target, Tensor
from gpu_kernel_fuzz.case import Case
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.spec import Dim

TINY = torch.finfo(torch.float32).smallest_normal
DIMS = {"T": Dim(1, 16)}


def ref(w, v):
    # Weights e^-89, below float32's smallest normal number; sums to ~1e-38.
    return (torch.exp(w - 89.0) * v).sum(0, keepdim=True)


def flushed(w, v):
    return torch.zeros_like(ref(w, v))


def _target(kernel, slack):
    return Target(
        "weighted", kernel, ref, [Tensor("w", ("T",)), Tensor("v", ("T",))], DIMS, params=Params(),
        values=("positive",), atol_scale="output", underflow_slack=slack,
    )  # fmt: skip


CASE = Case(dims={"T": 16}, dtype="float32", layout="contiguous", params={}, seed=7, target="weighted", values="positive")


def test_flushed_output_fails_without_slack():
    assert not check(_target(flushed, None), CASE, "cpu").ok


def test_flushed_output_passes_with_slack():
    slack = lambda w, v: w.shape[0] * float(v.abs().max()) * TINY  # noqa: E731
    verdict = check(_target(flushed, slack), CASE, "cpu")
    assert verdict.ok, verdict.detail


def test_larger_error_still_fails_with_slack():
    slack = lambda w, v: w.shape[0] * float(v.abs().max()) * TINY  # noqa: E731

    def wrong(w, v):
        return ref(w, v) + 1e-36

    assert not check(_target(wrong, slack), CASE, "cpu").ok
