"""fla attention: underflow slack and the FlashAttention backward reference.

Issue 113: a sink logit about 89 above every score gives each key a weight
below float32's smallest normal number. parallel_attn's exp2(sink - max)
overflows its denominator to inf and returns 0 where the exact output is
1.25e-38: the result of any GPU that flushes those weights to zero.

Issue 116: with a sink taking 0.28% of the mass and constant v, the exact
output 0.99717 * v rounds to exactly v in bfloat16. The kernel's backward
forms delta = sum(o * do) from that stored o, as FlashAttention does, so
do . v - delta is 0 and dq is 0 where the exact one is 0.26.

Issue 121: stick-breaking attention with every score at -93.6 has weights of
2.2e-41. They round to 0 in bfloat16, whose smallest subnormal is 9.2e-41, so
parallel_stickbreaking_attn returns 0 where 250 of them add up to 1.6e-38.

These need flash-linear-attention installed (CI installs it after the unit
tests), so they are skipped without it.
"""

import itertools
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


@pytest.fixture(scope="module")
def fla():
    project = load_project(ROOT / "projects" / "flash-linear-attention")
    return project, {t.name: t for t in project.targets}


ISSUE_113 = Case(
    dims={"B": 1, "H": 1, "K": 79, "T": 12, "V": 1}, dtype="float32", layout="contiguous",
    params={"scale": 0.5, "split_seed": 1324030374, "use_gate": False, "use_sink_bias": True, "varlen": False, "window_size": None},
    seed=437649104, target="attn-parallel", tune=546787855, values="constant",
)  # fmt: skip
ISSUE_116 = Case(
    dims={"B": 1, "H": 1, "K": 1, "T": 2, "V": 14}, dtype="bfloat16", layout="contiguous",
    params={"scale": None, "split_seed": 1343208716, "use_gate": False, "use_sink_bias": True, "varlen": False, "window_size": None},
    seed=131387200, target="attn-parallel-backward", tune=1089553168, values="constant",
)  # fmt: skip
ISSUE_121 = Case(
    dims={"B": 3, "H": 1, "K": 66, "T": 95, "V": 1}, dtype="bfloat16", layout="contiguous",
    params={"attend_current": False, "scale": 0.5, "split_seed": 1104273765, "varlen": True},
    seed=677177192, target="stickbreaking-attn-parallel", tune=611794320, values="constant",
)  # fmt: skip


def _offset(target, offset):
    """target with its kernel output moved by offset."""

    def kernel(**kwargs):
        return target.kernel(**kwargs) + offset

    return replace(target, kernel=kernel)


def test_underflowed_sink_output_is_not_a_finding(fla):
    _, targets = fla
    verdict = check(targets["attn-parallel"], ISSUE_113, DEVICE)
    assert verdict.ok, verdict.detail


def test_wrong_output_is_still_caught_on_the_underflow_case(fla):
    _, targets = fla
    # The slack is 12 * 0.67 * 1.2e-38: an output off by 1e-36 still fails.
    verdict = check(_offset(targets["attn-parallel"], 1e-36), ISSUE_113, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail


def test_flashattention_delta_cancellation_is_not_a_finding(fla):
    _, targets = fla
    verdict = check(targets["attn-parallel-backward"], ISSUE_116, DEVICE)
    assert verdict.ok, verdict.detail


@pytest.mark.parametrize("use_gate,use_sink,window_size,HQ", itertools.product([False, True], [False, True], [None, 3], [2, 4]))
def test_flashattention_backward_matches_autograd_without_rounding(fla, use_gate, use_sink, window_size, HQ):
    # In float64 the stored output is exact, so the FlashAttention backward
    # is the exact gradient, up to its float32 arithmetic.
    import sys

    project, _ = fla
    sys.path.insert(0, str(ROOT / "projects" / "flash-linear-attention"))
    from fla.ops.attn.naive import naive_parallel_attn
    from targets import _FlashAttnGrad

    gen = torch.Generator().manual_seed(0)
    B, T, H, K, V = 2, 9, 2, 5, 3

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64).requires_grad_()

    q, k, v, s = rand(B, T, HQ, K), rand(B, T, H, K), rand(B, T, H, V), rand(HQ)
    g = torch.nn.functional.logsigmoid(torch.randn(B, T, HQ, generator=gen, dtype=torch.float64)).requires_grad_()
    gg, ss = (g if use_gate else None), (s if use_sink else None)
    leaves = [q, k, v] + ([g] if use_gate else []) + ([s] if use_sink else [])

    def forward(q, k, v, g, sink_bias):
        return naive_parallel_attn(q, k, v, scale=0.4, window_size=window_size, g=g, sink_bias=sink_bias)[0]

    do = torch.randn(B, T, HQ, V, generator=gen, dtype=torch.float64)
    want = torch.autograd.grad(forward(q, k, v, gg, ss), leaves, do)
    got = torch.autograd.grad(_FlashAttnGrad.apply(forward, 0.4, window_size, q, k, v, gg, ss), leaves, do)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)


def test_underflowed_stickbreaking_weights_are_not_a_finding(fla):
    _, targets = fla
    target = targets["stickbreaking-attn-parallel"]
    verdict = check(target, ISSUE_121, DEVICE)
    assert verdict.ok, verdict.detail
    assert not check(replace(target, underflow_slack=None), ISSUE_121, DEVICE).ok


def test_wrong_stickbreaking_output_is_still_caught_on_the_underflow_case(fla):
    _, targets = fla
    target = targets["stickbreaking-attn-parallel"]

    def wrong(**kwargs):
        o, rem = target.kernel(**kwargs)
        return o + 1e-34, rem

    assert not check(replace(target, kernel=wrong), ISSUE_121, DEVICE).ok
