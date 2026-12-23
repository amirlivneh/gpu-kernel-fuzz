"""Liger targets: low-precision references that mirror Liger's own arithmetic.

These need Liger-Kernel installed (CI installs it after the unit tests), so
they are skipped without it.
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

pytest.importorskip("liger_kernel")

from gpu_kernel_fuzz.case import Case  # noqa: E402
from gpu_kernel_fuzz.oracle import _upstream_grads, build_inputs, check  # noqa: E402
from gpu_kernel_fuzz.project import load_project  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def liger():
    project = load_project(ROOT / "projects" / "liger-kernel")
    return {t.name: t for t in project.targets}


def _modulated_none_case(dims, seed, tune=None):
    params = {"casting_mode": "none", "eps": 1e-06, "in_place": False, "offset": 0.0, "use_shift": True, "use_weight": False}
    return Case(
        dims=dims, dtype="bfloat16", layout="contiguous", params=params, seed=seed,
        target="modulated_rms_norm-backward", tune=tune, values="normal",
    )  # fmt: skip


def test_modulated_none_mode_bf16_rounding_of_rstd_times_m_is_not_a_finding(liger):
    # Issue 104: one-column rows, casting_mode="none". The kernel rounds
    # rstd * m to bfloat16 before the correction term cancels it, so its
    # dX error is twice what a float32 rstd * m gives (0.237 against 0.051).
    case = _modulated_none_case({"B": 4, "N": 1, "T": 17}, seed=451546526, tune=1497100288)
    verdict = check(liger["modulated_rms_norm-backward"], case, DEVICE)
    assert verdict.ok, verdict.detail


class _DoubleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return 2 * g


def test_modulated_none_mode_wrong_x_gradient_is_still_caught(liger):
    target = liger["modulated_rms_norm-backward"]

    def broken(X, **kwargs):
        return target.kernel(_DoubleGrad.apply(X), **kwargs)

    case = _modulated_none_case({"B": 2, "N": 64, "T": 8}, seed=7)
    assert check(target, case, DEVICE).ok
    verdict = check(replace(target, kernel=broken), case, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail
    assert "grad of 'X'" in verdict.detail


def test_jsd_does_not_draw_near_constant_log_probabilities(liger):
    # Issue 79: with every log-probability within 1e-3 of 0, the divergence
    # per element is about two float32 steps of 1, so exp and log rounding
    # decides the result, and its sign depends on the CPU's math library.
    for name in ("jsd", "jsd-backward"):
        assert not {"constant", "small"} & set(liger[name].values)


def test_float32_layer_norm_issue_3_case_passes(liger):
    case = Case(
        dims={"M": 14, "N": 2}, dtype="float32", layout="contiguous", params={"eps": 1e-06}, seed=1035330566,
        target="layer_norm-backward", tune=285292179, values="large",
    )  # fmt: skip
    verdict = check(liger["layer_norm-backward"], case, DEVICE)
    assert verdict.ok, verdict.detail


ISSUE_191_FP16 = Case(
    dims={"B": 2, "D": 2, "N": 7, "T": 16}, dtype="float16", layout="contiguous", params={"eps": 1e-06},
    seed=672679470, target="attn_res-backward", tune=2093860167, values="mixed_scale",
)  # fmt: skip


def test_attn_res_float16_reference_gradients_do_not_overflow(liger):
    # Issue 191, third reopen: with w_query near -67 the key gradient
    # exceeds float16's range. Liger's backward runs in float32, so the
    # float16 reference must too, or its w_norm gradient is NaN and the
    # same-dtype limit ignores the element where key rounding matters.
    target = liger["attn_res-backward"]
    inputs = build_inputs(target, ISSUE_191_FP16, "cpu")
    leaves = {k: v.detach().requires_grad_(True) for k, v in inputs.items()}
    out = target.reference(**leaves, **ISSUE_191_FP16.params)
    (upstream,) = _upstream_grads(ISSUE_191_FP16, [(out.shape, out.dtype)], "cpu")
    out.backward(upstream)
    for name, leaf in leaves.items():
        assert torch.isfinite(leaf.grad).all(), (name, leaf.grad)


def test_attn_res_issue_191_float16_case_passes(liger):
    verdict = check(liger["attn_res-backward"], ISSUE_191_FP16, DEVICE)
    assert verdict.ok, verdict.detail


ISSUE_191_FP32 = Case(
    dims={"B": 2, "D": 4096, "N": 8, "T": 1}, dtype="float32", layout="contiguous", params={"eps": 1e-06},
    seed=2114236997, target="attn_res-backward", tune=1124630653, values="normal",
)  # fmt: skip


def test_attn_res_issue_191_float32_sum_order_is_not_a_finding(liger):
    # Issue 191, float32 with D=4096: one block has weight 0.99992, so its score
    # gradient is -69.3179 minus a sum of -69.3128. The kernel's sum is one
    # float32 step (7.6e-6) from PyTorch's, which is 8.8e-5 in dV.
    verdict = check(liger["attn_res-backward"], ISSUE_191_FP32, DEVICE)
    assert verdict.ok, verdict.detail


@pytest.mark.parametrize("name", ["V", "w_query", "w_norm"])
def test_attn_res_wrong_float32_gradient_is_still_caught(liger, name):
    target = liger["attn_res-backward"]

    def broken(**kwargs):
        kwargs[name] = _DoubleGrad.apply(kwargs[name])
        return target.kernel(**kwargs)

    verdict = check(replace(target, kernel=broken), ISSUE_191_FP32, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail
    assert f"grad of '{name}'" in verdict.detail


ISSUE_191_BF16 = Case(
    dims={"B": 2, "D": 1, "N": 2, "T": 15}, dtype="bfloat16", layout="contiguous", params={"eps": 1e-06},
    seed=1232788342, target="attn_res-backward", tune=1091859278, values="mixed_scale",
)  # fmt: skip


def test_attn_res_issue_191_bfloat16_query_gradient_is_not_a_finding(liger):
    # Issue 191, bfloat16 with D=1: the keys -252 and -251.91 both round to
    # -252, so scores 9 apart become a tie and the score gradients grow from
    # 0.9 to 2225. The kernel multiplies them by the unrounded keys, so its
    # w_query gradient is 202 instead of -0.065. A reference that keeps the
    # rounded keys in autograd gets 0.1, because equal keys cancel.
    verdict = check(liger["attn_res-backward"], ISSUE_191_BF16, DEVICE)
    assert verdict.ok, verdict.detail


def test_attn_res_wrong_bfloat16_query_gradient_is_still_caught(liger):
    target = liger["attn_res-backward"]
    case = Case(
        dims={"B": 2, "D": 1, "N": 8, "T": 2}, dtype="bfloat16", layout="contiguous", params={"eps": 1e-05},
        seed=1137615705, target="attn_res-backward", tune=915964099, values="mixed_scale",
    )  # fmt: skip

    def broken(**kwargs):
        kwargs["w_query"] = _DoubleGrad.apply(kwargs["w_query"])
        return target.kernel(**kwargs)

    assert check(target, case, DEVICE).ok
    verdict = check(replace(target, kernel=broken), case, DEVICE)
    assert not verdict.ok and verdict.kind == "numeric", verdict.detail
    assert "grad of 'w_query'" in verdict.detail
