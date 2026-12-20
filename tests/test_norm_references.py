"""Float32 LayerNorm and RMSNorm references that do the fused kernels' arithmetic.

The kernels here are plain PyTorch stand-ins for Liger's and Unsloth's
float32 fused backward, so these tests need neither project installed.
"""

import torch

from gpu_kernel_fuzz import Params, Target, Tensor
from gpu_kernel_fuzz import reference as ref
from gpu_kernel_fuzz.case import Case
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.spec import Dim, backward_target

DIMS = {"M": Dim(1, 64), "N": Dim(1, 64)}


class _TutorialLayerNorm(torch.autograd.Function):
    """Unsloth's float32 layernorm row: (dY*W - sum/n - xhat * sum(dY*W*xhat)/n) * rstd."""

    @staticmethod
    def forward(ctx, X, W, B, eps, c1_scale):
        n = X.shape[-1]
        mean = X.sum(-1, keepdim=True) / n
        xc = X - mean
        rstd = torch.rsqrt((xc * xc).sum(-1, keepdim=True) / n + eps)
        ctx.save_for_backward(X, W, mean, rstd)
        ctx.c1_scale = c1_scale
        return xc * rstd * W + B

    @staticmethod
    def backward(ctx, dY):
        X, W, mean, rstd = ctx.saved_tensors
        n = X.shape[-1]
        xhat = (X - mean) * rstd
        dyw = dY * W
        dX = (dyw - dyw.sum(-1, keepdim=True) / n - ctx.c1_scale * xhat * (dyw * xhat).sum(-1, keepdim=True) / n) * rstd
        return dX, (dY * xhat).reshape(-1, n).sum(0), dY.reshape(-1, n).sum(0), None, None


class _TutorialRMSNorm(torch.autograd.Function):
    """Unsloth's float32 RMSNorm row: rstd / n * (n * dY*W - normed * sum(dY*W*normed))."""

    @staticmethod
    def forward(ctx, X, W, eps, offset, c1_scale):
        n = X.shape[-1]
        rstd = torch.rsqrt((X * X).sum(-1, keepdim=True) / n + eps)
        ctx.save_for_backward(X, W, rstd)
        ctx.offset, ctx.c1_scale = offset, c1_scale
        return X * rstd * (W + ctx.offset)

    @staticmethod
    def backward(ctx, dY):
        X, W, rstd = ctx.saved_tensors
        n = X.shape[-1]
        normed = X * rstd
        dyw = dY * (W + ctx.offset)
        dX = rstd / n * (n * dyw - ctx.c1_scale * normed * (dyw * normed).sum(-1, keepdim=True))
        return dX, (dY * normed).reshape(-1, n).sum(0), None, None, None


def _layer_norm_target(c1_scale=1.0):
    return backward_target(
        Target(
            "layer_norm",
            lambda X, W, B, eps: _TutorialLayerNorm.apply(X, W, B, eps, c1_scale),
            ref.layer_norm_ref,
            [Tensor("X", ("M", "N")), Tensor("W", ("N",)), Tensor("B", ("N",))],
            DIMS,
            params=Params(eps=(1e-6,)),
            backward=True,
        )
    )


def _gemma_rms_norm_target(c1_scale=1.0):
    return backward_target(
        Target(
            "gemma_rms_norm",
            lambda X, W, eps: _TutorialRMSNorm.apply(X, W, eps, 1.0, c1_scale),
            lambda X, W, eps: ref.rms_norm_ref(X, W, eps, offset=1.0),
            [Tensor("X", ("M", "N")), Tensor("W", ("N",))],
            DIMS,
            params=Params(eps=(1e-6,)),
            backward=True,
        )
    )


def test_float32_layer_norm_mean_rounding_on_near_constant_rows_is_not_a_finding():
    # Issue 3: two-column rows such as (-12.3240, -12.3493). Rounding the row
    # mean to float32 shifts xhat by 4e-5, and 1 - xhat^2 = 0.0062 turns that
    # into a 0.8% dX error (2.64), against 0.19 for PyTorch's autograd.
    case = Case(
        "layer_norm-backward", {"M": 14, "N": 2}, "float32", "large", "contiguous",
        params={"eps": 1e-06}, seed=1035330566, tune=285292179,
    )  # fmt: skip
    verdict = check(_layer_norm_target(), case, "cpu")
    assert verdict.kind == "pass", verdict.detail


def test_float32_rms_norm_rstd_rounding_on_one_column_rows_is_not_a_finding():
    # Issue 89: one column, x = 0.254. 1 - normed^2 = 1.5e-5, so one float32
    # step in normed^2 is a 1% dX error (9.5e-4), against 2.2e-4 for PyTorch.
    case = Case(
        "gemma_rms_norm-backward", {"M": 64, "N": 1}, "float32", "large", "contiguous",
        params={"eps": 1e-06}, seed=7692003, tune=42725994,
    )  # fmt: skip
    verdict = check(_gemma_rms_norm_target(), case, "cpu")
    assert verdict.kind == "pass", verdict.detail


def test_wrong_float32_norm_gradients_are_still_caught():
    for make, dims in ((_layer_norm_target, {"M": 6, "N": 37}), (_gemma_rms_norm_target, {"M": 6, "N": 37})):
        case = Case(make().name, dims, "float32", "normal", "contiguous", params={"eps": 1e-06}, seed=11)
        assert check(make(), case, "cpu").ok
        verdict = check(make(c1_scale=1.01), case, "cpu")
        assert not verdict.ok and verdict.kind == "numeric", verdict.detail
        assert "grad of 'X'" in verdict.detail


def test_float64_references_are_unchanged():
    gen = torch.Generator().manual_seed(0)
    X, W, B = (torch.randn(s, generator=gen, dtype=torch.float64) for s in ((5, 7), (7,), (7,)))
    torch.testing.assert_close(ref.layer_norm_ref(X, W, B, 1e-5), torch.nn.functional.layer_norm(X, (7,), W, B, 1e-5))
    want = X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + W)
    torch.testing.assert_close(ref.rms_norm_ref(X, W, 1e-5, offset=1.0), want)
