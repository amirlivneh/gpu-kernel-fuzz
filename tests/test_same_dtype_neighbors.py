"""The backward same-dtype rule measures PyTorch over nearby inputs, not one.

Issue 191: Liger's attention-residual weight gradient is a sum of terms of
about +-7173 that cancel to -0.00124. One float32 step of a term is 4.9e-4,
so any float32 implementation is off by about that much. PyTorch's float32
autograd happened to be off by only 1.3e-5 at the case's inputs, and by 6e-5
to 7.5e-4 at inputs one float32 step away.
"""

import torch

from gpu_kernel_fuzz import Params, Target, Tensor
from gpu_kernel_fuzz.case import Case
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.spec import Dim, backward_target

DIMS = {"N": Dim(1, 8), "B": Dim(1, 2), "T": Dim(1, 64), "D": Dim(1, 4096)}
INPUTS = [Tensor("V", ("N", "B", "T", "D")), Tensor("w_query", ("D",)), Tensor("w_norm", ("D",))]


def attn_res_ref(V, w_query, w_norm, eps):
    r = V * torch.rsqrt(V.pow(2).mean(-1, keepdim=True) + eps) * w_norm
    alpha = torch.softmax((r * w_query).sum(-1), dim=0)
    return (alpha[..., None] * V).sum(0)


class _Offset(torch.autograd.Function):
    """Identity whose backward adds `offset` to the gradient."""

    @staticmethod
    def forward(ctx, x, offset, relative):
        ctx.offset, ctx.relative = offset, relative
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * (1 + ctx.relative) + ctx.offset, None, None


def _target(name, offset=0.0, relative=0.0):
    def kernel(V, w_query, w_norm, eps):
        args = {"V": V, "w_query": w_query, "w_norm": w_norm}
        args[name] = _Offset.apply(args[name], offset, relative)
        return attn_res_ref(**args, eps=eps)

    return backward_target(Target("attn_res", kernel, attn_res_ref, INPUTS, DIMS, params=Params(eps=(1e-5,)), backward=True))


ISSUE_191 = Case(
    dims={"B": 2, "D": 1, "N": 2, "T": 1}, dtype="float32", layout="contiguous", params={"eps": 1e-05},
    seed=283097259, target="attn_res-backward", tune=490313892, values="large",
)  # fmt: skip


def test_cancelling_gradient_off_by_three_term_steps_is_not_a_finding():
    # Liger's kernel was off by 0.00154 in this gradient: about 3 float32
    # steps of the cancelling terms. Before the neighbor rule the limit was
    # 4 x 1.3e-5 and this failed.
    verdict = check(_target("w_query", offset=0.00154), ISSUE_191, "cpu")
    assert verdict.ok, verdict.detail


def test_wrong_gradient_is_still_caught_on_the_same_case():
    verdict = check(_target("w_query", offset=0.05), ISSUE_191, "cpu")
    assert not verdict.ok and "grad of 'w_query'" in verdict.detail, verdict.detail
    verdict = check(_target("V", relative=0.01), ISSUE_191, "cpu")
    assert not verdict.ok and "grad of 'V'" in verdict.detail, verdict.detail
