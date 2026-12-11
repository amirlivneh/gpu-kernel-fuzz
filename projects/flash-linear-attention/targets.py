"""flash-linear-attention (https://github.com/fla-org/flash-linear-attention).

Normalization and reduction kernels shared by fla's attention layers.
"""

import torch
from fla.modules.fused_linear_cross_entropy.ops import logsumexp_fwd
from fla.modules.norm.l2norm import l2norm
from fla.modules.norm.layernorm import rms_norm as fla_rms_norm

from gpu_kernel_fuzz import Dim, Target, Tensor

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")


def _eps(rng):
    return {"eps": rng.choice([1e-6, 1e-5])}


def l2_norm(x, eps):
    return l2norm(x, eps=eps)


def l2_norm_ref(x, eps):
    # fla adds eps inside the square root: x / sqrt(sum(x^2) + eps).
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def rms_norm(x, weight, eps):
    out = fla_rms_norm(x, weight, None, eps=eps)
    return out[0] if isinstance(out, tuple) else out


def rms_norm_ref(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def logsumexp(x):
    return logsumexp_fwd(x)


def logsumexp_ref(x):
    return torch.logsumexp(x, dim=-1)


# l2norm and rms_norm also fuzz their backward ("-backward" targets) once a
# GPU runner is set. logsumexp_fwd is a forward-only helper (no autograd).
# l2norm and rms_norm go through fla's input guard and autotuner, which need
# an active GPU driver (first CI run: "0 active drivers"). logsumexp_fwd runs
# under the CPU interpreter.
TARGETS = [
    Target("l2norm", l2_norm, l2_norm_ref, [Tensor("x", ROW_N)], DIMS, params=_eps, requires_gpu=True, backward=True),
    Target(
        "rms_norm",
        rms_norm,
        rms_norm_ref,
        [Tensor("x", ROW_N), Tensor("weight", ("N",))],
        DIMS,
        params=_eps,
        requires_gpu=True,
        backward=True,
    ),
    # logsumexp_fwd always returns float32, so compare at float32 tolerance.
    Target(
        "logsumexp",
        logsumexp,
        logsumexp_ref,
        [Tensor("x", ROW_N)],
        DIMS,
        tolerances={torch.float16: (1e-4, 1e-4), torch.bfloat16: (1e-4, 1e-4)},
    ),
]
