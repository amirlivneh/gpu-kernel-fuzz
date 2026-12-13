"""flash-linear-attention (https://github.com/fla-org/flash-linear-attention).

Normalization and reduction kernels shared by fla's attention layers, with
their options fuzzed alongside the tensors: output dtypes, the fused residual
add and pre-norm output of rms_norm, logit scaling and softcapping in
logsumexp.
"""

import torch
from fla.modules.fused_linear_cross_entropy.ops import logsumexp_fwd
from fla.modules.norm.l2norm import l2norm
from fla.modules.norm.layernorm import rms_norm as fla_rms_norm

from gpu_kernel_fuzz import Dim, Params, Target, Tensor

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")

# Dtypes are named in params (cases are stored as JSON).
_DTYPES = {None: None, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _round_to(t, name):
    # The reference runs in float64; an explicit output dtype rounds the result once.
    return t if name is None else t.to(_DTYPES[name]).to(t.dtype)


_l2_params = Params(eps=(1e-6, 1e-5), output_dtype=(None, "float32", "bfloat16"))


def l2_norm(x, eps, output_dtype):
    return l2norm(x, eps=eps, output_dtype=_DTYPES[output_dtype])


def l2_norm_ref(x, eps, output_dtype):
    # fla adds eps inside the square root: x / sqrt(sum(x^2) + eps).
    return _round_to(x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps), output_dtype)


# rms_norm(x, weight, bias, residual, eps, prenorm, residual_in_fp32): with a
# residual it normalizes x + residual; prenorm also returns that sum (in fp32
# with residual_in_fp32 when no residual is given, else in the residual's dtype).
_rms_params = Params(
    eps=(1e-5, 1e-6),
    use_bias=(False, True),
    use_residual=(False, True),
    prenorm=(False, True),
    residual_in_fp32=(False, True),
)


def rms_norm(x, weight, bias, residual, eps, use_bias, use_residual, prenorm, residual_in_fp32):
    out = fla_rms_norm(
        x,
        weight,
        bias if use_bias else None,
        residual=residual if use_residual else None,
        eps=eps,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
    )
    if prenorm:
        y, res = out
        return y, res
    return out[0] if isinstance(out, tuple) else out


def rms_norm_ref(x, weight, bias, residual, eps, use_bias, use_residual, prenorm, residual_in_fp32):
    s = x + residual if use_residual else x
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight
    if use_bias:
        y = y + bias
    return (y, s) if prenorm else y


_lse_params = Params(scale=(None, 0.5, 2.0), softcapping=(None, 30.0), dtype=(None, "float16", "bfloat16"))


def logsumexp(x, scale, softcapping, dtype):
    return logsumexp_fwd(x, scale=scale, softcapping=softcapping, dtype=_DTYPES[dtype])


def logsumexp_ref(x, scale, softcapping, dtype):
    if scale is not None:
        x = x * scale
    if softcapping is not None:
        x = softcapping * torch.tanh(x / softcapping)
    return _round_to(torch.logsumexp(x, dim=-1), dtype)


# l2norm and rms_norm also fuzz their backward ("-backward" targets). They go
# through fla's input guard and autotuner, which run on CPU since the
# interpreter shim answers driver queries. logsumexp_fwd is a forward-only
# helper (no autograd).
TARGETS = [
    Target("l2norm", l2_norm, l2_norm_ref, [Tensor("x", ROW_N)], DIMS, params=_l2_params, backward=True),
    Target(
        "rms_norm",
        rms_norm,
        rms_norm_ref,
        [Tensor("x", ROW_N), Tensor("weight", ("N",)), Tensor("bias", ("N",)), Tensor("residual", ROW_N)],
        DIMS,
        params=_rms_params,
        backward=True,
    ),
    # logsumexp_fwd computes and returns float32, so compare at float32
    # tolerance (with a low-precision `dtype`, the oracle allows that
    # dtype's rounding).
    Target(
        "logsumexp",
        logsumexp,
        logsumexp_ref,
        [Tensor("x", ROW_N)],
        DIMS,
        params=_lse_params,
        tolerances={torch.float16: (1e-4, 1e-4), torch.bfloat16: (1e-4, 1e-4)},
    ),
]
