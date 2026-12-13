"""FlagGems (https://github.com/FlagOpen/FlagGems): Triton versions of ATen ops.

FlagGems is a natural fit for differential fuzzing: every op has an exact
PyTorch counterpart, used here (in float64) as the reference.

Inputs are 3D so the ATen arguments can be fuzzed too: the reduction `dim`
(FlagGems runs a different kernel for the innermost dim than for the others),
`half_to_float` for the softmaxes, the accumulation `dtype` of cumsum, and a
normalized_shape spanning one or two trailing dims for rms_norm.
"""

import torch
from flag_gems.ops.cumsum import cumsum as gems_cumsum
from flag_gems.ops.log_softmax import log_softmax as gems_log_softmax
from flag_gems.ops.rms_norm import rms_norm as gems_rms_norm
from flag_gems.ops.softmax import softmax as gems_softmax

from gpu_kernel_fuzz import Dim, Params, Target, Tensor

BATCH = Dim(min=1, max=8, hints=(1, 2, 4, 8))
ROWS = Dim(min=1, max=256, hints=(1, 8, 32, 64, 128, 256))
COLS = Dim(min=1, max=16384)
DIMS = {"B": BATCH, "M": ROWS, "N": COLS}
BMN = ("B", "M", "N")

_HALF = (torch.float16, torch.bfloat16)
_softmax_params = Params(dim=(-1, 1, 0), half_to_float=(False, True))


def _half_to_float(x, half_to_float):
    # ATen only accepts half_to_float for half-precision inputs.
    return half_to_float and x.dtype in _HALF


def softmax(x, dim, half_to_float):
    return gems_softmax(x, dim, _half_to_float(x, half_to_float))


def log_softmax(x, dim, half_to_float):
    return gems_log_softmax(x, dim, _half_to_float(x, half_to_float))


def softmax_ref(x, dim, half_to_float):
    return torch.softmax(x, dim)


def log_softmax_ref(x, dim, half_to_float):
    return torch.log_softmax(x, dim)


_cumsum_params = Params(dim=(-1, 1, 0), dtype=(None, "float32", "float64"))
_DTYPES = {None: None, "float32": torch.float32, "float64": torch.float64}


def cumsum(x, dim, dtype):
    return gems_cumsum(x, dim=dim, dtype=_DTYPES[dtype])


def cumsum_ref(x, dim, dtype):
    return torch.cumsum(x, dim)


# normalized_shape over the last dim (weight [N]) or the last two ([M, N]).
_rms_params = Params(eps=(1e-6, 1e-5), norm_dims=(1, 2))


def rms_norm(x, weight, eps, norm_dims):
    w = weight if norm_dims == 2 else weight[0]
    return gems_rms_norm(x, list(x.shape[-norm_dims:]), w, eps)


def rms_norm_ref(x, weight, eps, norm_dims):
    w = weight if norm_dims == 2 else weight[0]
    axes = tuple(range(-norm_dims, 0))
    return x * torch.rsqrt(x.pow(2).mean(axes, keepdim=True) + eps) * w


TARGETS = [
    Target("softmax", softmax, softmax_ref, [Tensor("x", BMN)], DIMS, params=_softmax_params),
    Target("log_softmax", log_softmax, log_softmax_ref, [Tensor("x", BMN)], DIMS, params=_softmax_params),
    # Prefix sums lose precision with length; allow for one output rounding
    # plus float32 accumulation.
    Target(
        "cumsum",
        cumsum,
        cumsum_ref,
        [Tensor("x", BMN)],
        DIMS,
        params=_cumsum_params,
        tolerances={torch.float32: (1e-4, 1e-4), torch.float16: (3e-2, 1e-2), torch.bfloat16: (2e-1, 2e-2)},
    ),
    Target(
        "rms_norm",
        rms_norm,
        rms_norm_ref,
        [Tensor("x", BMN), Tensor("weight", ("M", "N"))],
        DIMS,
        params=_rms_params,
    ),
]
