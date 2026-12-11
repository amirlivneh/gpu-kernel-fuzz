"""FlagGems (https://github.com/FlagOpen/FlagGems): Triton versions of ATen ops.

FlagGems is a natural fit for differential fuzzing: every op has an exact
PyTorch counterpart, used here (in float64) as the reference.
"""

import torch
from flag_gems.ops.cumsum import cumsum as gems_cumsum
from flag_gems.ops.log_softmax import log_softmax as gems_log_softmax
from flag_gems.ops.rms_norm import rms_norm as gems_rms_norm
from flag_gems.ops.softmax import softmax as gems_softmax

from gpu_kernel_fuzz import Dim, Target, Tensor

ROWS = Dim(min=1, max=256, hints=(1, 8, 32, 64, 128, 256))
COLS = Dim(min=1, max=16384)
DIMS = {"M": ROWS, "N": COLS}
ROW_N = ("M", "N")


def softmax(x):
    return gems_softmax(x, -1)


def log_softmax(x):
    return gems_log_softmax(x, -1)


def cumsum(x):
    return gems_cumsum(x, dim=-1)


def rms_norm(x, weight, eps):
    return gems_rms_norm(x, [x.shape[-1]], weight, eps)


def rms_norm_ref(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _eps(rng):
    return {"eps": rng.choice([1e-6, 1e-5])}


TARGETS = [
    Target("softmax", softmax, lambda x: torch.softmax(x, -1), [Tensor("x", ROW_N)], DIMS),
    Target("log_softmax", log_softmax, lambda x: torch.log_softmax(x, -1), [Tensor("x", ROW_N)], DIMS),
    # Prefix sums lose precision with length; allow for one output rounding
    # plus float32 accumulation.
    Target(
        "cumsum",
        cumsum,
        lambda x: torch.cumsum(x, -1),
        [Tensor("x", ROW_N)],
        DIMS,
        tolerances={torch.float32: (1e-4, 1e-4), torch.float16: (3e-2, 1e-2), torch.bfloat16: (2e-1, 2e-2)},
    ),
    Target("rms_norm", rms_norm, rms_norm_ref, [Tensor("x", ROW_N), Tensor("weight", ("N",))], DIMS, params=_eps),
]
