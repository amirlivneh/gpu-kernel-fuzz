"""Liger-Kernel (https://github.com/linkedin/Liger-Kernel) kernels, forward and backward.

Each target calls the public functional API and compares it against a
float64 PyTorch reference built from the textbook definition.
"""

import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import (
    liger_geglu,
    liger_layer_norm,
    liger_rms_norm,
    liger_softmax,
    liger_swiglu,
)
from liger_kernel.megatron import LigerMegatronSwiGLU

from gpu_kernel_fuzz import Dim, Target, Tensor

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
# Liger's softmax switches to a multi-block kernel above 65536 columns
# (MAX_FUSED_SIZE); interpreter coverage showed that kernel never ran with
# HIDDEN alone.
# The fused gate-up kernel takes one [tokens, 2 * ffn] buffer and uses a
# single block per row, so ffn may go up to MAX_FUSED_SIZE (65536).
FFN = Dim(min=1, max=65536, hints=(16, 64, 256, 1024, 4096, 8192, 16384, 32768, 65536))
SOFTMAX_COLS = Dim(min=1, max=262144, hints=(16, 64, 256, 1024, 4096, 8192, 65536, 131072, 196608))


def _eps(rng):
    return {"eps": rng.choice([1e-6, 1e-5])}


# --- RMSNorm -----------------------------------------------------------------
def rms_norm(X, W, eps):
    return liger_rms_norm(X, W, eps, offset=0.0, casting_mode="llama", in_place=False)


def rms_norm_ref(X, W, eps):
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * W


# --- LayerNorm ---------------------------------------------------------------
def layer_norm(X, W, B, eps):
    return liger_layer_norm(X, W, B, eps)


def layer_norm_ref(X, W, B, eps):
    return F.layer_norm(X, (X.shape[-1],), W, B, eps)


# --- Gated activations -------------------------------------------------------
def swiglu(a, b):
    return liger_swiglu(a, b)


def swiglu_ref(a, b):
    return F.silu(a) * b


# Fused gate-up SwiGLU (LigerFusedGateUpSiLUMulFunction), reached through its
# public Megatron module. Gate and up are generated separately and
# concatenated into the fused buffer, so autograd splits the gradient back.
# Params cover the module's options and the fused buffer's layout: in_place
# backward (gradient written over the saved activation), 3D
# [seq, batch, 2 * ffn] input, and a row-padded (non-contiguous) buffer.
def _fused_gate_up_params(rng):
    return {
        "in_place": rng.choice([False, True]),
        "three_d": rng.choice([False, True]),
        "pad": rng.choice([0, 0, 1, 7]),
    }


def swiglu_fused_gate_up(a, b, in_place, three_d, pad):
    y = torch.cat([a, b], dim=-1)
    if pad:
        y = F.pad(y, (0, pad))[:, : y.shape[-1]]
    if three_d:
        y = y.view(1, *y.shape) if y.is_contiguous() else y.unsqueeze(0)
    out = LigerMegatronSwiGLU(in_place=in_place)(y)
    return out.reshape(a.shape)


def swiglu_fused_gate_up_ref(a, b, in_place, three_d, pad):
    return F.silu(a) * b


def geglu(a, b):
    return liger_geglu(a, b)


def geglu_ref(a, b):
    return F.gelu(a, approximate="tanh") * b


# --- Softmax -----------------------------------------------------------------
def softmax(x):
    return liger_softmax(x)


def softmax_ref(x):
    return torch.softmax(x, dim=-1)


DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")

TARGETS = [
    Target("rms_norm", rms_norm, rms_norm_ref, [Tensor("X", ROW_N), Tensor("W", ("N",))], DIMS, params=_eps, backward=True),
    Target(
        "layer_norm",
        layer_norm,
        layer_norm_ref,
        [Tensor("X", ROW_N), Tensor("W", ("N",)), Tensor("B", ("N",))],
        DIMS,
        params=_eps,
        backward=True,
    ),
    Target("swiglu", swiglu, swiglu_ref, [Tensor("a", ROW_N), Tensor("b", ROW_N)], DIMS, backward=True),
    Target(
        "swiglu_fused_gate_up",
        swiglu_fused_gate_up,
        swiglu_fused_gate_up_ref,
        [Tensor("a", ROW_N), Tensor("b", ROW_N)],
        {"M": ROWS, "N": FFN},
        params=_fused_gate_up_params,
        backward=True,
    ),
    Target(
        "geglu",
        geglu,
        geglu_ref,
        [Tensor("a", ROW_N), Tensor("b", ROW_N)],
        DIMS,
        # 0.5 * a * (1 + tanh(...)) cancels for negative a, so any float32
        # tanh-GELU (PyTorch's included) is off by ~1e-5 absolute there.
        tolerances={torch.float32: (1e-4, 1e-4)},
        backward=True,
    ),
    Target("softmax", softmax, softmax_ref, [Tensor("x", ROW_N)], {"M": ROWS, "N": SOFTMAX_COLS}, backward=True),
]
