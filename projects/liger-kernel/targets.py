"""Liger-Kernel (https://github.com/linkedin/Liger-Kernel) kernels, forward and backward.

Each target calls the public functional API and compares it against a
float64 PyTorch reference built from the textbook definition.
"""

import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import (
    liger_cross_entropy,
    liger_geglu,
    liger_layer_norm,
    liger_rms_norm,
    liger_softmax,
    liger_swiglu,
)
from liger_kernel.megatron import LigerMegatronSwiGLU

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
# Liger's softmax switches to a multi-block kernel above 65536 columns
# (MAX_FUSED_SIZE); interpreter coverage showed that kernel never ran with
# HIDDEN alone.
# The fused gate-up kernel takes one [tokens, 2 * ffn] buffer and uses a
# single block per row, so ffn may go up to MAX_FUSED_SIZE (65536).
FFN = Dim(min=1, max=65536, hints=(16, 64, 256, 1024, 4096, 8192, 16384, 32768, 65536))
SOFTMAX_COLS = Dim(min=1, max=262144, hints=(16, 64, 256, 1024, 4096, 8192, 65536, 131072, 196608))


_eps = Params(eps=(1e-6, 1e-5))


class _CopyGrad(torch.autograd.Function):
    """Identity whose backward hands on a copy of the upstream gradient.

    Liger's in_place options write the gradient over the upstream gradient
    buffer by design; the copy lets those code paths run without that write
    reaching the fuzzer's buffer (which would be reported as a mutation)."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.clone()


# --- RMSNorm -----------------------------------------------------------------
# offset 1.0 is Gemma's (1 + W) scaling; casting_mode picks where values are
# upcast ("llama": only the inverse RMS in fp32, "gemma": everything in fp32,
# "none": the input dtype throughout); in_place makes the backward write dX
# over dY.
_rms_params = Params(
    eps=(1e-6, 1e-5),
    offset=(0.0, 1.0),
    casting_mode=("llama", "gemma", "none"),
    in_place=(False, True),
)


def rms_norm(X, W, eps, offset, casting_mode, in_place):
    out = liger_rms_norm(X, W, eps, offset=offset, casting_mode=casting_mode, in_place=in_place)
    return _CopyGrad.apply(out) if in_place else out


def rms_norm_ref(X, W, eps, offset, casting_mode, in_place):
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * (offset + W)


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
_fused_gate_up_params = Params(in_place=(False, True), three_d=(False, True), pad=(0, 0, 1, 7))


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


# --- Cross entropy -------------------------------------------------------------
# Every option of the public API that changes what is computed: class weights,
# ignore_index (with a fraction of labels ignored), reduction, label
# smoothing, z-loss (lse_square_scale, returned separately with
# return_z_loss), logit softcapping, fp32 loss output and the in-place
# backward. The reference is Liger's own test reference (CrossEntropyWithZLoss
# in test/transformers/test_cross_entropy.py) in float64.
VOCAB = Dim(min=1, max=131072, hints=(16, 1024, 32000, 65536, 128256))

_ce_params = Params(
    label_seed=Seed(),
    ignore_index=(-100, 0, 7),
    ignore=(0.0, 0.0, 0.25, 0.9),
    reduction=("mean", "sum", "none"),
    use_weight=(False, True),
    label_smoothing=(0.0, 0.1, 1.0),
    lse_square_scale=(0.0, 1e-4),
    return_z_loss=(False, True),
    softcap=(None, 30.0),
    loss_fp32=(False, True),
    in_place=(False, True),
)


def _ce_labels(seed, ignore, ignore_index, n_rows, vocab):
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (n_rows,), generator=gen)
    drop = torch.rand(n_rows, generator=gen) < ignore
    drop[0] = False  # keep one label, so a mean over labels is defined
    labels[drop] = ignore_index
    return labels


def cross_entropy(logits, weight, label_seed, ignore_index, ignore, reduction, use_weight, label_smoothing,
                  lse_square_scale, return_z_loss, softcap, loss_fp32, in_place):
    labels = _ce_labels(label_seed, ignore, ignore_index, *logits.shape).to(logits.device)
    # The forward stores the gradient over the logits buffer when they need a
    # gradient (documented in cross_entropy_forward, to save memory), so the
    # kernel gets a copy; the copy is part of the autograd graph.
    x = logits.clone()
    out = liger_cross_entropy(
        x,
        labels,
        weight=weight if use_weight else None,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
        lse_square_scale=lse_square_scale,
        softcap=softcap,
        return_z_loss=return_z_loss,
        loss_dtype=torch.float32 if loss_fp32 else None,
        in_place=in_place,
    )
    if not return_z_loss:
        return out
    # z_loss is a logged part of the loss; its gradient flows through loss.
    return out.loss, out.z_loss.detach()


def cross_entropy_ref(logits, weight, label_seed, ignore_index, ignore, reduction, use_weight, label_smoothing,
                      lse_square_scale, return_z_loss, softcap, loss_fp32, in_place):
    labels = _ce_labels(label_seed, ignore, ignore_index, *logits.shape)
    x = softcap * torch.tanh(logits / softcap) if softcap else logits
    ce = F.cross_entropy(
        x,
        labels,
        weight=weight if use_weight else None,
        reduction=reduction,
        label_smoothing=label_smoothing,
        ignore_index=ignore_index,
    )
    keep = labels != ignore_index
    z = torch.where(keep, lse_square_scale * torch.logsumexp(x, dim=-1) ** 2, 0.0)
    if reduction == "mean":
        z = z.sum() / keep.sum()
    elif reduction == "sum":
        z = z.sum()
    loss = ce + z
    return (loss, z.detach()) if return_z_loss else loss


DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")

TARGETS = [
    Target(
        "rms_norm", rms_norm, rms_norm_ref, [Tensor("X", ROW_N), Tensor("W", ("N",))], DIMS, params=_rms_params, backward=True
    ),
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
    Target(
        "cross_entropy",
        cross_entropy,
        cross_entropy_ref,
        [Tensor("logits", ("M", "V")), Tensor("weight", ("V",), dtype=torch.float32, values="positive")],
        {"M": ROWS, "V": VOCAB},
        params=_ce_params,
        # Per-token losses are computed and reduced in fp32, then cast once.
        tolerances={torch.float16: (1e-3, 1e-3), torch.bfloat16: (1e-2, 1e-2)},
        backward=True,
        grad_inputs=("logits",),
    ),
]
