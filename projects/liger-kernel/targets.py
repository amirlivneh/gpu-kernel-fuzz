"""Liger-Kernel (https://github.com/linkedin/Liger-Kernel) kernels, forward and backward.

Each target calls the public functional API and compares it against a
float64 PyTorch reference built from the textbook definition.
"""

import torch
import torch.nn.functional as F
from liger_kernel.ops.experimental.embedding import LigerEmbeddingFunction
from liger_kernel.ops.llama4_rope import LigerLlama4RopeFunction
from liger_kernel.transformers.functional import (
    liger_cross_entropy,
    liger_dyt,
    liger_fused_add_rms_norm,
    liger_geglu,
    liger_group_norm,
    liger_jsd,
    liger_kl_div,
    liger_layer_norm,
    liger_modulated_rms_norm,
    liger_poly_norm,
    liger_qwen2vl_mrope,
    liger_relu_squared,
    liger_rms_norm,
    liger_rope,
    liger_softmax,
    liger_sparsemax,
    liger_swiglu,
    liger_tvd,
)
from liger_kernel.megatron import LigerMegatronSwiGLU

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
from gpu_kernel_fuzz.spec import VALUE_DISTRIBUTIONS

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


# --- GPU SM count on CPU -------------------------------------------------------
# Liger's norm backwards split the rows over one program per SM and sum the
# per-program weight gradients afterwards. Off-GPU they use sm_count = 1, so
# the interpreter only ever ran one program doing every row: the row split,
# programs with no rows and cross-program races never ran. dyt's backward has
# no SM count off-GPU at all. num_sms re-creates these host functions with
# the count a GPU with that many SMs would use (132 = H100); None keeps
# Liger's own choice.
NUM_SMS = (None, 2, 3, 4, 7, 132)
# dyt's backward cannot run off-GPU without a count, so its default is 1.
DYT_NUM_SMS = (1, 2, 3, 4, 7, 132)

_SM_COUNT_FUNCTIONS = (
    ("liger_kernel.ops.rms_norm", "rms_norm_backward"),
    ("liger_kernel.ops.layer_norm", "layer_norm_backward"),
    ("liger_kernel.ops.poly_norm", "poly_norm_backward"),
    ("liger_kernel.ops.fused_add_rms_norm", "fused_add_rms_norm_backward"),
    ("liger_kernel.ops.modulated_rms_norm", "modulated_rms_norm_backward"),
    ("liger_kernel.ops.dyt", "liger_dyt_bwd"),
)


def _set_num_sms(num_sms):
    import importlib
    import inspect
    import re
    import textwrap

    for module_name, name in _SM_COUNT_FUNCTIONS:
        module = importlib.import_module(module_name)
        original = getattr(getattr(module, name), "_liger_original", getattr(module, name))
        if num_sms is None:
            setattr(module, name, original)
            continue
        lines, first = inspect.getsourcelines(original)
        source = textwrap.dedent("".join(lines))
        source, n = re.subn(r"^(\s*)sm_count = 1$", rf"\1sm_count = {num_sms}", source, flags=re.M)
        if not n:
            # dyt: take the NPU branch, with its core count set to num_sms.
            source, n = re.subn(r"^(\s*)device = infer_device\(\)$", r'\1device = "npu"', source, flags=re.M)
            source, m = re.subn(r"get_npu_core_count\(\)", str(num_sms), source)
            n = min(n, m)
        if not n:
            raise RuntimeError(f"{module_name}.{name} no longer sets its SM count the way _set_num_sms expects")
        # Keep the original line numbers, so coverage and tracebacks point at Liger's file.
        code = compile("\n" * (first - 1) + source, inspect.getsourcefile(original), "exec")
        exec(code, module.__dict__)
        getattr(module, name)._liger_original = original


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
    num_sms=NUM_SMS,
)


def rms_norm(X, W, eps, offset, casting_mode, in_place, num_sms=None):
    _set_num_sms(num_sms)
    out = liger_rms_norm(X, W, eps, offset=offset, casting_mode=casting_mode, in_place=in_place)
    return _CopyGrad.apply(out) if in_place else out


class _NoneModeRMSNorm(torch.autograd.Function):
    """Liger's casting_mode="none" arithmetic, for the reference in fp16/bf16.

    In that mode Liger computes and saves the inverse RMS in the input dtype,
    and its backward forms rstd * m * (1 - rstd^2 * x^2 / n). When rows are
    short (one column, issue 102) that difference cancels to one rounding
    step of the saved rstd. PyTorch's own autograd rounds differently, so it
    is no measure of what this mode can achieve. The oracle compares the
    kernel's error with this reference's error in the case dtype; the exact
    float64 reference is unchanged.
    """

    @staticmethod
    def forward(ctx, X, W, eps, offset):
        dt = X.dtype
        mean_square = X.float().pow(2).mean(-1, keepdim=True).to(dt)
        rstd = torch.rsqrt(mean_square + torch.tensor(eps, dtype=dt))
        ctx.save_for_backward(X, W, rstd)
        ctx.offset = offset
        return X * rstd * (torch.tensor(offset, dtype=dt) + W)

    @staticmethod
    def backward(ctx, dY):
        X, W, rstd = ctx.saved_tensors
        Xf, r = X.float(), rstd.float()
        m = dY.float() * (W.float() + ctx.offset)
        c = -r.pow(3) * (m * Xf).mean(-1, keepdim=True)
        dX = (r * m + c * Xf).to(X.dtype)
        dW = (dY.float() * Xf * r).reshape(-1, X.shape[-1]).sum(0).to(W.dtype)
        return dX, dW, None, None


def rms_norm_ref(X, W, eps, offset, casting_mode, in_place, num_sms=None):
    if casting_mode == "none" and X.dtype in (torch.float16, torch.bfloat16):
        return _NoneModeRMSNorm.apply(X, W, eps, offset)
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * (offset + W)


# --- LayerNorm ---------------------------------------------------------------
def layer_norm(X, W, B, eps, num_sms=None):
    _set_num_sms(num_sms)
    return liger_layer_norm(X, W, B, eps)


def layer_norm_ref(X, W, B, eps, num_sms=None):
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


# --- Distribution losses -------------------------------------------------------
# KL, JSD and TVD take [tokens, vocab] rows and loop over the vocabulary in
# blocks, so the vocabulary goes past the block limits (16384 and 65536).
# Inputs are used as given: the formulas hold for any log-space values, so no
# softmax is applied (it would round differently in the case dtype and in the
# float64 reference). Values stay in a range where exp() is finite in
# float32; "large" inputs overflow there in PyTorch as well.
DIST_VOCAB = Dim(min=1, max=70000, hints=(16, 1024, 8192, 16384, 32768, 65536))
LOG_VALUES = ("normal", "small", "constant", "zeros", "tiny", "ties")
# Classes that stay inside float16 range when squared and summed. A constant
# group has zero variance, so its normalized value is rounding noise.
STABLE_VALUES = ("normal", "small", "zeros", "tiny", "peaked", "ties")

_kl_params = Params(reduction=("batchmean", "sum", "mean", "none"), log_target=(False, True))


def kl_div(input, target, reduction, log_target):
    # Without log_target the target is a probability: use its magnitude.
    t = target if log_target else target.abs()
    return liger_kl_div(input, t, reduction=reduction, log_target=log_target)


def kl_div_ref(input, target, reduction, log_target):
    t = target if log_target else target.abs()
    return F.kl_div(input, t, reduction=reduction, log_target=log_target)


def _row_labels(seed, n_rows, ignore_index, device="cpu"):
    """Per-row labels, about a third of them ignore_index; row 0 is always kept."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(10, 20, (n_rows,), generator=gen)
    labels[torch.rand(n_rows, generator=gen) < 0.3] = ignore_index
    labels[0] = 10
    return labels.to(device)


_jsd_params = Params(beta=(0.5, 0.0, 1.0, 0.1), use_labels=(False, True), ignore_index=(-100, 3), label_seed=Seed())


def jsd(input, target, beta, use_labels, ignore_index, label_seed):
    labels = _row_labels(label_seed, input.shape[0], ignore_index, input.device) if use_labels else None
    return liger_jsd(input, target, shift_labels=labels, beta=beta, ignore_index=ignore_index)


def jsd_ref(input, target, beta, use_labels, ignore_index, label_seed):
    X, Y = input, target  # log Q (student), log P (teacher)
    Q, P = X.exp(), Y.exp()
    if beta == 0.0:
        loss = P * (Y - X)
    elif beta == 1.0:
        loss = Q * (X - Y)
    else:
        log_m = (beta * P + (1 - beta) * Q).log()
        loss = beta * P * (Y - log_m) + (1 - beta) * Q * (X - log_m)
    keep = torch.ones(X.shape[0], dtype=torch.bool)
    if use_labels:
        keep = _row_labels(label_seed, X.shape[0], ignore_index) != ignore_index
    return (loss * keep[:, None]).sum() / keep.sum()


_tvd_params = Params(
    reduction=("batchmean", "sum", "mean", "none"), use_labels=(False, True), ignore_index=(-100, 3), label_seed=Seed()
)


def tvd(p, q, reduction, use_labels, ignore_index, label_seed):
    labels = _row_labels(label_seed, p.shape[0], ignore_index, p.device) if use_labels else None
    return liger_tvd(p, q, shift_labels=labels, reduction=reduction, ignore_index=ignore_index)


def tvd_ref(p, q, reduction, use_labels, ignore_index, label_seed):
    keep = torch.ones(p.shape[0], dtype=torch.bool)
    if use_labels:
        keep = _row_labels(label_seed, p.shape[0], ignore_index) != ignore_index
    loss = 0.5 * (p - q).abs() * keep[:, None]
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    n = keep.sum()
    return loss.sum() / (n if reduction == "batchmean" else n * p.shape[1])


# --- Element-wise and norm layers ------------------------------------------------
# Dynamic Tanh: y = tanh(alpha * x) * gamma + beta. Its backward sizes its
# buffers from the GPU's SM count, so on CPU it runs with num_sms set.
def dyt(x, alpha, gamma, beta, use_beta, num_sms=None):
    _set_num_sms(num_sms)
    return liger_dyt(x, alpha, gamma, beta if use_beta else None)


def dyt_ref(x, alpha, gamma, beta, use_beta, num_sms=None):
    y = torch.tanh(alpha * x) * gamma
    return y + beta if use_beta else y


def relu_squared(x):
    return liger_relu_squared(x)


def relu_squared_ref(x):
    return torch.relu(x) ** 2


def sparsemax(x, dim):
    return liger_sparsemax(x, dim=dim)


def sparsemax_ref(x, dim):
    z = torch.sort(x, dim=dim, descending=True).values
    shape = [1] * x.dim()
    shape[dim] = -1
    k = torch.arange(1, x.shape[dim] + 1, dtype=x.dtype).view(shape)
    cssv = z.cumsum(dim) - 1
    k_z = (z * k > cssv).sum(dim=dim, keepdim=True)
    tau = cssv.gather(dim, k_z - 1) / k_z
    return torch.clamp(x - tau, min=0)


# PolyNorm: y = w0 * norm(x^3) + w1 * norm(x^2) + w2 * norm(x) + b, with
# norm(u) = u / sqrt(mean(u^2) + eps).
def poly_norm(X, W, B, eps, in_place, num_sms=None):
    _set_num_sms(num_sms)
    # Liger's module holds a 0-d bias; its backward returns a 0-d gradient.
    out = liger_poly_norm(X, W, B.reshape(()), eps=eps, in_place=in_place)
    return _CopyGrad.apply(out) if in_place else out


def poly_norm_ref(X, W, B, eps, in_place, num_sms=None):
    def norm(u):
        return u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + eps)

    return W[0] * norm(X**3) + W[1] * norm(X**2) + W[2] * norm(X) + B


# GroupNorm over [batch, groups * channels_per_group, hidden].
def group_norm(X, W, B, eps):
    b, g, k, h = X.shape
    return liger_group_norm(X.reshape(b, g * k, h), W.reshape(-1), B.reshape(-1), g * k, g, eps)


def group_norm_ref(X, W, B, eps):
    b, g, k, h = X.shape
    return F.group_norm(X.reshape(b, g * k, h), g, W.reshape(-1), B.reshape(-1), eps)


# Fused residual add + RMSNorm: returns (normed, residual sum).
def fused_add_rms_norm(X, R, W, eps, offset, casting_mode, in_place, num_sms=None):
    _set_num_sms(num_sms)
    out, residual = liger_fused_add_rms_norm(X, R, W, eps, offset=offset, casting_mode=casting_mode, in_place=in_place)
    return (_CopyGrad.apply(out), _CopyGrad.apply(residual)) if in_place else (out, residual)


def fused_add_rms_norm_ref(X, R, W, eps, offset, casting_mode, in_place, num_sms=None):
    S = X + R
    return rms_norm_ref(S, W, eps, offset, casting_mode, in_place), S


# Modulated RMSNorm (AdaLN): rms_norm(X) * (offset + W) * (1 + scale) + shift,
# with one scale/shift row per batch entry, shared along the sequence.
_mod_params = Params(
    eps=(1e-6, 1e-5),
    offset=(0.0, 1.0),
    casting_mode=("llama", "gemma", "none"),
    in_place=(False, True),
    use_weight=(True, False),
    use_shift=(True, False),
    num_sms=NUM_SMS,
)


def modulated_rms_norm(X, W, scale, shift, eps, offset, casting_mode, in_place, use_weight, use_shift, num_sms=None):
    _set_num_sms(num_sms)
    out = liger_modulated_rms_norm(
        X, W if use_weight else None, scale, shift if use_shift else None, eps=eps, offset=offset,
        casting_mode=casting_mode, in_place=in_place,
    )
    return _CopyGrad.apply(out) if in_place else out


def modulated_rms_norm_ref(X, W, scale, shift, eps, offset, casting_mode, in_place, use_weight, use_shift, num_sms=None):
    if casting_mode == "none" and X.dtype in (torch.float16, torch.bfloat16):
        # Liger saves the inverse RMS in the input dtype here too; see _NoneModeRMSNorm.
        y = _NoneModeRMSNorm.apply(X, W if use_weight else torch.ones_like(W), eps, offset if use_weight else 0.0)
    else:
        y = X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps)
        if use_weight:
            y = y * (offset + W)
    y = y * (1.0 + scale[:, None, :])
    return y + shift[:, None, :] if use_shift else y


# --- Embedding (experimental) ------------------------------------------------------
def _token_ids(seed, shape, vocab, device="cpu"):
    return torch.randint(0, vocab, shape, generator=torch.Generator().manual_seed(seed)).to(device)


def embedding(W, shape_like, ids_seed):
    ids = _token_ids(ids_seed, shape_like.shape, W.shape[0], W.device)
    return LigerEmbeddingFunction.apply(W, ids)


def embedding_ref(W, shape_like, ids_seed):
    return F.embedding(_token_ids(ids_seed, shape_like.shape, W.shape[0]), W)


# --- Rotary position embeddings -----------------------------------------------------
# q and k are generated as [batch, seq, heads, head_dim] (a projection output)
# and transposed to [batch, heads, seq, head_dim], as attention layers do.
# The cos/sin tables repeat their first half (the cat(freqs, freqs) layout);
# an odd head_dim is cut to even. Liger rotates such a q/k in place by
# design, so the kernels get a copy with the same strides.
def _even(x):
    return x[..., : x.shape[-1] // 2 * 2]


def _table(t):
    t = _even(t)
    h = t.shape[-1] // 2
    return torch.cat([t[..., :h], t[..., :h]], dim=-1)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def _same_layout_copy(x):
    return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device).copy_(x)


def _qk(q, k):
    return _even(q).transpose(1, 2), _even(k).transpose(1, 2)


def rope(q, k, cos, sin, batched_table):
    q, k = _qk(q, k)
    cos, sin = _table(cos), _table(sin)
    if not batched_table:
        cos, sin = cos[:1], sin[:1]
    return liger_rope(_same_layout_copy(q), _same_layout_copy(k), cos, sin)


def rope_ref(q, k, cos, sin, batched_table):
    q, k = _qk(q, k)
    cos, sin = _table(cos), _table(sin)
    if not batched_table:
        cos, sin = cos[:1], sin[:1]
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def _mrope_section(head_dim):
    half = head_dim // 2
    t = half // 4
    h = (half - t) // 2
    return [t, h, half - t - h]


def _mrope_tables(cos, sin, head_dim):
    # HF Qwen2-VL: each section of the last dim takes its table from one of
    # the three position axes (temporal, height, width), in turn.
    section = [n for n in _mrope_section(head_dim) * 2]
    pick = lambda m: torch.cat([part[i % 3] for i, part in enumerate(m.split(section, dim=-1))], dim=-1).unsqueeze(1)  # noqa: E731
    return pick(cos), pick(sin)


def qwen2vl_mrope(q, k, cos, sin):
    q, k = _qk(q, k)
    cos, sin = _table(cos), _table(sin)
    return liger_qwen2vl_mrope(_same_layout_copy(q), _same_layout_copy(k), cos, sin, _mrope_section(q.shape[-1]))


def qwen2vl_mrope_ref(q, k, cos, sin):
    q, k = _qk(q, k)
    c, s = _mrope_tables(_table(cos), _table(sin), q.shape[-1])
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


# Llama 4 rotates pairs (x[2i], x[2i+1]) by a complex frequency per position.
def llama4_rope(q, k, freqs):
    q, k = _even(q), _even(k)
    freqs_cis = torch.view_as_complex(freqs[:, : q.shape[-1] // 2].float().contiguous())
    return LigerLlama4RopeFunction.apply(q.clone(), k.clone(), freqs_cis)


def llama4_rope_ref(q, k, freqs):
    q, k = _even(q), _even(k)
    f = torch.view_as_complex(freqs[:, : q.shape[-1] // 2].float().double().contiguous())[None, :, None, :]

    def rotate(x):
        xc = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
        return torch.view_as_real(xc * f).flatten(3)

    return rotate(q), rotate(k)


def _magnitude(**kw):
    # RoPE's x0 * cos - x1 * sin cancels: in fp16/bf16 each rounded product is
    # off by up to half an ulp of max|x|, whatever |out| is. Scale atol by that.
    return max([1.0] + [float(v.abs().max()) for v in kw.values() if torch.is_tensor(v) and v.is_floating_point() and v.numel()])


def _modulated_magnitude(X, W, scale, shift, use_weight, use_shift, offset, **_):
    # out = y * (1 + scale) + shift cancels when the two terms have opposite
    # signs; each rounded term is off by half an ulp of its own size.
    gain = (1.0 + scale.abs()).max() * ((offset + W).abs().max() if use_weight else 1.0)
    bound = float(X.shape[-1]) ** 0.5 * float(gain) + (float(shift.abs().max()) if use_shift else 0.0)
    return max(1.0, min(bound, float(gain) * 8.0 + (float(shift.abs().max()) if use_shift else 0.0)))


RMS_VARIANT_VALUES = ("normal", "zeros", "ties")
DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")
DIST = {"M": ROWS, "V": DIST_VOCAB}
BHSD = {
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "S": Dim(min=1, max=128, hints=(1, 16, 64, 128)),
    "HQ": Dim(min=1, max=16, hints=(1, 4, 8, 16)),
    "HK": Dim(min=1, max=8, hints=(1, 2, 4, 8)),
    "D": Dim(min=2, max=256, hints=(16, 32, 64, 128, 256)),
}
QK_INPUTS = [Tensor("q", ("B", "S", "HQ", "D")), Tensor("k", ("B", "S", "HK", "D"))]

# A constant row has zero variance, so one float32 step in the mean is
# multiplied by rstd (about 1/sqrt(eps)): every implementation is that far off
# (issues 2, 3, 20 and 21).
LAYER_NORM_VALUES = tuple(v for v in VALUE_DISTRIBUTIONS if v != "constant")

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
        params=Params(eps=(1e-6, 1e-5), num_sms=NUM_SMS),
        values=LAYER_NORM_VALUES,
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
    Target(
        "kl_div",
        kl_div,
        kl_div_ref,
        [Tensor("input", ("M", "V")), Tensor("target", ("M", "V"))],
        DIST,
        params=_kl_params,
        values=LOG_VALUES,
        backward=True,
        grad_inputs=("input",),
    ),
    Target(
        "jsd",
        jsd,
        jsd_ref,
        [Tensor("input", ("M", "V")), Tensor("target", ("M", "V"))],
        DIST,
        params=_jsd_params,
        # Constant rows make every element round log(M) the same way, so one
        # float32 step adds up over the vocabulary instead of averaging out
        # (issue 79).
        values=tuple(v for v in LOG_VALUES if v != "constant"),
        backward=True,
        grad_inputs=("input",),
    ),
    Target(
        "tvd",
        tvd,
        tvd_ref,
        [Tensor("p", ("M", "V")), Tensor("q", ("M", "V"))],
        DIST,
        params=_tvd_params,
        values=LOG_VALUES,
        backward=True,
        grad_inputs=("p",),
    ),
    Target(
        "dyt",
        dyt,
        dyt_ref,
        [Tensor("x", ROW_N), Tensor("alpha", ("ONE",)), Tensor("gamma", ("N",)), Tensor("beta", ("N",))],
        {**DIMS, "ONE": Dim(min=1, max=1)},
        params=Params(use_beta=(True, False), num_sms=DYT_NUM_SMS),
        backward=True,
    ),
    Target("relu_squared", relu_squared, relu_squared_ref, [Tensor("x", ROW_N)], DIMS, backward=True),
    Target(
        "sparsemax",
        sparsemax,
        sparsemax_ref,
        [Tensor("x", ROW_N)],
        # The kernel sorts and scans each row; long rows are slow to interpret.
        {"M": ROWS, "N": Dim(min=1, max=2048)},
        params=Params(dim=(-1, 0)),
        # Exactly tied entries at the support threshold have no single
        # gradient, so value classes made of ties are left out.
        values=("normal", "small", "large", "mixed_scale", "peaked"),
        backward=True,
    ),
    Target(
        "poly_norm",
        poly_norm,
        poly_norm_ref,
        [Tensor("X", ROW_N), Tensor("W", ("THREE",)), Tensor("B", ("ONE",))],
        {**DIMS, "THREE": Dim(min=3, max=3), "ONE": Dim(min=1, max=1)},
        params=Params(eps=(1e-6, 1e-5), in_place=(False, True), num_sms=NUM_SMS),
        # x^3 overflows float16 for the larger value classes.
        values=LOG_VALUES,
        backward=True,
    ),
    Target(
        "group_norm",
        group_norm,
        group_norm_ref,
        [Tensor("X", ("B", "G", "K", "H")), Tensor("W", ("G", "K")), Tensor("B", ("G", "K"))],
        {
            "B": Dim(min=1, max=4, hints=(1, 2, 4)),
            "G": Dim(min=1, max=8, hints=(1, 2, 4, 8)),
            "K": Dim(min=1, max=8, hints=(1, 2, 4, 8)),
            "H": Dim(min=1, max=4096),
        },
        params=_eps,
        values=STABLE_VALUES,
        backward=True,
    ),
    Target(
        "fused_add_rms_norm",
        fused_add_rms_norm,
        fused_add_rms_norm_ref,
        [Tensor("X", ROW_N), Tensor("R", ROW_N), Tensor("W", ("N",))],
        DIMS,
        params=_rms_params,
        # The kernel normalizes the rounded sum; near eps that rounding dominates.
        values=RMS_VARIANT_VALUES,
        backward=True,
    ),
    Target(
        "modulated_rms_norm",
        modulated_rms_norm,
        modulated_rms_norm_ref,
        [Tensor("X", ("B", "T", "N")), Tensor("W", ("N",)), Tensor("scale", ("B", "N")), Tensor("shift", ("B", "N"))],
        {"B": Dim(min=1, max=4, hints=(1, 2, 4)), "T": Dim(min=1, max=32, hints=(1, 8, 16, 32)), "N": HIDDEN},
        params=_mod_params,
        values=RMS_VARIANT_VALUES,
        atol_scale=_modulated_magnitude,
        backward=True,
    ),
    Target(
        "embedding",
        embedding,
        embedding_ref,
        [Tensor("W", ("V", "D")), Tensor("shape_like", ("B", "S"), dtype=torch.int64)],
        {
            "V": Dim(min=1, max=4096),
            "D": Dim(min=1, max=1024, hints=(16, 64, 128, 256, 512, 1024)),
            "B": Dim(min=1, max=4, hints=(1, 2, 4)),
            "S": Dim(min=1, max=512, hints=(16, 64, 128, 256, 512)),
        },
        params=Params(ids_seed=Seed()),
        backward=True,
        grad_inputs=("W",),
    ),
    Target(
        "rope",
        rope,
        rope_ref,
        QK_INPUTS + [Tensor("cos", ("B", "S", "D"), values="unit"), Tensor("sin", ("B", "S", "D"), values="unit")],
        BHSD,
        params=Params(batched_table=(False, True)),
        backward=True,
        grad_inputs=("q", "k"),
        atol_scale=_magnitude,
    ),
    Target(
        "qwen2vl_mrope",
        qwen2vl_mrope,
        qwen2vl_mrope_ref,
        QK_INPUTS + [Tensor("cos", ("AXES", "B", "S", "D"), values="unit"), Tensor("sin", ("AXES", "B", "S", "D"), values="unit")],
        {**BHSD, "AXES": Dim(min=3, max=3), "D": Dim(min=8, max=256, hints=(16, 32, 64, 128, 256))},
        backward=True,
        grad_inputs=("q", "k"),
        atol_scale=_magnitude,
    ),
    Target(
        "llama4_rope",
        llama4_rope,
        llama4_rope_ref,
        QK_INPUTS + [Tensor("freqs", ("S", "D", "TWO"), dtype=torch.float32, values="unit")],
        # One program per (token, head): keep the grid small for the interpreter.
        {
            "B": Dim(min=1, max=2, hints=(1, 2)),
            "S": Dim(min=1, max=24, hints=(1, 8, 16)),
            "HQ": Dim(min=1, max=4, hints=(1, 2, 4)),
            "HK": Dim(min=1, max=4, hints=(1, 2, 4)),
            "D": Dim(min=2, max=1024, hints=(16, 32, 48, 64, 96, 128, 192, 256, 512)),
            "TWO": Dim(min=2, max=2),
        },
        backward=True,
        grad_inputs=("q", "k"),
        atol_scale=_magnitude,
    ),
]
