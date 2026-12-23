"""Liger-Kernel (https://github.com/linkedin/Liger-Kernel) kernels, forward and backward.

Each target calls the public functional API and compares it against a
float64 PyTorch reference built from the textbook definition.
"""

import torch
import torch.nn.functional as F
from liger_kernel.ops.experimental.embedding import LigerEmbeddingFunction
from liger_kernel.ops.fused_moe import LigerFusedMoEFunction
from liger_kernel.ops.llama4_rope import LigerLlama4RopeFunction
from liger_kernel.transformers.grpo_loss import triton_grpo_loss
from liger_kernel.transformers.functional import (
    liger_attn_res,
    liger_cross_entropy,
    liger_dyt,
    liger_fused_add_rms_norm,
    liger_fused_linear_cross_entropy,
    liger_fused_linear_jsd,
    liger_fused_linear_kl_div,
    liger_fused_neighborhood_attention,
    liger_geglu,
    liger_group_norm,
    liger_jsd,
    liger_kl_div,
    liger_layer_norm,
    liger_modulated_rms_norm,
    liger_multi_token_attention,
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
from gpu_kernel_fuzz import reference as ref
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

    With input_dtype_m (the modulated kernel, issue 104), m = dY * (W + offset)
    and its first product rstd * m are also rounded to the input dtype, as
    there: that kernel adds the offset as a constexpr, so W + offset, m and
    rstd * m stay in the input dtype. The plain kernel adds a float32 offset,
    so m and rstd * m are float32.
    """

    @staticmethod
    def forward(ctx, X, W, eps, offset, input_dtype_m=False):
        dt = X.dtype
        mean_square = X.float().pow(2).mean(-1, keepdim=True).to(dt)
        rstd = torch.rsqrt(mean_square + torch.tensor(eps, dtype=dt))
        ctx.save_for_backward(X, W, rstd)
        ctx.offset = offset
        ctx.input_dtype_m = input_dtype_m
        return X * rstd * (torch.tensor(offset, dtype=dt) + W)

    @staticmethod
    def backward(ctx, dY):
        X, W, rstd = ctx.saved_tensors
        Xf, r = X.float(), rstd.float()
        if ctx.input_dtype_m:
            m_low = dY * (W + ctx.offset)
            m, first = m_low.float(), (rstd * m_low).float()
        else:
            m = dY.float() * (W.float() + ctx.offset)
            first = r * m
        c = -r.pow(3) * (m * Xf).mean(-1, keepdim=True)
        dX = (first + c * Xf).to(X.dtype)
        dW = (dY.float() * Xf * r).reshape(-1, X.shape[-1]).sum(0).to(W.dtype)
        return dX, dW, None, None, None


def rms_norm_ref(X, W, eps, offset, casting_mode, in_place, num_sms=None):
    if casting_mode == "none" and X.dtype in (torch.float16, torch.bfloat16):
        return _NoneModeRMSNorm.apply(X, W, eps, offset)
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * (offset + W)


# --- LayerNorm ---------------------------------------------------------------
def layer_norm(X, W, B, eps, num_sms=None):
    _set_num_sms(num_sms)
    return liger_layer_norm(X, W, B, eps)


def layer_norm_ref(X, W, B, eps, num_sms=None):
    # In float32, Liger's arithmetic: see gpu_kernel_fuzz/reference.py (issue 3).
    return ref.layer_norm_ref(X, W, B, eps)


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
        y = _NoneModeRMSNorm.apply(X, W if use_weight else torch.ones_like(W), eps, offset if use_weight else 0.0, True)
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



# --- Fused linear + loss (the lm_head matmul fused with the loss) --------------
# Liger computes x @ W.T chunk by chunk in the input dtype and the loss and its
# gradient in fp32, so the logits round once to the input dtype. The
# reference uses the exact logits; atol scales with sum_k |x_ik| |w_jk| (the
# size of that rounding), via the logits' largest magnitude.
def _flce_logits(x, W, b, use_bias):
    out = x @ W.T
    return out + b if use_bias else out


def _lm_head_scale(x, W, **_):
    return max(1.0, float((x.abs() @ W.abs().T).max()))


def _distill_scale(student, student_W, temperature, teacher=None, teacher_W=None, **_):
    s = float((student.abs() @ student_W.abs().T).max())
    if teacher is not None:
        s = max(s, float((teacher.abs() @ teacher_W.abs().T).max()))
    return max(1.0, s / temperature)


_flce_params = Params(
    label_seed=Seed(),
    ignore_index=(-100, 0),
    ignore=(0.0, 0.25, 0.9),
    reduction=("mean", "sum", "none"),
    use_bias=(False, True),
    use_weight=(False, True),
    label_smoothing=(0.0, 0.1),
    lse_square_scale=(0.0, 1e-4),
    softcap=(None, 30.0),
    return_z_loss=(False, True),
    accum_fp32=(False, True),
)


def fused_linear_cross_entropy(x, W, b, weight, label_seed, ignore_index, ignore, reduction, use_bias, use_weight,
                               label_smoothing, lse_square_scale, softcap, return_z_loss, accum_fp32):
    labels = _ce_labels(label_seed, ignore, ignore_index, x.shape[0], W.shape[0]).to(x.device)
    out = liger_fused_linear_cross_entropy(
        x,
        W,
        labels,
        bias=b if use_bias else None,
        ce_weight=weight if use_weight else None,
        ignore_index=ignore_index,
        lse_square_scale=lse_square_scale,
        label_smoothing=label_smoothing,
        reduction=reduction,
        softcap=softcap,
        return_z_loss=return_z_loss,
        accum_dtype=torch.float32 if accum_fp32 else None,
    )
    if not return_z_loss:
        return out
    return out.loss, out.z_loss.detach()


def fused_linear_cross_entropy_ref(x, W, b, weight, label_seed, ignore_index, ignore, reduction, use_bias,
                                   use_weight, label_smoothing, lse_square_scale, softcap, return_z_loss,
                                   accum_fp32):
    return cross_entropy_ref(
        _flce_logits(x, W, b, use_bias), weight, label_seed, ignore_index, ignore, reduction, use_weight,
        label_smoothing, lse_square_scale, return_z_loss, softcap, False, False,
    )


_fljsd_params = Params(
    beta=(0.5, 0.0, 1.0, 0.1),
    temperature=(1.0, 2.0, 0.7),
    use_labels=(False, True),
    ignore_index=(-100, 3),
    label_seed=Seed(),
    accum_fp32=(False, True),
)


def fused_linear_jsd(student, student_W, teacher, teacher_W, beta, temperature, use_labels, ignore_index, label_seed,
                     accum_fp32):
    labels = _row_labels(label_seed, student.shape[0], ignore_index, student.device) if use_labels else None
    return liger_fused_linear_jsd(
        student, student_W, teacher, teacher_W, shift_labels=labels, jsd_beta=beta, ignore_index=ignore_index,
        temperature=temperature, accum_dtype=torch.float32 if accum_fp32 else None,
    )


def fused_linear_jsd_ref(student, student_W, teacher, teacher_W, beta, temperature, use_labels, ignore_index,
                         label_seed, accum_fp32):
    s = torch.log_softmax(student @ student_W.T / temperature, dim=-1)
    t = torch.log_softmax(teacher @ teacher_W.T / temperature, dim=-1)
    return jsd_ref(s, t, beta, use_labels, ignore_index, label_seed)


# reduction="none" is refused by the fused kernel (documented).
_flkl_params = Params(
    reduction=("batchmean", "sum", "mean"),
    temperature=(1.0, 2.0, 0.7),
    use_labels=(False, True),
    ignore_index=(-100, 3),
    label_seed=Seed(),
    accum_fp32=(False, True),
)


def _probabilities(t):
    # The target is a distribution: softmax of the given values, in fp32 on
    # both sides (the kernel gets it in fp32).
    return torch.softmax(t.float(), dim=-1)


def fused_linear_kl_div(student, student_W, target, reduction, temperature, use_labels, ignore_index, label_seed,
                        accum_fp32):
    labels = _row_labels(label_seed, student.shape[0], ignore_index, student.device) if use_labels else None
    return liger_fused_linear_kl_div(
        student, student_W, _probabilities(target), shift_labels=labels, reduction=reduction,
        ignore_index=ignore_index, temperature=temperature, accum_dtype=torch.float32 if accum_fp32 else None,
    )


def fused_linear_kl_div_ref(student, student_W, target, reduction, temperature, use_labels, ignore_index,
                            label_seed, accum_fp32):
    q = _probabilities(target).double()
    logp = torch.log_softmax(student @ student_W.T / temperature, dim=-1)
    loss = torch.where(q > 0, q * (q.clamp_min(1e-10).log() - logp), 0.0)
    keep = torch.ones(student.shape[0], dtype=torch.bool)
    if use_labels:
        keep = _row_labels(label_seed, student.shape[0], ignore_index) != ignore_index
    loss = loss * keep[:, None]
    if reduction == "sum":
        return loss.sum()
    n = keep.sum()
    return loss.sum() / (n if reduction == "batchmean" else n * loss.shape[1])


LM_HEAD = {
    "M": Dim(min=1, max=32, hints=(1, 8, 32)),
    "H": Dim(min=1, max=256, hints=(16, 64, 128, 256)),
    "V": Dim(min=1, max=4096, hints=(16, 1000, 2048, 4096)),
}


# --- GRPO loss (per-token, reduce=False) -----------------------------------------
# Logits [B, L+1, V] (the last position is dropped), completion ids, the old
# policy's log-probs near the current ones (so the ratio lands near the clip
# range), the reference model's log-probs and per-sequence advantages.
def _grpo_aux(logits, noise, temperature, ids_seed, use_mask):
    B, L1, V = logits.shape
    gen = torch.Generator().manual_seed(ids_seed)
    ids = torch.randint(0, V, (B, L1 - 1), generator=gen)
    mask = (torch.rand(B, L1 - 1, generator=gen) < 0.8).to(torch.int64) if use_mask else None
    with torch.no_grad():
        logp = torch.log_softmax(logits[:, :-1].float() / temperature, dim=-1)
        logp = logp.gather(-1, ids[..., None].to(logits.device)).squeeze(-1).cpu()
    noise = noise[:, :, :-1].float().cpu()
    old = (logp + 0.3 * noise[0]).contiguous()
    ref = (logp + 0.3 * noise[1]).contiguous()
    return ids, mask, old, ref


_grpo_params = Params(
    ids_seed=Seed(),
    temperature=(1.0, 0.9, 0.7),
    beta=(0.04, 0.0),
    eps=((0.2, 0.2), (0.2, 0.28)),
    delta=(None, 1.5),
    use_bias_correction_kl=(False, True),
    use_old=(True, False),
    use_mask=(True, False),
    level=("token", "sequence"),
)


def grpo_loss(logits, noise, advantages, ids_seed, temperature, beta, eps, delta, use_bias_correction_kl, use_old,
              use_mask, level):
    dev = logits.device
    ids, mask, old, ref = _grpo_aux(logits, noise, temperature, ids_seed, use_mask)
    loss, kl, clipped = triton_grpo_loss(
        logits.contiguous(),
        old.to(dev) if use_old else None,
        ref.to(dev),
        ids.to(dev),
        advantages.float().contiguous(),
        mask.to(dev) if use_mask else None,
        temperature=temperature,
        beta=beta,
        eps_low=eps[0],
        eps_high=eps[1],
        inplace=False,
        loss_type="grpo",
        importance_sampling_level=level,
        reduce=False,
        delta=delta,
        use_bias_correction_kl=use_bias_correction_kl,
    )
    # kl and is_clipped are metrics (the loss already holds beta * kl): no
    # gradient flows back through them.
    out = (loss, clipped.detach())
    return out + ((kl.detach(),) if beta else ())


def grpo_loss_ref(logits, noise, advantages, ids_seed, temperature, beta, eps, delta, use_bias_correction_kl,
                  use_old, use_mask, level):
    ids, mask, old, ref = _grpo_aux(logits, noise, temperature, ids_seed, use_mask)
    m = mask.double() if use_mask else torch.ones(ids.shape, dtype=torch.float64)
    logp = torch.log_softmax(logits[:, :-1] / temperature, dim=-1).gather(-1, ids[..., None]).squeeze(-1)
    log_ratio = logp - old.double() if use_old else logp - logp.detach()
    if level == "sequence":
        log_ratio = ((log_ratio * m).sum(-1) / m.sum(-1).clamp(min=1.0))[:, None].expand_as(logp)
    coef1 = log_ratio.exp()
    a = advantages.double()[:, None]
    coef2 = coef1.clamp(1 - eps[0], 1 + eps[1])
    clipped = ((coef1 < 1 - eps[0]) & (a < 0)) | ((coef1 > 1 + eps[1]) & (a > 0))
    c1 = coef1.clamp(max=delta) if delta is not None else coef1
    loss = -torch.minimum(c1 * a, coef2 * a)
    kl = None
    if beta:
        d = ref.double() - logp
        kl = d.exp() - d - 1
        if use_bias_correction_kl:
            kl = kl * coef1
        loss = loss + beta * kl
    loss, clipped = loss * m, clipped.double() * m
    out = (loss, clipped)
    return out + (((kl * m).detach(),) if beta else ())


GRPO_DIMS = {
    "B": Dim(min=1, max=4, hints=(1, 2, 4)),
    "L1": Dim(min=2, max=33, hints=(2, 9, 17, 33)),
    "V": Dim(min=1, max=8192, hints=(16, 1000, 4096, 8192)),
    "TWO": Dim(min=2, max=2),
}


# --- Fused MoE (grouped GEMM: gather, gate/up + SwiGLU, down, weighted sum) -------
# Routing (top-k experts per token and their weights) comes from a seed.
def _moe_routing(seed, T, E, k, device):
    gen = torch.Generator().manual_seed(seed)
    k = min(k, E)
    idx = torch.stack([torch.randperm(E, generator=gen)[:k] for _ in range(T)]) if T else torch.zeros(0, k, dtype=torch.long)
    w = torch.rand(T, k, generator=gen).softmax(-1)
    return idx.to(torch.int32).to(device), w.to(device)


# gate_up comes as [E, 2, I, H] (gate rows, then up rows) so its middle dim is
# twice down's I; it is passed as the [E, 2 * I, H] view Liger takes.
def fused_moe(x, gate_up, down, route_seed, top_k):
    E, _, I, H = gate_up.shape
    idx, w = _moe_routing(route_seed, x.shape[0], E, top_k, x.device)
    return LigerFusedMoEFunction.apply(x, gate_up.reshape(E, 2 * I, H), down, idx, w.to(x.dtype))


def fused_moe_ref(x, gate_up, down, route_seed, top_k):
    E, _, I, H = gate_up.shape
    idx, w = _moe_routing(route_seed, x.shape[0], E, top_k, "cpu")
    gate_up = gate_up.reshape(E, 2 * I, H)
    out = torch.zeros_like(x)
    for j in range(idx.shape[1]):
        e = idx[:, j].long()
        h = torch.einsum("th,tnh->tn", x, gate_up[e])
        a = F.silu(h[:, :I]) * h[:, I:]
        out = out + w[:, j, None].double() * torch.einsum("ti,thi->th", a, down[e])
    return out


MOE_DIMS = {
    "T": Dim(min=1, max=32, hints=(1, 8, 32)),
    "E": Dim(min=1, max=8, hints=(1, 4, 8)),
    "H": Dim(min=1, max=64, hints=(16, 64)),
    "I": Dim(min=1, max=64, hints=(16, 32, 64)),
    "TWO": Dim(min=2, max=2),
}


# --- Neighborhood attention (1D sliding window around each query) -----------------
def fused_neighborhood_attention(q, k, v, kernel_size, dilation, use_scale):
    return liger_fused_neighborhood_attention(q, k, v, kernel_size, dilation, 0.3 if use_scale else None)


def fused_neighborhood_attention_ref(q, k, v, kernel_size, dilation, use_scale):
    S, D = q.shape[-2], q.shape[-1]
    scale = 0.3 if use_scale else D ** -0.5
    i = torch.arange(S)[:, None]
    j = torch.arange(S)[None, :]
    half = kernel_size // 2
    allowed = (j >= (i - half * dilation).clamp(min=0)) & (j < (i + half * dilation + 1).clamp(max=S))
    if dilation > 1:
        allowed = allowed & ((j - i) % dilation == 0)
    s = (q @ k.transpose(-1, -2)) * scale
    s = s.masked_fill(~allowed, float("-inf"))
    return torch.softmax(s, dim=-1) @ v


NA_DIMS = {
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "H": Dim(min=1, max=4, hints=(1, 2, 4)),
    "S": Dim(min=1, max=128, hints=(1, 7, 16, 64, 128)),
    "D": Dim(min=1, max=128, hints=(16, 32, 64, 128)),
}


# --- Multi-token attention (causal softmax, conv over the score map, re-mask) -----
# A 3x3 kernel with padding 1 keeps the [L, L] score map size, which the
# output mask needs.
def multi_token_attention(scores, weight, bias, use_bias, sparse):
    return liger_multi_token_attention(scores, weight, bias if use_bias else None, padding=1, sparse=sparse)


def multi_token_attention_ref(scores, weight, bias, use_bias, sparse):
    padding = 1
    L = scores.shape[-1]
    future = torch.ones(L, L, dtype=torch.bool).triu(1)
    masked = scores.masked_fill(future, -1e9)
    probs = sparsemax_ref(masked, -1) if sparse else torch.softmax(masked, dim=-1)
    kq = weight.shape[-2]
    q_pad = kq - 1
    conv_in = F.pad(probs, (0, 0, q_pad, 2 * padding - q_pad))
    out = F.conv2d(conv_in, weight, bias if use_bias else None, padding=(0, padding))
    return out.masked_fill(future, 0.0)


MTA_DIMS = {
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "C": Dim(min=1, max=4, hints=(1, 2, 4)),
    "L": Dim(min=1, max=64, hints=(1, 8, 16, 64)),
    "KS": Dim(min=3, max=3),
}


# --- Attention residuals (softmax over depth blocks) ---------------------------------
def attn_res(V, w_query, w_norm, eps):
    return liger_attn_res(V, w_query, w_norm, eps)


def _worst_order_sum(terms):
    """Sum over dim 0 in the terms' dtype, in the order that rounds furthest from the exact sum."""

    def in_order(ts):
        total = ts[0]
        for t in ts[1:]:
            total = total + t
        return total

    def neighbors_first(ts):
        while len(ts) > 1:
            ts = [in_order(ts[i : i + 2]) for i in range(0, len(ts), 2)]
        return ts[0]

    def halves_first(ts):
        while len(ts) > 1:
            half = (len(ts) + 1) // 2
            ts = [in_order(ts[i::half]) for i in range(half)]
        return ts[0]

    ts = list(terms.unbind(0))
    sums = torch.stack([in_order(ts), in_order(ts[::-1]), neighbors_first(ts), halves_first(ts)])
    worst = (sums.double() - terms.double().sum(0)).abs().argmax(0, keepdim=True)
    return sums.gather(0, worst)[0]


class _SoftmaxWorstOrder(torch.autograd.Function):
    """Softmax over dim 0 whose backward sums the blocks in the order that rounds worst.

    The score gradient is alpha * (g - sum(alpha * g)), in Liger and in
    PyTorch. When one block takes nearly all the weight, the sum is nearly
    that block's g and the two cancel, so the result is a whole number of
    float32 steps of g. Which step depends on the order of the sum, and it
    stays the same at nearby inputs, because they move g and the sum together.
    In issue 191 (float32, D=4096) g is -69.3, one step is 7.6e-6, the exact
    score gradient is -0.00513, PyTorch lands 0.2 steps from it and Liger 1.2.
    """

    @staticmethod
    def forward(ctx, scores):
        alpha = torch.softmax(scores, dim=0)
        ctx.save_for_backward(alpha)
        return alpha

    @staticmethod
    def backward(ctx, g):
        (alpha,) = ctx.saved_tensors
        return alpha * (g - _worst_order_sum(alpha * g))


def attn_res_ref(V, w_query, w_norm, eps):
    if V.dtype in (torch.float16, torch.bfloat16):
        # Liger's precision for fp16/bf16, as in its own test reference: the
        # normalized keys are rounded to the input dtype, everything else is
        # float32. With large weights the scores reach hundreds, so that one
        # rounding moves them by about 1 and a near-tie softmax weight by up to
        # e times (issue 191). PyTorch's all-bf16 math rounds at other points,
        # so its error is no measure of what this kernel can achieve. The exact
        # float64 reference is unchanged.
        # The rounding only changes the scores' values: Liger's backward uses
        # the unrounded keys in float32 for every gradient. Rounding in
        # autograd as well made the key gradient float16, which overflows with
        # large weights and hid this reference's error from the same-dtype
        # limit. Rounded keys in the w_query gradient hid it too: the score
        # gradients sum to 0 over blocks, so keys that round to the same value
        # cancel exactly, and Liger's unrounded ones do not (both issue 191).
        Vf = V.float()
        r = Vf * torch.rsqrt(Vf.pow(2).mean(-1, keepdim=True) + eps)
        scores = (r * w_norm.float() * w_query.float()).sum(-1)
        rounded = ((r.to(V.dtype) * w_norm).float() * w_query.float()).sum(-1)
        alpha = torch.softmax(rounded.detach() + (scores - scores.detach()), dim=0)
        return (alpha[..., None] * Vf).sum(0).to(V.dtype)
    r = V * torch.rsqrt(V.pow(2).mean(-1, keepdim=True) + eps) * w_norm
    scores = (r * w_query).sum(-1)
    alpha = _SoftmaxWorstOrder.apply(scores) if V.dtype == torch.float32 else torch.softmax(scores, dim=0)
    return (alpha[..., None] * V).sum(0)


ATTN_RES_DIMS = {
    "N": Dim(min=1, max=8, hints=(1, 2, 8)),
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "T": Dim(min=1, max=64, hints=(1, 16, 64)),
    "D": Dim(min=1, max=4096, hints=(64, 512, 4096)),
}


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
        # Constant and "small" rows (every log-probability within about 1e-3
        # of 0) put P, Q and M within a few float32 steps of 1, while the
        # divergence per element is about 2 steps (2.5e-7). Rounding exp and
        # log there adds up over the vocabulary, and its sign depends on the
        # math library: in issue 79 (V=32765, exact 0.00812) the kernel was
        # off by 2.0e-5, PyTorch float32 by 4.4e-6 on the CI runner and by
        # 1.5e-4 on another CPU, NumPy float32 by -6.0e-5.
        values=tuple(v for v in LOG_VALUES if v not in ("constant", "small")),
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
    Target(
        "fused_linear_cross_entropy",
        fused_linear_cross_entropy,
        fused_linear_cross_entropy_ref,
        [
            Tensor("x", ("M", "H")),
            Tensor("W", ("V", "H")),
            Tensor("b", ("V",)),
            Tensor("weight", ("V",), dtype=torch.float32, values="positive"),
        ],
        LM_HEAD,
        params=_flce_params,
        atol_scale=_lm_head_scale,
        backward=True,
        grad_inputs=("x", "W"),
    ),
    Target(
        "fused_linear_jsd",
        fused_linear_jsd,
        fused_linear_jsd_ref,
        [Tensor("student", ("M", "H")), Tensor("student_W", ("V", "H")), Tensor("teacher", ("M", "H")), Tensor("teacher_W", ("V", "H"))],
        LM_HEAD,
        params=_fljsd_params,
        values=tuple(v for v in LOG_VALUES if v != "constant"),
        atol_scale=_distill_scale,
        backward=True,
        grad_inputs=("student", "student_W"),
    ),
    Target(
        "fused_linear_kl_div",
        fused_linear_kl_div,
        fused_linear_kl_div_ref,
        [Tensor("student", ("M", "H")), Tensor("student_W", ("V", "H")), Tensor("target", ("M", "V"))],
        LM_HEAD,
        params=_flkl_params,
        values=tuple(v for v in LOG_VALUES if v != "constant"),
        atol_scale=_distill_scale,
        backward=True,
        grad_inputs=("student", "student_W"),
    ),
    Target(
        "grpo_loss",
        grpo_loss,
        grpo_loss_ref,
        [Tensor("logits", ("B", "L1", "V")), Tensor("noise", ("TWO", "B", "L1")), Tensor("advantages", ("B",))],
        GRPO_DIMS,
        params=_grpo_params,
        values=STABLE_VALUES,
        backward=True,
        grad_inputs=("logits",),
    ),
    Target(
        "fused_moe",
        fused_moe,
        fused_moe_ref,
        [Tensor("x", ("T", "H")), Tensor("gate_up", ("E", "TWO", "I", "H")), Tensor("down", ("E", "H", "I"))],
        MOE_DIMS,
        params=Params(route_seed=Seed(), top_k=(2, 1, 4, 8)),
        # Two chained matmuls with an fp16/bf16 intermediate: "peaked" and
        # "large" values overflow it, as they do in PyTorch.
        values=("normal", "small", "zeros", "tiny", "ties"),
        atol_scale="output",
        backward=True,
    ),
    Target(
        "fused_neighborhood_attention",
        fused_neighborhood_attention,
        fused_neighborhood_attention_ref,
        [Tensor("q", ("B", "H", "S", "D")), Tensor("k", ("B", "H", "S", "D")), Tensor("v", ("B", "H", "S", "D"))],
        NA_DIMS,
        params=Params(kernel_size=(7, 3, 5, 9), dilation=(1, 2, 3), use_scale=(False, True)),
        atol_scale="output",
        backward=True,
    ),
    Target(
        "multi_token_attention",
        multi_token_attention,
        multi_token_attention_ref,
        [Tensor("scores", ("B", "C", "L", "L")), Tensor("weight", ("C", "C", "KS", "KS")), Tensor("bias", ("C",))],
        MTA_DIMS,
        params=Params(use_bias=(False, True), sparse=(False, True)),
        values=STABLE_VALUES,
        unsupported=(r"only supports fp32 input scores",),
        backward=True,
        grad_inputs=("scores", "weight"),
    ),
    Target(
        "attn_res",
        attn_res,
        attn_res_ref,
        [Tensor("V", ("N", "B", "T", "D")), Tensor("w_query", ("D",)), Tensor("w_norm", ("D",))],
        ATTN_RES_DIMS,
        params=_eps,
        values=LAYER_NORM_VALUES,
        backward=True,
    ),
]
