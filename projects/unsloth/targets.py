"""Unsloth (https://github.com/unslothai/unsloth) Triton kernels, forward and backward.

Each target calls the autograd.Function (or launcher) that Unsloth's model
patches call, and compares it against a float64 PyTorch reference built from
the textbook definition.

Importing `unsloth` runs a long package __init__ that needs a GPU, bitsandbytes,
trl, peft and more. The kernels themselves only need `unsloth.kernels.utils`
and a few `unsloth_zoo` helpers, so `_import_kernels` registers `unsloth`,
`unsloth.kernels` and `unsloth_zoo` as bare packages (their submodules load
normally, their __init__ files do not run). Without a GPU it sets
UNSLOTH_ALLOW_CPU=1, Unsloth's own test switch that takes the CUDA code paths
on CPU tensors, which Triton's interpreter then runs.

The quantization (NF4 / FP4 / 8-bit dynamic, FP8 blocks) and optimizer
(8-bit and 32-bit Adam, Lion, AdEMAMix) targets compare Unsloth's kernels
with the PyTorch paths of its bitsandbytes stand-in (unsloth/bnb_shim), or
with a PyTorch formula for FP8.
"""

import contextlib
import importlib
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
from gpu_kernel_fuzz import reference as ref
from gpu_kernel_fuzz.spec import VALUE_DISTRIBUTIONS


def _import_kernels():
    on_gpu = torch.cuda.is_available()
    if not on_gpu:
        os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
        # Per-device lookups (eviction hints, warp counts) resolve an index-less
        # device through torch.cuda.current_device() before checking the device
        # type, which raises on CPU-only PyTorch. Any index works: they return
        # the CPU answer once they see device.type == "cpu".
        torch.cuda.current_device = lambda: 0
    for name in ("unsloth", "unsloth.kernels", "unsloth_zoo"):
        if name in sys.modules:
            continue
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(f"{name} is not installed")
        module = types.ModuleType(name)
        module.__path__ = list(spec.submodule_search_locations)
        module.__spec__ = spec
        sys.modules[name] = module
    zoo = sys.modules["unsloth_zoo"]
    # unsloth_zoo.loss_utils does `from . import DEVICE_TYPE`; the real
    # __init__ sets these. UNSLOTH_ALLOW_CPU reports "cuda" for the same reason.
    if not hasattr(zoo, "DEVICE_TYPE"):
        zoo.DEVICE_TYPE = "cuda"
        zoo.DEVICE_TYPE_TORCH = "cuda"
        zoo.DEVICE_COUNT = max(1, torch.cuda.device_count())
    if not on_gpu:
        # The quantization and optimizer launchers enter the operand's device
        # (torch.cuda.device(A.device)), which raises for a CPU device.
        cuda_device = torch.cuda.device

        def device(d):
            if isinstance(d, (torch.device, str)) and torch.device(d).type != "cuda":
                return contextlib.nullcontext()
            return cuda_device(d)

        torch.cuda.device = device
    names = ["rms_layernorm", "layernorm", "rope_embedding", "swiglu", "geglu", "cross_entropy_loss"]
    names += ["fused_add_rms_layernorm", "qk_norm_rope"]
    names += ["nf4", "nf4_quantize", "adam8bit_blockwise", "lion_ademamix_8bit", "fp8"]
    mods = {n: importlib.import_module(f"unsloth.kernels.{n}") for n in names}
    # PyTorch versions of the same algorithms, from Unsloth's bitsandbytes
    # stand-in: its CPU fallback, written to match bitsandbytes byte for byte.
    for n in ("_quantize", "optim._adam_torch", "optim._lion_ademamix_torch"):
        mods[n] = importlib.import_module(f"unsloth.bnb_shim.bitsandbytes.{n}")
    if os.environ.get("TRITON_INTERPRET") == "1":
        # The optimizer launchers cache compiled-kernel launchers (warmup), which
        # the interpreter has none of; take Triton's own launch path instead.
        for n in ("adam8bit_blockwise", "lion_ademamix_8bit"):
            if hasattr(mods[n], "_FAST_LAUNCH"):
                mods[n]._FAST_LAUNCH = False
    if os.environ.get("TRITON_INTERPRET") == "1":
        import triton.language as tl

        # utils binds `triton_cast = tl.cast` at import. The interpreter swaps
        # tl's builtins for interpretable ones only while a kernel runs, so the
        # early-bound alias is the compiler builtin and raises. Look it up late.
        for m in mods.values():
            if getattr(m, "triton_cast", None) is tl.cast:
                m.triton_cast = lambda x, dtype: tl.cast(x, dtype)
    return mods


K = _import_kernels()

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")


_eps = Params(eps=(1e-6, 1e-5))


# --- RMSNorm (Llama casting: normalize in fp32, round, then multiply W) -------
def rms_norm(X, W, eps):
    return K["rms_layernorm"].Fast_RMS_Layernorm.apply(X, W, eps, False)


def rms_norm_ref(X, W, eps):
    # In float32, Unsloth's arithmetic: see gpu_kernel_fuzz/reference.py (issue 89).
    return ref.rms_norm_ref(X, W, eps)


# --- Gemma RMSNorm: all fp32, scales by (1 + W) -------------------------------
def gemma_rms_norm(X, W, eps):
    return K["rms_layernorm"].Fast_RMS_Layernorm.apply(X, W, eps, True)


def gemma_rms_norm_ref(X, W, eps):
    return ref.rms_norm_ref(X, W, eps, offset=1.0)


# --- LayerNorm ----------------------------------------------------------------
def layer_norm(X, W, B, eps):
    return K["layernorm"].Fast_Layernorm.apply(X, W, B, eps)


def layer_norm_ref(X, W, B, eps):
    return ref.layer_norm_ref(X, W, B, eps)


# --- Fused residual add + RMSNorm (decode path, no autograd) ------------------
def add_rms_norm(X, residual, W, eps):
    # Writes the sum into `residual` and the result into X by design (decode
    # step reuses the buffers), so run it on copies that keep the layout.
    X_out, res = X.clone(), residual.clone()
    K["fused_add_rms_layernorm"].fast_add_rms_layernorm_inference(X_out, res, W, eps)
    return X_out, res


def add_rms_norm_ref(X, residual, W, eps):
    # The sum is rounded to X's dtype before it is normalized; the reference
    # gets the already-rounded inputs, so compare against the exact sum.
    s = X + residual
    return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * W, s


# --- Gated activations ----------------------------------------------------------
# The forward kernels (h = act(e) * g) are what the MLP calls. The backward
# kernels are not autograd Functions: Unsloth's LoRA MLP calls them with the
# upstream gradient DW and the saved e, g, and they overwrite those three
# buffers with (h, df, de) / (h, df, de). _GatedMLP wires them into autograd
# the way fast_lora.LoRA_MLP does: de comes back in g's buffer, and
# d(loss)/dg = DW * act(e) comes back in e's buffer as df.
class _GatedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, g, fwd, bwd):
        ctx.save_for_backward(e, g)
        ctx.bwd = bwd
        return fwd(e, g)

    @staticmethod
    def backward(ctx, dh):
        e, g = ctx.saved_tensors
        # Copies: the kernels read e, g, DW as flat contiguous buffers and
        # write into them, which is how Unsloth calls them.
        dw = dh.contiguous().clone().view(-1, dh.shape[-1])
        e2 = e.contiguous().clone().view(-1, e.shape[-1])
        g2 = g.contiguous().clone().view(-1, g.shape[-1])
        _, df, de = ctx.bwd(dw, e2, g2)
        return de.view(e.shape), df.view(g.shape), None, None


def swiglu(e, g):
    m = K["swiglu"]
    return _GatedMLP.apply(e, g, m.swiglu_fg_kernel, m.swiglu_DWf_DW_dfg_kernel)


def swiglu_ref(e, g):
    return F.silu(e) * g


def geglu_exact(e, g):
    m = K["geglu"]
    return _GatedMLP.apply(e, g, m.geglu_exact_forward_kernel, m.geglu_exact_backward_kernel)


def geglu_exact_ref(e, g):
    return F.gelu(e) * g


def geglu_approx(e, g):
    m = K["geglu"]
    return _GatedMLP.apply(e, g, m.geglu_approx_forward_kernel, m.geglu_approx_backward_kernel)


def geglu_approx_ref(e, g):
    return F.gelu(e, approximate="tanh") * g


# --- RoPE -------------------------------------------------------------------------
# Q, K are generated as [batch, seq, heads, head_dim] (the projection output)
# and transposed to [batch, heads, seq, head_dim], as Unsloth's attention does.
# Unsloth's cos/sin tables repeat their first half; the target builds them
# from the first half of the generated tables so any values exercise the
# kernel. An odd head_dim is cut to even (both sides see the same slice).
def _even(x):
    return x[..., : x.shape[-1] // 2 * 2]


def _table(t):
    t = _even(t)
    h = t.shape[-1] // 2
    return torch.cat([t[..., :h], t[..., :h]], dim=-1)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def _rope_ref(x, cos, sin):
    # x [B, H, S, D], cos/sin [S, D] (or already gathered [B, 1, S, D]).
    return x * cos + _rotate_half(x) * sin


def _rope_inputs(Q, Kt, cos, sin):
    Q, Kt = _even(Q).transpose(1, 2), _even(Kt).transpose(1, 2)
    return Q, Kt, _table(cos), _table(sin)


def _copy_if_inplace(x, inplace):
    # Unsloth rotates in place when the layout allows it (by design: the
    # projection output is dead afterwards). Run those cases on a copy with
    # the same strides so the harness's input check stays meaningful.
    return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device).copy_(x) if inplace else x


def rope(Q, Kt, cos, sin):
    Q, Kt, cos, sin = _rope_inputs(Q, Kt, cos, sin)
    Q = _copy_if_inplace(Q, Q.transpose(1, 2).is_contiguous())
    Kt = _copy_if_inplace(Kt, Kt.transpose(1, 2).is_contiguous())
    return K["rope_embedding"].Fast_RoPE_Embedding_QK_Positions.apply(Q, Kt, cos, sin)


def rope_ref(Q, Kt, cos, sin):
    Q, Kt, cos, sin = _rope_inputs(Q, Kt, cos, sin)
    return _rope_ref(Q, cos, sin), _rope_ref(Kt, cos, sin)


def _positions(params, B, S, n_pos, device):
    # Packed-sequence / TRL position ids: random positions below the table length.
    gen = torch.Generator().manual_seed(params)
    return torch.randint(0, n_pos, (B, S), generator=gen).to(device)


def rope_indexed(Q, Kt, cos, sin, pos_seed):
    Q, Kt, cos, sin = _rope_inputs(Q, Kt, cos, sin)
    pos = _positions(pos_seed, Q.shape[0], Q.shape[2], cos.shape[0], Q.device)
    # This Function takes [B, H, S, D] and rotates contiguous inputs in place.
    Q = _copy_if_inplace(Q, Q.is_contiguous())
    Kt = _copy_if_inplace(Kt, Kt.is_contiguous())
    return K["rope_embedding"].Fast_RoPE_Embedding_QK.apply(Q, Kt, cos, sin, pos)


def rope_indexed_ref(Q, Kt, cos, sin, pos_seed):
    Q, Kt, cos, sin = _rope_inputs(Q, Kt, cos, sin)
    pos = _positions(pos_seed, Q.shape[0], Q.shape[2], cos.shape[0], "cpu")
    c, s = cos[pos].unsqueeze(1), sin[pos].unsqueeze(1)
    return _rope_ref(Q, c, s), _rope_ref(Kt, c, s)


_pos_seed = Params(pos_seed=Seed())


def _magnitude(**kw):
    # RoPE's x0*cos - x1*sin cancels: in fp16/bf16 each rounded product is off
    # by up to half an ulp of max|x|, whatever |out| is. Scale atol by that.
    return max([1.0] + [float(v.abs().max()) for v in kw.values() if torch.is_tensor(v) and v.is_floating_point() and v.numel()])


# --- Fused per-head RMSNorm + RoPE (Qwen3 / Gemma3 style q_norm, k_norm) ---------
# The fused kernel needs a power-of-two head_dim in [16, 1024]; the target cuts
# head_dim down to one (both sides see the same slice).
def _pow2(x):
    d = 1 << (x.shape[-1].bit_length() - 1)
    return x[..., :d]


# Settings: separate eps for q_norm and k_norm (eps_k None: same as eps), and
# explicit position ids (has_indices, the packed-sequence path) drawn from
# pos_seed.
_qk_params = Params(eps=(1e-6, 1e-5), eps_k=(None, 1e-6, 1e-5), has_indices=(False, True), pos_seed=Seed())


def qk_norm_rope(Q, Kt, Wq, Wk, cos, sin, eps, eps_k, has_indices, pos_seed):
    Q, Kt, Wq, Wk = _pow2(Q), _pow2(Kt), _pow2(Wq).contiguous(), _pow2(Wk).contiguous()
    cos, sin = _table(_pow2(cos)).contiguous(), _table(_pow2(sin)).contiguous()
    if has_indices:
        pos = _positions(pos_seed, Q.shape[0], Q.shape[1], cos.shape[0], Q.device)
        idx = pos.reshape(-1).to(torch.int32).contiguous()
    else:
        idx = cos.new_empty(1, dtype=torch.int32)
    m = K["qk_norm_rope"]
    Qo, Ko = m.Fast_QK_Norm_RoPE.apply(Q, Kt, Wq, Wk, cos, sin, idx, eps, eps if eps_k is None else eps_k, has_indices)
    return Qo, Ko


def qk_norm_rope_ref(Q, Kt, Wq, Wk, cos, sin, eps, eps_k, has_indices, pos_seed):
    Q, Kt, Wq, Wk = _pow2(Q), _pow2(Kt), _pow2(Wq), _pow2(Wk)
    cos, sin = _table(_pow2(cos)), _table(_pow2(sin))

    def norm(x, w, e):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e) * w

    if has_indices:
        # [B, S, H, D]: cos/sin gathered per token [B, S, D], broadcast over heads.
        pos = _positions(pos_seed, Q.shape[0], Q.shape[1], cos.shape[0], "cpu")
        c, s = cos[pos].unsqueeze(2), sin[pos].unsqueeze(2)
    else:
        # [B, S, H, D]: cos/sin [S, D] broadcast over heads.
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    ek = eps if eps_k is None else eps_k
    return _rope_ref(norm(Q, Wq, eps), c, s), _rope_ref(norm(Kt, Wk, ek), c, s)


# --- Cross-entropy (per-row losses, before the n_items mean) ---------------------
# Labels are drawn from the case's params seed (the harness's integer inputs
# draw from [0, last dim), which cannot be the vocab here), with some rows set
# to the ignore index -100.
def _labels(seed, ignore, n_rows, vocab, device):
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (n_rows,), generator=gen)
    drop = torch.rand(n_rows, generator=gen) < ignore
    labels[drop] = -100
    return labels.to(device)


def cross_entropy(logits, label_seed, ignore, softcap, scale):
    labels = _labels(label_seed, ignore, *logits.shape, logits.device)
    return K["cross_entropy_loss"].Fast_CrossEntropyLoss.apply(logits, labels, softcap, scale)


def cross_entropy_ref(logits, label_seed, ignore, softcap, scale):
    labels = _labels(label_seed, ignore, *logits.shape, "cpu")
    x = logits
    if scale:
        x = scale * x
    if softcap:
        x = softcap * torch.tanh(x / softcap)
    return F.cross_entropy(x, labels, ignore_index=-100, reduction="none")


_ce_params = Params(
    label_seed=Seed(),
    ignore=(0.0, 0.0, 0.25, 1.0),
    # Gemma 2 caps logits at 30; Cohere scales them by 0.0625.
    softcap=(0, 0, 30.0),
    scale=(0, 0, 0.0625, 2.0),
)


# Unsloth's cross-entropy splits the vocab into 65536-wide chunks above
# MAX_FUSED_SIZE; aim at both sides of that and at real vocab sizes.
VOCAB = Dim(min=1, max=262144, hints=(1024, 32000, 65536, 128256, 151936, 256000))

BHSD = {
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "S": Dim(min=1, max=128, hints=(1, 16, 64, 128)),
    "HQ": Dim(min=1, max=16, hints=(1, 4, 8, 16)),
    "HK": Dim(min=1, max=8, hints=(1, 2, 4, 8)),
    "D": Dim(min=2, max=256, hints=(16, 32, 64, 128, 256)),
}
QK_INPUTS = [
    Tensor("Q", ("B", "S", "HQ", "D")),
    Tensor("Kt", ("B", "S", "HK", "D")),
    # Real tables hold cosines and sines; unbounded ones make every RoPE
    # product cancel at a scale no model reaches.
    Tensor("cos", ("S", "D"), values="unit"),
    Tensor("sin", ("S", "D"), values="unit"),
]
QKN = dict(BHSD, D=Dim(min=16, max=512, hints=(16, 64, 128, 256, 512)))

# Gated-activation backward kernels work in the output dtype and round
# intermediate products (as Unsloth's docstrings show); they are compared at
# the same tolerances as Liger's.
GATED = {"tolerances": {torch.float32: (1e-4, 1e-4)}, "backward": True}

# A constant row has zero variance, so one float32 step in the mean is
# multiplied by rstd (about 1/sqrt(eps)): every implementation is that far off
# (issues 2, 3, 20 and 21).
LAYER_NORM_VALUES = tuple(v for v in VALUE_DISTRIBUTIONS if v != "constant")


# --- bitsandbytes-style quantization (Unsloth's bitsandbytes stand-in) ----------
# Blockwise NF4 / FP4 4-bit and 8-bit dynamic quantization, and NF4
# dequantization with flat or double-quantized (nested) absmax. Each kernel is
# compared with the stand-in's PyTorch path, which reproduces bitsandbytes
# byte for byte. Under the interpreter both use IEEE float32 ops in the same
# order, so packed codes must match exactly. (On NVIDIA the kernels use
# approximate PTX like bitsandbytes' fast-math build, and the PyTorch path is
# not the oracle for that; this comparison is for the CPU runners.)
Q = K["_quantize"]
# Every blocksize bitsandbytes accepts for 4-bit weights (64 is the default).
QBLOCK = (64, 64, 32, 128, 256, 512, 1024, 2048, 4096)


def _dtype(name):
    return getattr(torch, name)


def quantize_4bit(A, quant_type, blocksize):
    t = Q._thresholds(quant_type, A.device)
    return K["nf4_quantize"].quantize_4bit_triton(A, t, blocksize, quant_type == "nf4")


def quantize_4bit_ref(A, quant_type, blocksize):
    return Q.quantize_4bit_torch(A, blocksize, quant_type)


def _dynamic_map(signed, device):
    return Q.create_dynamic_map(signed=signed).to(device=device, dtype=torch.float32)


def quantize_8bit(A, signed, blocksize):
    return K["nf4_quantize"].quantize_8bit_triton(A, _dynamic_map(signed, A.device), blocksize)


def quantize_8bit_ref(A, signed, blocksize):
    return Q.quantize_8bit_torch(A, _dynamic_map(signed, A.device), blocksize)


# NF4 dequantization. The packed weight and its absmax come from quantizing A
# with the PyTorch path (as Params4bit does), and with nested=True the absmax
# is double quantized as bitsandbytes does it (offset = mean, 8-bit blocks of
# 256). The codebook is NF4's or FP4's: the kernel is a 16-entry table lookup.
# `capability` picks the per-GPU launch configuration table (row counts,
# int32 word loads, LUT strategy), which the CPU runner has no GPU to ask for.
def _nf4_state(A, codebook, blocksize, nested):
    packed, absmax = Q.quantize_4bit_torch(A, blocksize, codebook)
    code = torch.tensor(Q.NF4_CODE if codebook == "nf4" else Q.FP4_CODE, dtype=torch.float32, device=A.device)
    if not nested:
        return packed, absmax, None, None, None, code
    offset = absmax.mean()
    code2 = _dynamic_map(True, A.device)
    qabsmax, absmax2 = Q.quantize_8bit_torch(absmax - offset, code2, 256)
    return packed, qabsmax, code2, absmax2, offset.view(1), code


def dequantize_nf4(A, codebook, blocksize, nested, out_dtype, capability):
    nf4 = K["nf4"]
    packed, absmax, code2, absmax2, offset, code = _nf4_state(A, codebook, blocksize, nested)
    saved = nf4._capability
    nf4._capability = lambda index: tuple(capability)
    try:
        return nf4.dequantize_nf4(
            packed.view(-1, 1), absmax, code2, absmax2, offset, code, blocksize, 256, A.shape, _dtype(out_dtype)
        )
    finally:
        nf4._capability = saved


def dequantize_nf4_ref(A, codebook, blocksize, nested, out_dtype, capability):
    A = A.float()
    packed, absmax, code2, absmax2, offset, code = _nf4_state(A, codebook, blocksize, nested)
    if nested:
        absmax = Q.dequantize_8bit_blockwise(absmax, absmax2, code2, 256) + offset
    return Q.dequantize_4bit_blockwise(packed, absmax, blocksize, codebook, A.shape, _dtype(out_dtype), code=code)


# --- 8-bit and 32-bit optimizer steps (Adam/AdamW, Lion, AdEMAMix) -----------------
# One in-place step on a weight p with gradient g, compared with the stand-in's
# PyTorch step. The weight dtype is a setting (cases are float32; p and g are
# rounded to it), as the optimizer state does not follow it. The state comes
# from a seed: 8-bit state is random codes into the signed (first moment) and
# unsigned (second moment) dynamic maps with random per-256-block absmax;
# 32-bit state is random moments. The outputs are the updated weight, state
# and absmax.
OPT_BLOCK = 256


def _opt_state(algo, bits, n, seed):
    gen = torch.Generator().manual_seed(seed)
    blocks = -(n // -OPT_BLOCK)
    moments1 = 2 if algo == "ademamix" else 1
    if bits == 8:
        s1 = torch.randint(0, 256, (moments1, n), generator=gen, dtype=torch.uint8)
        s2 = torch.randint(0, 256, (n,), generator=gen, dtype=torch.uint8)
        a1 = torch.rand(moments1, blocks, generator=gen) * 0.1
        a2 = torch.rand(blocks, generator=gen) * 1e-3
    else:
        s1 = torch.randn(moments1, n, generator=gen) * 1e-2
        s2 = torch.rand(n, generator=gen) * 1e-4
        a1 = a2 = None
    if moments1 == 1:
        s1, a1 = s1[0], (a1[0] if a1 is not None else None)
    s1 = s1.contiguous()
    if algo == "lion":
        return s1, None, a1, None
    return s1, s2, a1, a2


def _opt_call(fns, p, g, algo, bits, wdtype, state_seed, step, lr, beta1, beta2, weight_decay, gnorm_scale, extra):
    dt = _dtype(wdtype)
    p = p.detach().to(dt).contiguous().clone()
    g = g.detach().to(dt).contiguous().clone()
    s1, s2, a1, a2 = (None if t is None else t.to(p.device) for t in _opt_state(algo, bits, p.numel(), state_seed))
    q1, q2 = _dynamic_map(True, p.device), _dynamic_map(False, p.device)
    fn = fns[(algo, bits)]
    if algo == "adam":
        if bits == 8:
            fn(p, g, s1, s2, q1, q2, a1, a2, step, lr, beta1, beta2, 1e-8, weight_decay, gnorm_scale, decay_before=extra)
        else:
            fn(p, g, s1, s2, step, lr, beta1, beta2, 1e-8, weight_decay, gnorm_scale, decay_before=extra)
    elif algo == "lion":
        if bits == 8:
            fn(p, g, s1, q1, a1, step, lr, beta1, beta2, weight_decay, gnorm_scale)
        else:
            fn(p, g, s1, step, lr, beta1, beta2, weight_decay, gnorm_scale)
    else:
        # extra = (beta3, alpha)
        if bits == 8:
            fn(p, g, s1, s2, q1, q2, a1, a2, step, lr, beta1, beta2, *extra, 1e-8, weight_decay, gnorm_scale)
        else:
            fn(p, g, s1, s2, step, lr, beta1, beta2, *extra, 1e-8, weight_decay, gnorm_scale)
    if bits == 8:
        # Codes as numbers, so the oracle can allow one code step (below).
        s1 = s1.float()
        s2 = s2.float() if s2 is not None else None
    return tuple(t for t in (p, s1, s2, a1, a2) if t is not None)


# The kernels update 8-bit moments with an fma and requantize with a
# reciprocal multiply; the PyTorch path rounds the product and divides. A
# value that lands on a midpoint between two codes can then round to either
# neighbour, so an 8-bit state code may differ by one step. The weights and
# absmax are held to the normal tolerances.
OPT_TOLERANCES = {torch.float32: (1e-5, 1e-4)}
CODE_STEP = 1.0 / OPT_TOLERANCES[torch.float32][0]


def _opt_atol_scale(algo, bits, **_):
    if bits != 8:
        return 1.0
    codes = 1 if algo == "lion" else 2
    return [1.0] + [CODE_STEP] * codes + [1.0] * codes


def _opt_kernels():
    adam, la = K["adam8bit_blockwise"], K["lion_ademamix_8bit"]
    return {
        ("adam", 8): adam.adam_8bit_blockwise_step,
        ("adam", 32): adam.adam_32bit_step,
        ("lion", 8): la.lion_8bit_blockwise_step,
        ("lion", 32): la.lion_32bit_step,
        ("ademamix", 8): la.ademamix_8bit_blockwise_step,
        ("ademamix", 32): la.ademamix_32bit_step,
    }


def _opt_refs():
    adam, la = K["optim._adam_torch"], K["optim._lion_ademamix_torch"]
    return {
        ("adam", 8): adam.adam_8bit_blockwise_torch,
        ("adam", 32): adam.adam_32bit_torch,
        ("lion", 8): la.lion_8bit_blockwise_torch,
        ("lion", 32): la.lion_32bit_torch,
        ("ademamix", 8): la.ademamix_8bit_blockwise_torch,
        ("ademamix", 32): la.ademamix_32bit_torch,
    }


def optimizer_step(p, g, algo, bits, wdtype, state_seed, step, lr, beta1, beta2, weight_decay, gnorm_scale, extra):
    return _opt_call(_opt_kernels(), p, g, algo, bits, wdtype, state_seed, step, lr, beta1, beta2, weight_decay, gnorm_scale, extra)


def optimizer_step_ref(p, g, algo, bits, wdtype, state_seed, step, lr, beta1, beta2, weight_decay, gnorm_scale, extra):
    return _opt_call(_opt_refs(), p, g, algo, bits, wdtype, state_seed, step, lr, beta1, beta2, weight_decay, gnorm_scale, extra)


def _opt_params(algo, bits):
    if algo == "adam":
        # decay_before: AdamW's decoupled decay before the step (bitsandbytes
        # >= 0.51) or after it (older bitsandbytes).
        extra = (True, False)
    elif algo == "ademamix":
        extra = ((0.9999, 5.0), (0.999, 8.0))  # (beta3, alpha)
    else:
        extra = (None,)
    return Params(
        algo=(algo,),
        bits=(bits,),
        wdtype=("float32", "bfloat16", "float16"),
        state_seed=Seed(),
        step=(1, 2, 10, 1000),
        lr=(1e-3, 1e-2, 1e-4),
        beta1=(0.9, 0.0, 0.5),
        beta2=(0.999, 0.95) if algo != "lion" else (0.99, 0.999),
        weight_decay=(0.0, 0.01, 0.1),
        gnorm_scale=(1.0, 0.5),
        extra=extra,
    )


QUANT_DIMS = {"M": Dim(min=1, max=64, hints=(1, 8, 64)), "N": Dim(min=1, max=4096, hints=(64, 256, 1000, 4096))}
OPT_DIMS = {"N": Dim(min=1, max=1 << 16, hints=(1, 255, 256, 257, 1024, 4096, 65536))}
# The launchers take contiguous tensors (the stand-in calls .contiguous()
# first), so there is no layout to fuzz.
QUANT = dict(noncontiguous=False)


# --- FP8 (DeepSeek-style 1x128 activation and 128x128 weight blocks) ------------
# Blocks are quantized in float32 with scale = amax / 448 (1 for an all-zero
# block), as act_quant does, so the kernel and the reference see the same
# e4m3 codes and scales.
E4M3 = torch.float8_e4m3fn


def _fp8_blocks(X, bn, bk):
    X = X.float()
    N, Kd = X.shape
    nb, kb = -(-N // bn), -(-Kd // bk)
    P = X.new_zeros(nb * bn, kb * bk)
    P[:N, :Kd] = X
    s = P.view(nb, bn, kb, bk).abs().amax((1, 3)) / 448.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = (P.view(nb, bn, kb, bk) / s[:, None, :, None]).view(nb * bn, kb * bk)[:N, :Kd]
    return q.to(E4M3).contiguous(), s


def _fp8_expand(s, bn, bk, N, Kd):
    return s.repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :Kd]


def _blocked(x, block):
    # act_quant needs whole blocks per row: drop the ragged tail.
    n = x.shape[-1] // block * block
    if n == 0:
        raise ValueError(f"needs at least {block} columns")
    return x[:, :n]


def fp8_act_quant(x, block):
    y, scale = K["fp8"].act_quant(_blocked(x, block), block)
    return y.float(), scale


def fp8_act_quant_ref(x, block):
    x = _blocked(x, block).float()
    s = x.view(x.shape[0], -1, block).abs().amax(-1) / 448.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    y = (x.view(x.shape[0], -1, block) / s[..., None]).view(x.shape).to(E4M3)
    return y.float(), s


# weight_dequant only reaches the kernel for CUDA tensors whose shape tiles
# evenly (a PyTorch expansion otherwise); call the kernel's launcher, which
# masks ragged edges, the way it does then.
def fp8_weight_dequant(W, out_dtype, block):
    w, s = _fp8_blocks(W, block, block)
    return K["fp8"].weight_dequant_block(w, s, block, _dtype(out_dtype))


def fp8_weight_dequant_ref(W, out_dtype, block):
    w, s = _fp8_blocks(W, block, block)
    return (w.float() * _fp8_expand(s, block, block, *W.shape)).to(_dtype(out_dtype))


def fp8_block_matmul(A, W, out_dtype):
    a, a_s = _fp8_blocks(A, 1, 128)
    w, w_s = _fp8_blocks(W, 128, 128)
    return K["fp8"].w8a8_block_fp8_matmul_triton(a, w, a_s, w_s, [128, 128], _dtype(out_dtype))


def _fp8_dequant_operands(A, W):
    a, a_s = _fp8_blocks(A, 1, 128)
    w, w_s = _fp8_blocks(W, 128, 128)
    a = a.double() * _fp8_expand(a_s, 1, 128, *A.shape).double()
    w = w.double() * _fp8_expand(w_s, 128, 128, *W.shape).double()
    return a, w


def fp8_block_matmul_ref(A, W, out_dtype):
    a, w = _fp8_dequant_operands(A, W)
    return a @ w.T


def _fp8_mm_scale(A, W, out_dtype):
    # float32 accumulation: error grows with sum_k |a_ik| |w_jk|.
    a, w = _fp8_dequant_operands(A, W)
    return a.abs() @ w.abs().T


FP8_DIMS = {
    "M": Dim(min=1, max=64, hints=(1, 4, 16, 64)),
    "N": Dim(min=1, max=512, hints=(128, 256, 384, 200)),
    "K": Dim(min=1, max=512, hints=(128, 256, 512, 300)),
}
_fp8_out = Params(out_dtype=("bfloat16", "float16", "float32"))

TARGETS = [
    Target("rms_norm", rms_norm, rms_norm_ref, [Tensor("X", ROW_N), Tensor("W", ("N",))], DIMS, params=_eps, backward=True),
    Target(
        "gemma_rms_norm",
        gemma_rms_norm,
        gemma_rms_norm_ref,
        [Tensor("X", ROW_N), Tensor("W", ("N",))],
        DIMS,
        params=_eps,
        backward=True,
    ),
    Target(
        "layer_norm",
        layer_norm,
        layer_norm_ref,
        [Tensor("X", ROW_N), Tensor("W", ("N",)), Tensor("B", ("N",))],
        DIMS,
        params=_eps,
        values=LAYER_NORM_VALUES,
        backward=True,
    ),
    Target(
        "add_rms_norm",
        add_rms_norm,
        add_rms_norm_ref,
        [Tensor("X", ROW_N), Tensor("residual", ROW_N), Tensor("W", ("N",))],
        DIMS,
        params=_eps,
    ),
    Target("swiglu", swiglu, swiglu_ref, [Tensor("e", ROW_N), Tensor("g", ROW_N)], DIMS, **GATED),
    Target("geglu_exact", geglu_exact, geglu_exact_ref, [Tensor("e", ROW_N), Tensor("g", ROW_N)], DIMS, **GATED),
    Target("geglu_approx", geglu_approx, geglu_approx_ref, [Tensor("e", ROW_N), Tensor("g", ROW_N)], DIMS, **GATED),
    Target("rope", rope, rope_ref, QK_INPUTS, BHSD, backward=True, grad_inputs=("Q", "Kt"), atol_scale=_magnitude),
    Target(
        "rope_indexed",
        rope_indexed,
        rope_indexed_ref,
        QK_INPUTS,
        BHSD,
        params=_pos_seed,
        backward=True,
        grad_inputs=("Q", "Kt"),
        atol_scale=_magnitude,
    ),
    Target(
        "qk_norm_rope",
        qk_norm_rope,
        qk_norm_rope_ref,
        # Norm weights near 1, as trained q_norm / k_norm weights are.
        QK_INPUTS[:2] + [Tensor("Wq", ("D",), values="positive"), Tensor("Wk", ("D",), values="positive")] + QK_INPUTS[2:],
        QKN,
        params=_qk_params,
        backward=True,
        # Unsloth only fuses frozen norm weights (it falls back otherwise).
        grad_inputs=("Q", "Kt"),
        atol_scale=_magnitude,
    ),
    Target(
        "cross_entropy",
        cross_entropy,
        cross_entropy_ref,
        [Tensor("logits", ("M", "V"))],
        {"M": ROWS, "V": VOCAB},
        params=_ce_params,
        # Losses are always float32, computed from fp32-upcast logits.
        tolerances={torch.float16: (1e-4, 1e-4), torch.bfloat16: (1e-4, 1e-4)},
        backward=True,
    ),
    Target(
        "quantize_4bit",
        quantize_4bit,
        quantize_4bit_ref,
        [Tensor("A", ROW_N)],
        QUANT_DIMS,
        params=Params(quant_type=("nf4", "fp4"), blocksize=QBLOCK),
        **QUANT,
    ),
    Target(
        "quantize_8bit",
        quantize_8bit,
        quantize_8bit_ref,
        [Tensor("A", ROW_N)],
        QUANT_DIMS,
        # 256 is bitsandbytes' double-quant block; the kernel takes any power of 2.
        params=Params(signed=(True, False), blocksize=(256, 64, 128, 512, 1024, 2048, 4096)),
        **QUANT,
    ),
    Target(
        "dequantize_nf4",
        dequantize_nf4,
        dequantize_nf4_ref,
        [Tensor("A", ROW_N)],
        QUANT_DIMS,
        dtypes=[torch.float32],
        params=Params(
            codebook=("nf4", "fp4"),
            blocksize=QBLOCK,
            nested=(True, False),
            out_dtype=("bfloat16", "float16", "float32"),
            capability=((8, 0), (9, 0), (10, 0), (7, 5), (12, 0)),
        ),
        **QUANT,
    ),
    Target(
        "fp8_act_quant",
        fp8_act_quant,
        fp8_act_quant_ref,
        [Tensor("x", ("M", "K"))],
        FP8_DIMS,
        params=Params(block=(128, 64, 256)),
        unsupported=(r"needs at least \d+ columns",),
        **QUANT,
    ),
    Target(
        "fp8_weight_dequant",
        fp8_weight_dequant,
        fp8_weight_dequant_ref,
        [Tensor("W", ("N", "K"))],
        FP8_DIMS,
        params=Params(out_dtype=("bfloat16", "float16", "float32"), block=(128, 64, 32)),
        **QUANT,
    ),
    Target(
        "fp8_block_matmul",
        fp8_block_matmul,
        fp8_block_matmul_ref,
        [Tensor("A", ("M", "K")), Tensor("W", ("N", "K"))],
        FP8_DIMS,
        params=_fp8_out,
        atol_scale=_fp8_mm_scale,
        **QUANT,
    ),
] + [
    Target(
        f"{algo}_{bits}bit_step",
        optimizer_step,
        optimizer_step_ref,
        [Tensor("p", ("N",)), Tensor("g", ("N",))],
        OPT_DIMS,
        dtypes=[torch.float32],
        params=_opt_params(algo, bits),
        tolerances=OPT_TOLERANCES,
        atol_scale=_opt_atol_scale,
        **QUANT,
    )
    for algo in ("adam", "lion", "ademamix")
    for bits in (8, 32)
]
