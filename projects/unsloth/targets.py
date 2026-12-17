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
"""

import importlib
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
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
    names = ["rms_layernorm", "layernorm", "rope_embedding", "swiglu", "geglu", "cross_entropy_loss"]
    names += ["fused_add_rms_layernorm", "qk_norm_rope"]
    mods = {n: importlib.import_module(f"unsloth.kernels.{n}") for n in names}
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
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * W


# --- Gemma RMSNorm: all fp32, scales by (1 + W) -------------------------------
def gemma_rms_norm(X, W, eps):
    return K["rms_layernorm"].Fast_RMS_Layernorm.apply(X, W, eps, True)


def gemma_rms_norm_ref(X, W, eps):
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + W)


# --- LayerNorm ----------------------------------------------------------------
def layer_norm(X, W, B, eps):
    return K["layernorm"].Fast_Layernorm.apply(X, W, B, eps)


def layer_norm_ref(X, W, B, eps):
    return F.layer_norm(X, (X.shape[-1],), W, B, eps)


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
]
