"""SGLang (https://github.com/sgl-project/sglang) Triton kernels.

SGLang's package imports CUDA extensions and its whole runtime, so instead of
installing it the install steps fetch only the kernel files below at the
commit under test (see gpu_kernel_fuzz.upstream) and this module loads the
host functions from them, with stand-ins for the handful of SGLang helpers
they call. The stand-ins describe an NVIDIA GPU (is_cuda true, is_hip false),
so the code paths under test are the ones SGLang takes on CUDA when it runs
these Triton kernels, except where a comment says otherwise.

Covered: the Triton attention backend (prefill, paged decode with split-KV
and grouped-query heads, attention-state merging), the fused MoE expert GEMM
and int8/fp8 activation quantization.
"""

from types import SimpleNamespace

import torch
import triton.language as tl

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
from gpu_kernel_fuzz import reference as ref
from gpu_kernel_fuzz.upstream import Flags, load_functions, returns, source_dir

OPS = source_dir("sglang") / "python" / "sglang" / "kernels" / "ops"

class _Arch:
    """Stand-in for sglang.kernels.arch.current_arch(): an sm_80 NVIDIA GPU."""

    props = SimpleNamespace(major=8, minor=0)
    num_sms = 108
    cuda = SimpleNamespace(capability=(8, 0))

    def is_sm(self, major, minor=0):
        return (major, minor) == (8, 0)


_ARCH = _Arch()
_PLATFORM = {
    "is_cuda": returns(True),
    "is_hip": returns(False),
    "is_cpu": returns(False),
    "is_xpu": returns(False),
    "is_musa": returns(False),
    "is_npu": returns(False),
    "is_gfx95_supported": returns(False),
    "is_gfx1250_supported": returns(False),
    "is_sm90_supported": returns(False),
    "is_sm100_supported": returns(False),
    "current_arch": returns(_ARCH),
    "get_device_core_count": returns(_ARCH.num_sms),
    "envs": Flags(),
}


def _load(path, *names, **provide):
    return load_functions(OPS / path, names, provide={**_PLATFORM, **provide})


_merge = _load("attention/merge_state.py", "merge_state_triton")
_prefill = _load("attention/prefill_attention.py", "context_attention_fwd")
_decode = _load(
    "attention/decode_attention.py",
    "decode_attention_fwd",
    # Score modifiers are an optional feature this harness does not exercise.
    relative_bias_score_mod=object(),
    unpack_aux_tensors=returns((None, 0, 0, 0)),
)
_int8 = _load("quantization/int8_kernel.py", "per_token_quant_int8", "per_token_group_quant_int8")
# _per_token_group_quant_8bit_raw is the Triton group quantizer SGLang uses
# on ROCm and other non-CUDA, non-CPU platforms (per_token_group_quant_fp8).
_fp8 = _load(
    "quantization/fp8_kernel.py",
    "_per_token_group_quant_8bit_raw",
    is_arch_support_pdl=returns(False),
    fp8_dtype_to_triton=lambda dt: tl.float8e4nv,
    register_fake_if_exists=lambda *a, **k: (lambda f: f),
    ceil_align=lambda x, a: (x + a - 1) // a * a,
)
_numerics = load_functions(OPS.parent / "numerics.py", ["silu_approx_f32"])
_fp8_utils = _load("quantization/fp8_utils.py", "ue8m0_to_fp32")


def _unsupported(name):
    def fail(*args, **kwargs):
        raise NotImplementedError(f"{name} is not loaded by this harness")

    return fail


# Host-copied (paged) expert weights: Triton helpers the MoE kernel calls
# only when b_host_ptr is set, and a host-side kwargs builder.
_host_copy = _load(
    "moe/fused_moe_triton_host_copy.py",
    "matmul_with_host_expert",
    "paged_expert_kernel_kwargs",
    "spread_missing_expert_blocks",
)
_moe = _load(
    "moe/fused_moe_triton_kernels.py",
    "invoke_fused_moe_kernel",
    "moe_sum_reduce_triton",
    is_arch_support_pdl=returns(False),
    is_batch_invariant_mode_enabled=returns(False),
    get_moe_padding_size=returns(0),
    silu_approx_f32=_numerics.silu_approx_f32,
    ue8m0_to_fp32=_fp8_utils.ue8m0_to_fp32,
    per_token_quant_int8=_int8.per_token_quant_int8,
    per_token_group_quant_int8=_int8.per_token_group_quant_int8,
    sglang_per_token_group_quant_int8=_int8.per_token_group_quant_int8,
    per_token_group_quant_fp8=_fp8._per_token_group_quant_8bit_raw,
    sglang_per_token_group_quant_fp8=_fp8._per_token_group_quant_8bit_raw,
    scaled_fp8_quant=_unsupported("scaled_fp8_quant"),
    matmul_with_host_expert=_host_copy.matmul_with_host_expert,
    paged_expert_kernel_kwargs=_host_copy.paged_expert_kernel_kwargs,
    spread_missing_expert_blocks=_host_copy.spread_missing_expert_blocks,
)

TOKENS = Dim(min=1, max=256, hints=(1, 16, 63, 64, 65, 128, 256))
HEADS_KV = Dim(min=1, max=8, hints=(1, 2, 4, 8))
GROUP = Dim(min=1, max=8, hints=(1, 2, 4, 8))
HEAD_DIM = Dim(min=1, max=256, hints=(16, 32, 64, 80, 96, 128, 256))
ATTN_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# mixed_scale inputs (|x| up to ~300) make logits of 1e4 and more, where fp32
# rounding of the logits alone moves the softmax weights by more than any
# fixed tolerance; attention targets use the other distributions.
ATTN_VALUES = ("normal", "small", "large", "constant")


def _q_heads(q):
    """[T, Hkv, G, D] -> [T, Hkv*G, D]: query head h uses kv head h // G."""
    return q.reshape(q.shape[0], q.shape[1] * q.shape[2], q.shape[3])


# --- merge_state ---------------------------------------------------------------
def _empty_rows(lse, which, side, seed):
    """Mark some rows of a partial result empty (lse = +inf or -inf), as the
    cascade/chunked-prefill callers do for requests with no prefix."""
    if which not in (side, "both"):
        return lse
    lse = lse.clone()
    g = torch.Generator().manual_seed(seed)
    rows = torch.rand(lse.shape[0], generator=g) < 0.5
    if side == "suffix" and which == "both":
        # Empty on both sides has no defined result: empty the other half.
        rows = ~rows
    lse[rows.to(lse.device)] = float("inf") if seed % 2 else float("-inf")
    return lse


_merge_params = Params(empty=("none", "none", "prefix", "suffix", "both"), empty_seed=Seed(16))


def merge_state(prefix_output, prefix_lse, suffix_output, suffix_lse, empty, empty_seed):
    p = _empty_rows(prefix_lse, empty, "prefix", empty_seed)
    s = _empty_rows(suffix_lse, empty, "suffix", empty_seed)
    return _merge.merge_state_triton(prefix_output, p, suffix_output, s)


def merge_state_ref(prefix_output, prefix_lse, suffix_output, suffix_lse, empty, empty_seed):
    p = _empty_rows(prefix_lse, empty, "prefix", empty_seed)
    s = _empty_rows(suffix_lse, empty, "suffix", empty_seed)
    return ref.merge_states_ref(prefix_output, p, suffix_output, s)


# --- prefill attention (page size 1, packed varlen) ------------------------------
_attn_params = Params(nseq=(1, 1, 2, 3, 5, 8), split_seed=Seed(16), causal=(True, False))


def prefill_attention(q, k, v, nseq, split_seed, causal):
    q = _q_heads(q)
    lengths = ref.split_lengths(q.shape[0], nseq, split_seed)
    dev = q.device
    b_start = torch.tensor(ref.starts(lengths), dtype=torch.int32, device=dev)
    b_len = torch.tensor(lengths, dtype=torch.int32, device=dev)
    o = torch.empty_like(q)
    _prefill.context_attention_fwd(q, k, v, o, b_start, b_len, max(lengths), is_causal=causal)
    return ref.in_value_units(o, v)


def prefill_attention_ref(q, k, v, nseq, split_seed, causal):
    q = _q_heads(q)
    lengths = ref.split_lengths(q.shape[0], nseq, split_seed)
    return ref.in_value_units(ref.varlen_attention_ref(q, k, v, lengths, q.shape[-1] ** -0.5, causal), v)


# --- paged decode attention (page size 1, split-KV) --------------------------------
def _decode_layout(num_slots, batch, seed):
    """Per-request KV lengths and a shuffled slot table drawn from the KV buffer."""
    lengths = ref.split_lengths(num_slots, batch, seed)
    lengths += [0] * (batch - len(lengths))  # requests may be idle (length 0)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_slots, generator=g)
    return lengths, perm


_decode_params = Params(max_kv_splits=(1, 2, 4, 8, 16), layout_seed=Seed(16), logit_cap=(0.0, 0.0, 30.0))


def decode_attention(q, k_buffer, v_buffer, max_kv_splits, layout_seed, logit_cap):
    q = _q_heads(q)
    batch, heads, dv = q.shape[0], q.shape[1], v_buffer.shape[-1]
    lengths, perm = _decode_layout(k_buffer.shape[0], batch, layout_seed)
    dev = q.device
    kv_indptr = torch.tensor(ref.starts(lengths) + [sum(lengths)], dtype=torch.int32, device=dev)
    kv_indices = perm[: sum(lengths)].to(torch.int32).to(dev)
    # As SGLang's Triton backend: each request gets as many splits as it has
    # MIN_BLOCK_KV-sized chunks, up to the budget.
    splits = [max(1, min(max_kv_splits, -(-n // 32))) for n in lengths]
    num_kv_splits = torch.tensor(splits, dtype=torch.int32, device=dev)
    attn_logits = torch.empty(batch, heads, max_kv_splits, dv, dtype=torch.float32, device=dev)
    attn_lse = torch.empty(batch, heads, max_kv_splits, dtype=torch.float32, device=dev)
    o = torch.empty(batch, heads, dv, dtype=q.dtype, device=dev)
    _decode.decode_attention_fwd(
        q, k_buffer, v_buffer, o, kv_indptr, kv_indices, attn_logits, attn_lse,
        num_kv_splits, max_kv_splits, q.shape[-1] ** -0.5, 1.0, 1.0, logit_cap=logit_cap,
    )  # fmt: skip
    return ref.in_value_units(o, v_buffer)


def decode_attention_ref(q, k_buffer, v_buffer, max_kv_splits, layout_seed, logit_cap):
    q = _q_heads(q)
    lengths, perm = _decode_layout(k_buffer.shape[0], q.shape[0], layout_seed)
    scale = q.shape[-1] ** -0.5
    out = torch.zeros(q.shape[0], q.shape[1], v_buffer.shape[-1], dtype=q.dtype)
    for b, (s, n) in enumerate(zip(ref.starts(lengths), lengths)):
        if n == 0:
            raise ValueError("a request with no KV has no defined attention output")
        slots = perm[s : s + n]
        k = ref.expand_kv_heads(k_buffer[slots], q.shape[1])
        v = ref.expand_kv_heads(v_buffer[slots], q.shape[1])
        scores = torch.einsum("hd,khd->hk", q[b], k) * scale
        if logit_cap > 0:
            scores = logit_cap * torch.tanh(scores / logit_cap)
        out[b] = torch.einsum("hk,khd->hd", torch.softmax(scores, -1), v)
    return ref.in_value_units(out, v_buffer)


# --- fused MoE expert GEMM ---------------------------------------------------------
_moe_params = Params(
    top_k=(1, 2, 2, 4),
    mul_routed_weight=(True, False),
    BLOCK_SIZE_M=(16, 32, 64),
    BLOCK_SIZE_N=(16, 32, 64),
    BLOCK_SIZE_K=(16, 32, 64),
    GROUP_SIZE_M=(1, 8),
)


_COMPUTE = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


def fused_moe_gemm(a, w, router_logits, top_k, mul_routed_weight, **config):
    E = w.shape[0]
    top_k = min(top_k, E)
    weights, ids = ref.route(router_logits, top_k)
    sorted_ids, expert_ids, n_post = ref.moe_align_block_size(ids, config["BLOCK_SIZE_M"], E)
    dev = a.device
    c = torch.zeros(a.shape[0], top_k, w.shape[1], dtype=a.dtype, device=dev)
    _moe.invoke_fused_moe_kernel(
        a, w, None, c, None, None, None, weights.to(dev), ids.to(dev), sorted_ids.to(dev),
        expert_ids.to(dev), n_post.to(dev), mul_routed_weight, top_k, dict(config),
        _COMPUTE[a.dtype], use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False,
    )  # fmt: skip
    return c


def fused_moe_gemm_ref(a, w, router_logits, top_k, mul_routed_weight, **config):
    weights, ids = ref.route(router_logits, min(top_k, w.shape[0]))
    return ref.moe_gemm_ref(a, w, weights, ids, mul_routed_weight)


_sum_params = Params(routed_scaling_factor=(1.0, 1.0, 2.5))


def moe_sum_reduce(x, routed_scaling_factor):
    out = torch.empty(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)
    _moe.moe_sum_reduce_triton(x, out, routed_scaling_factor)
    return out


def moe_sum_reduce_ref(x, routed_scaling_factor):
    return x.sum(1) * routed_scaling_factor


# --- activation quantization ------------------------------------------------------
# Outputs are compared in units of the ideal quantization step (see
# reference.quant_units): a correct int8 kernel is within half a step, a
# correct fp8 e4m3 kernel within half an fp8 ulp (relative 2^-4).
INT8_TOL = {dt: (0.5 + 1e-3, 0.0) for dt in ATTN_DTYPES}
# The Triton group kernel converts with .to(int8), which truncates toward zero.
# That is deliberate upstream: it matches the CUDA kernels and the upstream
# tests, so a code up to one step below the rounded one is accepted.
INT8_TRUNCATING_TOL = {dt: (1.0 + 1e-3, 0.0) for dt in ATTN_DTYPES}
FP8_TOL = {dt: (2.0**-9, 2.0**-4 + 1e-3) for dt in ATTN_DTYPES}
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def per_token_quant_int8(x):
    q, s = _int8.per_token_quant_int8(x)
    return ref.quant_units(q, s, x, 127.0)


def per_token_quant_int8_ref(x):
    return ref.quant_units_ref(x, 127.0)


def per_token_group_quant_int8(x):
    q, s = _int8.per_token_group_quant_int8(x.reshape(x.shape[0], -1), x.shape[-1])
    return ref.quant_units(q.reshape(x.shape), s.unsqueeze(-1), x, 127.0)


def per_token_group_quant_int8_ref(x):
    return ref.quant_units_ref(x, 127.0)


def per_token_group_quant_fp8(x):
    q, s = _fp8._per_token_group_quant_8bit_raw(x.reshape(x.shape[0], -1), x.shape[-1])
    return ref.quant_units(q.reshape(x.shape), s.reshape(x.shape[0], x.shape[1], 1), x, FP8_MAX)


def per_token_group_quant_fp8_ref(x):
    return ref.quant_units_ref(x, FP8_MAX)


ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
GROUPS = Dim(min=1, max=16, hints=(1, 2, 4, 8, 16))
GROUP_SIZE = Dim(min=1, max=256, hints=(32, 64, 128))

TARGETS = [
    Target(
        "merge_state",
        merge_state,
        merge_state_ref,
        [
            Tensor("prefix_output", ("T", "H", "D")),
            Tensor("prefix_lse", ("T", "H"), dtype=torch.float32),
            Tensor("suffix_output", ("T", "H", "D")),
            Tensor("suffix_lse", ("T", "H"), dtype=torch.float32),
        ],
        {"T": Dim(min=1, max=64, hints=(1, 16, 64)), "H": Dim(min=1, max=32, hints=(1, 8, 32)), "D": HEAD_DIM},
        dtypes=ATTN_DTYPES,
        params=_merge_params,
        description="merge two partial attention results by their log-sum-exp (cascade / chunked prefill)",
    ),
    Target(
        "prefill_attention",
        prefill_attention,
        prefill_attention_ref,
        [Tensor("q", ("T", "HKV", "G", "D")), Tensor("k", ("T", "HKV", "D")), Tensor("v", ("T", "HKV", "D"))],
        {"T": TOKENS, "HKV": HEADS_KV, "G": GROUP, "D": HEAD_DIM},
        dtypes=ATTN_DTYPES,
        values=ATTN_VALUES,
        params=_attn_params,
        max_numel=1 << 18,
        # A row of attention weights sums many rounded products; fp32 inputs
        # still go through tl.dot, which may use TF32 on GPUs.
        tolerances={torch.float32: (2e-3, 2e-3)},
        description="varlen prefill attention, page size 1, causal or not, grouped-query heads",
    ),
    Target(
        "decode_attention",
        decode_attention,
        decode_attention_ref,
        [Tensor("q", ("B", "HKV", "G", "D")), Tensor("k_buffer", ("S", "HKV", "D")), Tensor("v_buffer", ("S", "HKV", "D"))],
        {"B": Dim(min=1, max=16, hints=(1, 2, 4, 8, 16)), "HKV": HEADS_KV, "G": GROUP, "D": HEAD_DIM,
         "S": Dim(min=1, max=2048, hints=(1, 31, 32, 33, 64, 256, 1024))},  # fmt: skip
        dtypes=ATTN_DTYPES,
        values=ATTN_VALUES,
        params=_decode_params,
        max_numel=1 << 18,
        tolerances={torch.float32: (2e-3, 2e-3)},
        description="paged decode attention (split-KV stage 1 + reduce stage 2), MHA and grouped heads",
    ),
    Target(
        "fused_moe_gemm",
        fused_moe_gemm,
        fused_moe_gemm_ref,
        [Tensor("a", ("M", "K")), Tensor("w", ("E", "N", "K")), Tensor("router_logits", ("M", "E"), dtype=torch.float32)],
        {"M": Dim(min=1, max=64, hints=(1, 7, 16, 64)), "E": Dim(min=1, max=8, hints=(1, 2, 8)),
         "N": Dim(min=1, max=256, hints=(16, 64, 128, 256)), "K": Dim(min=1, max=256, hints=(16, 64, 128, 256))},  # fmt: skip
        dtypes=ATTN_DTYPES,
        params=_moe_params,
        max_numel=1 << 18,
        # Large inputs give dot products whose terms are ~1e4 but cancel; fp32
        # accumulation (and TF32 on GPUs) is then off by ~1e-2 absolute.
        tolerances={torch.float32: (2e-2, 2e-3), torch.float16: (2e-3, 2e-2), torch.bfloat16: (2e-2, 3e-2)},
        description="fused MoE expert GEMM (fused_moe_kernel) over block-aligned routed tokens",
    ),
    Target(
        "moe_sum_reduce",
        moe_sum_reduce,
        moe_sum_reduce_ref,
        [Tensor("x", ("M", "TOPK", "N"))],
        {"M": Dim(min=1, max=256), "TOPK": Dim(min=1, max=8, hints=(1, 2, 4, 8)), "N": HIDDEN},
        dtypes=ATTN_DTYPES,
        params=_sum_params,
        max_numel=1 << 18,
        # Summing mixed-scale values (up to ~300) cancels; fp32 rounding of
        # the partial sums alone is ~1e-4 absolute.
        tolerances={torch.float32: (1e-3, 1e-4)},
        noncontiguous=False,  # asserts a contiguous input
        description="sum of the top-k expert outputs per token, scaled",
    ),
    Target(
        "per_token_quant_int8",
        per_token_quant_int8,
        per_token_quant_int8_ref,
        [Tensor("x", ("M", "N"))],
        {"M": ROWS, "N": HIDDEN},
        dtypes=ATTN_DTYPES,
        tolerances=INT8_TOL,
        noncontiguous=False,  # asserts a contiguous input
        description="dynamic per-token int8 quantization (absmax / 127)",
    ),
    Target(
        "per_token_group_quant_int8",
        per_token_group_quant_int8,
        per_token_group_quant_int8_ref,
        [Tensor("x", ("M", "NG", "GS"))],
        {"M": ROWS, "NG": GROUPS, "GS": GROUP_SIZE},
        dtypes=ATTN_DTYPES,
        tolerances=INT8_TRUNCATING_TOL,
        noncontiguous=False,  # asserts a contiguous input
        description="dynamic per-token-group int8 quantization",
    ),
    Target(
        "per_token_group_quant_fp8",
        per_token_group_quant_fp8,
        per_token_group_quant_fp8_ref,
        [Tensor("x", ("M", "NG", "GS"))],
        {"M": ROWS, "NG": GROUPS, "GS": GROUP_SIZE},
        dtypes=ATTN_DTYPES,
        tolerances=FP8_TOL,
        noncontiguous=False,
        description="dynamic per-token-group fp8 e4m3 quantization (Triton path used off CUDA)",
    ),
]
