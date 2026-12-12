"""vLLM (https://github.com/vllm-project/vllm) Triton kernels.

vLLM's package imports CUDA extensions and its whole engine, so instead of
installing it the install steps fetch only the kernel files below at the
commit under test (see gpu_kernel_fuzz.upstream) and this module loads the
host functions from them, with stand-ins for the vLLM helpers they call. The
stand-ins describe an sm_80 NVIDIA GPU (current_platform.is_cuda() true,
ROCm/XPU false), so the paths under test are the ones vLLM takes there.

Covered: the Triton attention backend (unified paged attention with 2D and
split-KV 3D launches, varlen prefill attention, attention-state merging),
the fused MoE expert GEMM (aligned and naive block assignment, bf16/fp16/fp32
and int8 weight-only), int8 activation quantization, int8 scaled GEMM and
AWQ int4 dequantization and GEMM.
"""

import torch
import triton
import triton.language as tl

from gpu_kernel_fuzz import Dim, Target, Tensor
from gpu_kernel_fuzz import reference as ref
from gpu_kernel_fuzz.upstream import Flags, load_functions, returns, source_dir

SRC = source_dir("vllm") / "vllm"


class _Platform:
    """Stand-in for vllm.platforms.current_platform: an sm_80 CUDA GPU."""

    device_type = "cuda"

    def is_cuda(self):
        return True

    def is_cuda_alike(self):
        return True

    def fp8_dtype(self):
        return torch.float8_e4m3fn

    def has_device_capability(self, capability, device_id=0):
        cap = capability if isinstance(capability, int) else capability[0] * 10 + capability[1]
        return cap <= 80

    def is_device_capability(self, capability, device_id=0):
        cap = capability if isinstance(capability, int) else capability[0] * 10 + capability[1]
        return cap == 80

    def __getattr__(self, name):
        # is_rocm, is_xpu, is_cpu, is_integrated_gpu,
        # is_device_capability_family, ...: all False.
        if name.startswith("__"):
            raise AttributeError(name)
        return returns(False)


class _Logger:
    def __getattr__(self, name):
        return returns(None)


_BASE = {
    "current_platform": _Platform(),
    "triton": triton,
    "tl": tl,
    "envs": Flags(),
    "init_logger": returns(_Logger()),
    "set_triton_allocator": returns(None),
    "use_tensor_descriptor": returns(False),
    "RCP_LN2": 1.4426950408889634,
    "get_max_shared_memory_bytes": returns(163 * 1024),  # A100
}


def _load(path, *names, **provide):
    return load_functions(SRC / path, names, provide={**_BASE, **provide})


_merge = _load("v1/attention/ops/triton_merge_attn_states.py", "merge_attn_states")
_prefill = _load("v1/attention/ops/triton_prefill_attention.py", "context_attention_fwd")

_HELPERS = (
    "apply_alibi_to_score", "apply_softcap", "compute_kv_seq_mask", "compute_tile_loop_bounds",
    "find_seq_idx", "init_softmax_M", "load_qq_bias_tile", "resolve_seq_and_query_len",
    "softmax_step", "split_k_segment_layout", "store_segm_reduce_scalars",
)  # fmt: skip
_helpers = _load("v1/attention/ops/triton_attention_helpers.py", *_HELPERS)
_kvq = _load("v1/kv_cache_interface.py", "KVQuantMode")
_unified = _load(
    "v1/attention/ops/triton_unified_attention.py",
    "unified_attention",
    KVQuantMode=_kvq.KVQuantMode,
    on_gfx1100=returns(False),
    on_gfx1201=returns(False),
    **{name: getattr(_helpers, name) for name in _HELPERS},
)


class _NonCudaPlatform(_Platform):
    """A platform without vLLM's CUDA/ROCm custom ops (XPU, CPU and others)."""

    def is_cuda(self):
        return False

    def is_cuda_alike(self):
        return False


# per_token_group_quant_int8 calls a CUDA/ROCm custom op when one exists and
# its Triton kernel everywhere else; load it as a platform without the op.
_int8 = _load(
    "model_executor/layers/quantization/utils/int8_utils.py",
    "per_token_quant_int8",
    "per_token_group_quant_int8",
    current_platform=_NonCudaPlatform(),
)
_scaled_mm = _load("model_executor/layers/quantization/compressed_tensors/triton_scaled_mm.py", "triton_scaled_mm")
_awq = _load("model_executor/layers/quantization/awq_triton.py", "awq_dequantize_triton", "awq_gemm_triton", "AWQ_TRITON_SUPPORTED_GROUP_SIZES")
_moe = _load(
    "model_executor/layers/fused_moe/fused_moe.py",
    "invoke_fused_moe_triton_kernel",
    enable_swap_ab=returns(False),
    resolve_moe_use_td=returns(False),
    warn_if_moe_use_td_ineffective=returns(None),
)

TOKENS = Dim(min=1, max=256, hints=(1, 16, 31, 32, 33, 64, 128, 256))
HEADS_KV = Dim(min=1, max=8, hints=(1, 2, 4, 8))
GROUP = Dim(min=1, max=8, hints=(1, 2, 4, 8))
HEAD_DIM = Dim(min=1, max=256, hints=(16, 32, 64, 80, 96, 128, 256))
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# A row of attention weights sums many rounded products, and fp32 inputs go
# through tl.dot, which may use TF32 on GPUs.
ATTN_TOL = {torch.float32: (2e-3, 2e-3)}
# mixed_scale inputs (|x| up to ~300) make logits of 1e4 and more, where fp32
# rounding of the logits alone moves the softmax weights by more than any
# fixed tolerance; attention targets use the other distributions.
ATTN_VALUES = ("normal", "small", "large", "constant")


def _q_heads(q):
    """[T, Hkv, G, D] -> [T, Hkv*G, D]: query head h uses kv head h // G."""
    return q.reshape(q.shape[0], q.shape[1] * q.shape[2], q.shape[3])


# --- merge_attn_states ------------------------------------------------------------
# vLLM keeps lse as [H, T]; partial results with lse = +inf are empty.
def _empty_rows(lse, which, side, seed):
    if which not in (side, "both"):
        return lse
    lse = lse.clone()
    g = torch.Generator().manual_seed(seed)
    tokens = torch.rand(lse.shape[1], generator=g) < 0.5
    if side == "suffix" and which == "both":
        # Empty on both sides has no defined result: empty the other half.
        tokens = ~tokens
    lse[:, tokens.to(lse.device)] = float("inf") if seed % 2 else float("-inf")
    return lse


def _merge_params(rng):
    return {
        "empty": rng.choice(["none", "none", "prefix", "suffix", "both"]),
        "empty_seed": rng.getrandbits(16),
        "with_lse": rng.choice([True, False]),
    }


def merge_attn_states(prefix_output, prefix_lse, suffix_output, suffix_lse, empty, empty_seed, with_lse):
    p = _empty_rows(prefix_lse, empty, "prefix", empty_seed)
    s = _empty_rows(suffix_lse, empty, "suffix", empty_seed)
    out = torch.empty_like(prefix_output)
    out_lse = torch.empty_like(prefix_lse) if with_lse else None
    _merge.merge_attn_states(out, prefix_output, p, suffix_output, s, out_lse)
    return (out, out_lse) if with_lse else out


def merge_attn_states_ref(prefix_output, prefix_lse, suffix_output, suffix_lse, empty, empty_seed, with_lse):
    p = _empty_rows(prefix_lse, empty, "prefix", empty_seed).T
    s = _empty_rows(suffix_lse, empty, "suffix", empty_seed).T
    out, lse = ref.merge_states_ref(prefix_output, p, suffix_output, s)
    return (out, lse.T) if with_lse else out


# --- prefill attention (page size 1, packed varlen) --------------------------------
def _prefill_params(rng):
    window = rng.choice([0, 0, 0, 1, 7, 64])
    return {
        "nseq": rng.choice([1, 1, 2, 3, 5, 8]),
        "split_seed": rng.getrandbits(16),
        "causal": rng.choice([True, True, False]),
        "window": window,
        "sinks": rng.choice([False, False, True]),
    }


def _sinks(num_heads, seed):
    return torch.randn(num_heads, generator=torch.Generator().manual_seed(seed)) * 2


def prefill_attention(q, k, v, nseq, split_seed, causal, window, sinks):
    q = _q_heads(q)
    lengths = ref.split_lengths(q.shape[0], nseq, split_seed)
    dev = q.device
    o = torch.empty_like(q)
    _prefill.context_attention_fwd(
        q, k, v, o,
        torch.tensor(ref.starts(lengths), dtype=torch.int32, device=dev),
        torch.tensor(lengths, dtype=torch.int32, device=dev),
        max(lengths),
        is_causal=causal,
        sliding_window_q=window or None,
        sinks=_sinks(q.shape[1], split_seed).to(dev) if sinks else None,
    )  # fmt: skip
    return ref.in_value_units(o, v)


def _masked_attention(q, k, v, scale, mask, sink=None):
    """q [Tq, H, D], k/v [Tk, H, D], mask [Tq, Tk] (True = attend), sink [H] logits."""
    s = torch.einsum("qhd,khd->hqk", q, k) * scale
    s = s.masked_fill(~mask, float("-inf"))
    if sink is not None:
        s = torch.cat([s, sink.to(s.dtype).view(-1, 1, 1).expand(-1, s.shape[1], 1)], dim=-1)
    p = torch.softmax(s, dim=-1)
    if sink is not None:
        p = p[..., :-1]
    return torch.einsum("hqk,khd->qhd", p, v)


def prefill_attention_ref(q, k, v, nseq, split_seed, causal, window, sinks):
    q = _q_heads(q)
    lengths = ref.split_lengths(q.shape[0], nseq, split_seed)
    sink = _sinks(q.shape[1], split_seed).to(q.dtype) if sinks else None
    out = torch.empty(q.shape[0], q.shape[1], v.shape[-1], dtype=q.dtype)
    for s0, n in zip(ref.starts(lengths), lengths):
        pos = torch.arange(n)
        mask = torch.ones(n, n, dtype=torch.bool)
        if causal:
            mask &= pos[:, None] >= pos[None, :]
        if window:
            mask &= (pos[:, None] - pos[None, :]) <= window
        kk = ref.expand_kv_heads(k[s0 : s0 + n], q.shape[1])
        vv = ref.expand_kv_heads(v[s0 : s0 + n], q.shape[1])
        out[s0 : s0 + n] = _masked_attention(q[s0 : s0 + n], kk, vv, q.shape[-1] ** -0.5, mask, sink)
    return ref.in_value_units(out, v)


# --- unified paged attention ---------------------------------------------------------
def _paged_layout(num_tokens, num_blocks, block_size, nseq, seed):
    """Per-sequence query lengths, context lengths and block tables.

    Query tokens are split over the sequences; each sequence also has cached
    context, so kv_len = context + query_len, limited by the cache size.
    """
    rng = __import__("random").Random(seed)
    q_lens = ref.split_lengths(num_tokens, nseq, seed)
    capacity = num_blocks * block_size  # >= 128 >= num_tokens (NB >= 8, BS >= 16)
    kv_lens = []
    for ql in q_lens:
        ctx = rng.choice([0, 0, rng.randint(0, 3 * block_size), rng.randint(0, capacity)])
        kv_lens.append(min(capacity, ql + ctx))
    max_blocks = max(-(-n // block_size) for n in kv_lens)
    g = torch.Generator().manual_seed(seed)
    # Sequences may share physical blocks (as with prefix caching).
    table = torch.stack([torch.randperm(num_blocks, generator=g)[:max_blocks] for _ in q_lens]).to(torch.int32)
    return q_lens, kv_lens, table


def _unified_params(rng):
    return {
        "nseq": rng.choice([1, 2, 3, 4, 8]),
        "layout_seed": rng.getrandbits(16),
        "causal": rng.choice([True, True, True, False]),
        "window": rng.choice([0, 0, 0, 1, 16, 100]),
        "softcap": rng.choice([0.0, 0.0, 0.0, 30.0]),
        "sinks": rng.choice([False, False, True]),
        "split_kv": rng.choice([False, True]),
    }


def _gather_kv(cache, table_row, n):
    block_size = cache.shape[1]
    blocks = table_row[: -(-n // block_size)].long()
    return cache[blocks.to(cache.device)].reshape(-1, cache.shape[2], cache.shape[3])[:n]


def unified_attention(q, key_cache, value_cache, nseq, layout_seed, causal, window, softcap, sinks, split_kv):
    q = _q_heads(q)
    T, H, D = q.shape
    q_lens, kv_lens, table = _paged_layout(T, key_cache.shape[0], key_cache.shape[1], nseq, layout_seed)
    dev = q.device
    out = torch.empty_like(q)
    cu = torch.tensor(ref.starts(q_lens) + [T], dtype=torch.int32, device=dev)
    extra = {}
    if split_kv:
        segments = 16
        dp = triton.next_power_of_2(D)
        extra = dict(
            seq_threshold_3D=1 << 20,
            num_par_softmax_segments=segments,
            softmax_segm_output=torch.empty(T, H, segments, dp, dtype=torch.float32, device=dev),
            softmax_segm_max=torch.empty(T, H, segments, dtype=torch.float32, device=dev),
            softmax_segm_expsum=torch.empty(T, H, segments, dtype=torch.float32, device=dev),
        )
    _unified.unified_attention(
        q, key_cache, value_cache, out, cu, max(q_lens),
        torch.tensor(kv_lens, dtype=torch.int32, device=dev), max(kv_lens),
        D ** -0.5, causal, (window - 1, 0) if window else (-1, -1), table.to(dev), softcap,
        None, None, None, sinks=_sinks(H, layout_seed).to(dev) if sinks else None, **extra,
    )  # fmt: skip
    return ref.in_value_units(out, value_cache)


def unified_attention_ref(q, key_cache, value_cache, nseq, layout_seed, causal, window, softcap, sinks, split_kv):
    q = _q_heads(q)
    T, H, D = q.shape
    q_lens, kv_lens, table = _paged_layout(T, key_cache.shape[0], key_cache.shape[1], nseq, layout_seed)
    sink = _sinks(H, layout_seed).to(q.dtype) if sinks else None
    out = torch.empty_like(q)
    for i, (s0, ql, kl) in enumerate(zip(ref.starts(q_lens), q_lens, kv_lens)):
        k = ref.expand_kv_heads(_gather_kv(key_cache, table[i], kl), H)
        v = ref.expand_kv_heads(_gather_kv(value_cache, table[i], kl), H)
        qpos = torch.arange(ql)[:, None] + (kl - ql)
        kpos = torch.arange(kl)[None, :]
        mask = torch.ones(ql, kl, dtype=torch.bool)
        if causal:
            mask &= kpos <= qpos
        if window:
            # Causal: the last `window` keys. Not causal: symmetric.
            mask &= (qpos - kpos) < window
            if not causal:
                mask &= (kpos - qpos) < window
        qq = q[s0 : s0 + ql]
        if softcap > 0:
            s = torch.einsum("qhd,khd->hqk", qq, k) * D**-0.5
            s = softcap * torch.tanh(s / softcap)
            s = s.masked_fill(~mask, float("-inf"))
            if sink is not None:
                s = torch.cat([s, sink.view(-1, 1, 1).expand(-1, ql, 1)], dim=-1)
            p = torch.softmax(s, -1)[..., :kl]
            out[s0 : s0 + ql] = torch.einsum("hqk,khd->qhd", p, v)
        else:
            out[s0 : s0 + ql] = _masked_attention(qq, k, v, D**-0.5, mask, sink)
    return ref.in_value_units(out, value_cache)


# --- fused MoE expert GEMM ------------------------------------------------------------
_COMPUTE = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


def _moe_params(rng):
    return {
        "top_k": rng.choice([1, 2, 2, 4]),
        "mul_routed_weight": rng.choice([True, False]),
        "int8_weights": rng.choice([False, False, True]),
        "BLOCK_SIZE_M": rng.choice([16, 32, 64]),
        "BLOCK_SIZE_N": rng.choice([16, 32, 64]),
        "BLOCK_SIZE_K": rng.choice([16, 32, 64]),
        "GROUP_SIZE_M": rng.choice([1, 8]),
    }


def _int8_weights(w):
    """Symmetric per-output-channel int8 weights: (w_q [E, N, K] int8, scale [E, N] fp32)."""
    scale = w.detach().to(torch.float32).abs().amax(-1).clamp_min(1e-10) / 127
    w_q = torch.round(w.to(torch.float32) / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return w_q, scale


def fused_moe_gemm(a, w, router_logits, top_k, mul_routed_weight, int8_weights, **config):
    M, E = a.shape[0], w.shape[0]
    top_k = min(top_k, E)
    weights, ids = ref.route(router_logits, top_k)
    dev = a.device
    # vLLM's _prepare_expert_assignment: skip alignment when tokens are sparse.
    if M * top_k * 4 <= E and not int8_weights:
        sorted_ids, expert_ids = None, ids.view(-1)
        n_post = torch.tensor([ids.numel() * config["BLOCK_SIZE_M"]], dtype=torch.int32)
    else:
        sorted_ids, expert_ids, n_post = ref.moe_align_block_size(ids, config["BLOCK_SIZE_M"], E)
        sorted_ids = sorted_ids.to(dev)
    b, b_scale = w, None
    if int8_weights:
        b, b_scale = _int8_weights(w)
        b, b_scale = b.to(dev), b_scale.to(dev)
    c = torch.zeros(M, top_k, w.shape[1], dtype=a.dtype, device=dev)
    _moe.invoke_fused_moe_triton_kernel(
        a, b, c, None, b_scale, weights.to(dev), sorted_ids, expert_ids.to(dev), n_post.to(dev),
        mul_routed_weight, top_k, dict(config), _COMPUTE[a.dtype], use_fp8_w8a8=False,
        use_int8_w8a8=False, use_int8_w8a16=int8_weights, use_int4_w4a16=False, per_channel_quant=False,
    )  # fmt: skip
    return c


def fused_moe_gemm_ref(a, w, router_logits, top_k, mul_routed_weight, int8_weights, **config):
    weights, ids = ref.route(router_logits, min(top_k, w.shape[0]))
    if int8_weights:
        w_q, scale = _int8_weights(w)
        w = w_q.to(torch.float64) * scale.to(torch.float64).unsqueeze(-1)
    return ref.moe_gemm_ref(a, w, weights, ids, mul_routed_weight)


# --- int8 quantization and GEMMs --------------------------------------------------------
INT8_TOL = {dt: (0.5 + 1e-3, 0.0) for dt in DTYPES}


def per_token_quant_int8(x):
    q, s = _int8.per_token_quant_int8(x)
    return ref.quant_units(q, s, x, 127.0)


def per_token_group_quant_int8(x):
    q, s = _int8.per_token_group_quant_int8(x.reshape(x.shape[0], -1), x.shape[-1])
    return ref.quant_units(q.reshape(x.shape), s.unsqueeze(-1), x, 127.0)


def quant_ref(x):
    return ref.quant_units_ref(x, 127.0)


def _scaled_mm_params(rng):
    return {
        "per_token": rng.choice([True, False]),
        "per_channel": rng.choice([True, False]),
        "bias": rng.choice([True, False]),
        "heuristic": rng.choice([True, False]),
    }


def _int8_operands(a, b, per_token, per_channel):
    """Quantize a [M, K] per token (or tensor) and b [K, N] per channel (or tensor) to int8."""

    def quant(x, dim):
        x = x.detach().to("cpu", torch.float32)
        amax = x.abs().amax(dim=dim, keepdim=True) if dim is not None else x.abs().amax().view(1, 1)
        s = amax.clamp_min(1e-10) / 127
        return torch.round(x / s).clamp(-127, 127).to(torch.int8), s

    a_q, sa = quant(a, -1 if per_token else None)
    b_q, sb = quant(b, 0 if per_channel else None)
    return a_q, sa.reshape(-1, 1), b_q, sb.reshape(-1, 1)


def triton_scaled_mm(a, b, bias_vec, per_token, per_channel, bias, heuristic):
    a_q, sa, b_q, sb = _int8_operands(a, b, per_token, per_channel)
    dev = a.device
    return _scaled_mm.triton_scaled_mm(
        a_q.to(dev), b_q.to(dev), sa.to(dev), sb.to(dev), a.dtype,
        bias=bias_vec if bias else None, use_heuristic=heuristic,
    )  # fmt: skip


def triton_scaled_mm_ref(a, b, bias_vec, per_token, per_channel, bias, heuristic):
    a_q, sa, b_q, sb = _int8_operands(a, b, per_token, per_channel)
    out = (a_q.double() @ b_q.double()) * sa.double() * sb.double().T
    return out + bias_vec if bias else out


# AWQ packs eight 4-bit values per int32 in this nibble order.
_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _awq_pack(codes):
    """[R, N] values in 0..15 -> [R, N // 8] int32, AWQ order."""
    c = codes.to(torch.int64).reshape(codes.shape[0], -1, 8)
    packed = torch.zeros(c.shape[:2], dtype=torch.int64)
    for i, j in enumerate(_AWQ_ORDER):
        packed |= c[..., j] << (4 * i)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed)
    return packed.to(torch.int32)


def _awq_operands(codes, zeros, scales):
    """codes [NG, GSZ, 32, N/8, 8] -> ints [K, N] in 0..15 with group size 32 * GSZ;
    zeros [NG, N/8, 8] -> [NG, N] in 0..15; scales [NG, N/8, 8] -> [NG, N]."""
    ng, gsz = codes.shape[0], codes.shape[1]
    if 32 * gsz not in _awq.AWQ_TRITON_SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group size {32 * gsz} is not supported")
    c = codes.cpu().reshape(ng * gsz * 32, -1) % 16
    z = zeros.cpu().reshape(ng, -1) % 16
    return c, z, scales.reshape(ng, -1), 32 * gsz


def _awq_weight(codes, zeros, scales, group_size):
    z = zeros.repeat_interleave(group_size, 0)
    s = scales.to(torch.float64).cpu().repeat_interleave(group_size, 0)
    return ((codes.double() - z.double()) * s).to(scales.device)


def _awq_params(rng):
    return {"split_k_iters": rng.choice([1, 2, 4, 8])}


def awq_dequantize(codes, zeros, scales):
    c, z, s, _ = _awq_operands(codes, zeros, scales)
    dev = scales.device
    return _awq.awq_dequantize_triton(_awq_pack(c).to(dev), s.contiguous(), _awq_pack(z).to(dev))


def awq_dequantize_ref(codes, zeros, scales):
    return _awq_weight(*_awq_operands(codes, zeros, scales))


def _gemm_scale(x, w):
    """max(1, max of |x| @ |w|): the largest sum of term magnitudes. Each
    split-K partial is rounded to fp16, so errors scale with it."""
    return max(1.0, float((x.detach().to("cpu", torch.float64).abs() @ w.cpu().abs()).max()))


def awq_gemm(x, codes, zeros, scales, split_k_iters):
    x = x.reshape(x.shape[0], -1)
    c, z, s, group_size = _awq_operands(codes, zeros, scales)
    dev = x.device
    out = _awq.awq_gemm_triton(x, _awq_pack(c).to(dev), s.contiguous(), _awq_pack(z).to(dev), split_k_iters)
    return out.to(torch.float64) / _gemm_scale(x, _awq_weight(c, z, s, group_size))


def awq_gemm_ref(x, codes, zeros, scales, split_k_iters):
    x = x.reshape(x.shape[0], -1)
    w = _awq_weight(*_awq_operands(codes, zeros, scales))
    return (x @ w) / _gemm_scale(x, w)


ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
GROUPS = Dim(min=1, max=16, hints=(1, 2, 4, 8, 16))
GROUP_SIZE = Dim(min=1, max=256, hints=(32, 64, 128))
EIGHT = Dim(min=8, max=8, hints=(8,))
T32 = Dim(min=32, max=32, hints=(32,))
# Group size is 32 * GSZ; AWQ's Triton kernels support 32, 64 and 128 (3 is
# rejected by the reference as invalid).
GSZ = Dim(min=1, max=4, hints=(1, 2, 4))
AWQ_CODES = ("NG", "GSZ", "T32", "N8", "E8")

TARGETS = [
    Target(
        "merge_attn_states",
        merge_attn_states,
        merge_attn_states_ref,
        [
            Tensor("prefix_output", ("T", "H", "D")),
            Tensor("prefix_lse", ("H", "T"), dtype=torch.float32),
            Tensor("suffix_output", ("T", "H", "D")),
            Tensor("suffix_lse", ("H", "T"), dtype=torch.float32),
        ],
        {"T": Dim(min=1, max=64, hints=(1, 16, 64)), "H": Dim(min=1, max=32, hints=(1, 8, 32)), "D": HEAD_DIM},
        dtypes=DTYPES,
        params=_merge_params,
        description="merge two partial attention results by their log-sum-exp (cascade / chunked prefill)",
    ),
    Target(
        "prefill_attention",
        prefill_attention,
        prefill_attention_ref,
        [Tensor("q", ("T", "HKV", "G", "D")), Tensor("k", ("T", "HKV", "D")), Tensor("v", ("T", "HKV", "D"))],
        {"T": TOKENS, "HKV": HEADS_KV, "G": GROUP, "D": HEAD_DIM},
        dtypes=DTYPES,
        values=ATTN_VALUES,
        params=_prefill_params,
        max_numel=1 << 18,
        tolerances=ATTN_TOL,
        description="varlen prefill attention (context_attention_fwd): causal, sliding window, sinks, grouped heads",
    ),
    Target(
        "unified_attention",
        unified_attention,
        unified_attention_ref,
        [
            Tensor("q", ("T", "HKV", "G", "D")),
            Tensor("key_cache", ("NB", "BS", "HKV", "D")),
            Tensor("value_cache", ("NB", "BS", "HKV", "D")),
        ],
        {"T": Dim(min=1, max=128, hints=(1, 2, 8, 16, 17, 64)), "HKV": HEADS_KV, "G": GROUP, "D": HEAD_DIM,
         "NB": Dim(min=8, max=64, hints=(8, 16, 64)), "BS": Dim(min=16, max=64, hints=(16, 32, 64))},  # fmt: skip
        dtypes=DTYPES,
        values=ATTN_VALUES,
        params=_unified_params,
        max_numel=1 << 18,
        tolerances=ATTN_TOL,
        description="unified paged attention (vLLM Triton backend): prefill+decode batches, 2D and split-KV 3D",
    ),
    Target(
        "fused_moe_gemm",
        fused_moe_gemm,
        fused_moe_gemm_ref,
        [Tensor("a", ("M", "K")), Tensor("w", ("E", "N", "K")), Tensor("router_logits", ("M", "E"), dtype=torch.float32)],
        {"M": Dim(min=1, max=64, hints=(1, 7, 16, 64)), "E": Dim(min=1, max=16, hints=(1, 2, 8, 16)),
         "N": Dim(min=1, max=256, hints=(16, 64, 128, 256)), "K": Dim(min=1, max=256, hints=(16, 64, 128, 256))},  # fmt: skip
        dtypes=DTYPES,
        params=_moe_params,
        max_numel=1 << 18,
        # Large inputs give dot products whose terms are ~1e4 but cancel; fp32
        # accumulation (and TF32 on GPUs) is then off by ~1e-2 absolute.
        tolerances={torch.float32: (2e-2, 2e-3), torch.float16: (2e-3, 2e-2), torch.bfloat16: (2e-2, 3e-2)},
        description="fused MoE expert GEMM (fused_moe_kernel): aligned and naive block assignment, int8 weight-only",
    ),
    Target(
        "per_token_quant_int8",
        per_token_quant_int8,
        quant_ref,
        [Tensor("x", ("M", "N"))],
        {"M": ROWS, "N": HIDDEN},
        dtypes=DTYPES,
        tolerances=INT8_TOL,
        description="dynamic per-token int8 quantization (absmax / 127)",
    ),
    Target(
        "per_token_group_quant_int8",
        per_token_group_quant_int8,
        quant_ref,
        [Tensor("x", ("M", "NG", "GS"))],
        {"M": ROWS, "NG": GROUPS, "GS": GROUP_SIZE},
        dtypes=DTYPES,
        tolerances=INT8_TOL,
        noncontiguous=False,  # asserts a contiguous input
        description="dynamic per-token-group int8 quantization",
    ),
    Target(
        "triton_scaled_mm",
        triton_scaled_mm,
        triton_scaled_mm_ref,
        [Tensor("a", ("M", "K")), Tensor("b", ("K", "N")), Tensor("bias_vec", ("N",))],
        {"M": Dim(min=1, max=256, hints=(1, 16, 32, 33, 64, 128)), "K": Dim(min=1, max=512, hints=(16, 64, 256)),
         "N": Dim(min=1, max=512, hints=(16, 64, 256))},  # fmt: skip
        dtypes=[torch.float16, torch.bfloat16],
        params=_scaled_mm_params,
        max_numel=1 << 17,
        noncontiguous=False,  # operands are re-quantized into new tensors
        description="int8 x int8 scaled GEMM (compressed-tensors W8A8 fallback), per-token/channel scales, bias",
    ),
    Target(
        "awq_dequantize",
        awq_dequantize,
        awq_dequantize_ref,
        [
            Tensor("codes", AWQ_CODES, dtype=torch.int32),
            Tensor("zeros", ("NG", "N8", "E8"), dtype=torch.int32),
            Tensor("scales", ("NG", "N8", "E8"), values="positive"),
        ],
        {"NG": Dim(min=1, max=8, hints=(1, 2, 4, 8)), "GSZ": GSZ, "T32": T32, "N8": Dim(min=1, max=64), "E8": EIGHT},
        dtypes=[torch.float16, torch.bfloat16, torch.float32],
        noncontiguous=False,  # the int4 operands are packed into new tensors
        description="AWQ int4 weight dequantization",
    ),
    Target(
        "awq_gemm",
        awq_gemm,
        awq_gemm_ref,
        [
            Tensor("x", ("M", "NG", "GSZ", "T32")),  # [M, K]
            Tensor("codes", AWQ_CODES, dtype=torch.int32),
            Tensor("zeros", ("NG", "N8", "E8"), dtype=torch.int32),
            Tensor("scales", ("NG", "N8", "E8"), values="positive"),
        ],
        {"M": Dim(min=1, max=32, hints=(1, 16, 31, 32)), "NG": Dim(min=1, max=4, hints=(1, 2, 4)), "GSZ": GSZ,
         "T32": T32, "N8": Dim(min=1, max=16, hints=(1, 4, 8, 16)), "E8": EIGHT},  # fmt: skip
        # vLLM's AWQ supports fp16 activations only (tl.dot cannot accumulate into bf16).
        dtypes=[torch.float16],
        # Split-K partial sums are stored in fp16 before they are added, by
        # design, so outputs are compared relative to the largest sum of term
        # magnitudes (see _gemm_scale). mixed_scale still cancels too much.
        values=("normal", "small", "large", "constant"),
        params=_awq_params,
        max_numel=1 << 17,
        tolerances={torch.float16: (1e-2, 1e-2)},
        description="AWQ int4 weight GEMM with split-K",
    ),
]
