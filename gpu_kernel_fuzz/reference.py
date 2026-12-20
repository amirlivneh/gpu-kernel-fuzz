"""Float64 references and input plumbing shared by the LLM-serving projects.

vLLM and SGLang implement the same operations (varlen prefill attention,
paged decode attention, attention-state merging, fused MoE, int8/fp8
activation quantization), so their targets share these references and the
helpers that turn the fuzzer's plain tensors into the batch metadata the
kernels expect (sequence lengths, KV slot tables, expert routing). The
normalization references at the end are shared by Liger and Unsloth.

Everything derived from a case is computed from the case's tensors and
params only, so the kernel side and the reference side see the same layout.
"""

from __future__ import annotations

import math
import random

import torch

# --- batching -----------------------------------------------------------------


def split_lengths(total: int, nseq: int, seed: int, min_len: int = 1) -> list[int]:
    """Split `total` tokens into at most `nseq` sequences of >= min_len tokens."""
    nseq = max(1, min(nseq, total // max(1, min_len)))
    rng = random.Random(seed)
    cuts = sorted(rng.sample(range(1, total), nseq - 1)) if nseq > 1 and total > 1 else []
    bounds = [0] + cuts + [total]
    lengths = [b - a for a, b in zip(bounds, bounds[1:])]
    return [n for n in lengths if n > 0] or [total]


def starts(lengths: list[int]) -> list[int]:
    out, acc = [], 0
    for n in lengths:
        out.append(acc)
        acc += n
    return out


# --- attention ------------------------------------------------------------------


def expand_kv_heads(kv: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """[T, Hkv, D] -> [T, Hq, D]: query head h reads kv head h // (Hq // Hkv)."""
    group = num_q_heads // kv.shape[1]
    return kv.repeat_interleave(group, dim=1)


def attention_ref(q, k, v, scale: float, causal: bool, q_offset: int = 0):
    """Attention for one sequence. q [Tq, Hq, D], k/v [Tk, Hkv, D*] -> [Tq, Hq, Dv].

    With causal=True, query i sits at position q_offset + i of the key
    sequence and attends keys 0..q_offset+i. Returns (out, lse) with lse in
    natural log, shape [Tq, Hq].
    """
    k = expand_kv_heads(k, q.shape[1])
    v = expand_kv_heads(v, q.shape[1])
    s = torch.einsum("qhd,khd->hqk", q, k) * scale
    if causal:
        tq, tk = q.shape[0], k.shape[0]
        qpos = torch.arange(tq).unsqueeze(1) + q_offset
        kpos = torch.arange(tk).unsqueeze(0)
        s = s.masked_fill(kpos > qpos, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)  # [H, Tq]
    p = torch.softmax(s, dim=-1)
    out = torch.einsum("hqk,khd->qhd", p, v)
    return out, lse.transpose(0, 1)


def varlen_attention_ref(q, k, v, lengths: list[int], scale: float, causal: bool):
    """Packed varlen self-attention: q/k/v [T, H*, D], sequences laid out back to back."""
    out = torch.empty(q.shape[0], q.shape[1], v.shape[-1], dtype=q.dtype)
    for s, n in zip(starts(lengths), lengths):
        out[s : s + n] = attention_ref(q[s : s + n], k[s : s + n], v[s : s + n], scale, causal)[0]
    return out


def in_value_units(out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention output divided by max(1, max |v|), in float64.

    An attention output is a weighted average of value rows, so its rounding
    error scales with the value magnitudes, not with the (possibly cancelled)
    output. Both the kernel and the reference side return this, so a fixed
    tolerance means "relative to the largest value".
    """
    scale = max(1.0, float(v.detach().abs().max())) if v.numel() else 1.0
    return out.to(torch.float64) / scale


def merge_states_ref(prefix_out, prefix_lse, suffix_out, suffix_lse):
    """Combine two partial attention results over disjoint key sets.

    out [T, H, D], lse [T, H] (natural log). An lse of +inf marks an empty
    partial result (as both vLLM and SGLang treat it), like -inf.
    """
    p = prefix_lse.masked_fill(torch.isposinf(prefix_lse), float("-inf"))
    s = suffix_lse.masked_fill(torch.isposinf(suffix_lse), float("-inf"))
    lse = torch.logaddexp(p, s)
    wp = torch.exp(p - lse).unsqueeze(-1)
    ws = torch.exp(s - lse).unsqueeze(-1)
    return prefix_out * wp + suffix_out * ws, lse


# --- MoE --------------------------------------------------------------------------


def route(logits: torch.Tensor, top_k: int, renormalize: bool = True):
    """Softmax top-k routing, computed in float32 on CPU so the kernel side and
    the reference side pick the same experts. Returns (weights fp32, ids int32)."""
    probs = torch.softmax(logits.detach().to("cpu", torch.float32), dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        w = w / w.sum(-1, keepdim=True)
    return w.contiguous(), ids.to(torch.int32).contiguous()


def moe_align_block_size(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """What vLLM's and SGLang's moe_align_block_size CUDA op computes.

    Sorts the flattened (token, k) slots by expert and pads each expert's run
    to a multiple of block_m with the sentinel topk_ids.numel(). Returns
    (sorted_token_ids, expert_ids per block, num_tokens_post_padded).
    """
    flat = topk_ids.flatten().cpu().long()
    sentinel = flat.numel()
    sorted_ids: list[int] = []
    expert_ids: list[int] = []
    for e in range(num_experts):
        slots = (flat == e).nonzero().flatten().tolist()
        if not slots:
            continue
        pad = (-len(slots)) % block_m
        run = slots + [sentinel] * pad
        sorted_ids += run
        expert_ids += [e] * (len(run) // block_m)
    total = len(sorted_ids)
    # The CUDA op sizes its outputs for the worst case; mimic that padding.
    max_len = flat.numel() + num_experts * (block_m - 1)
    max_len = math.ceil(max_len / block_m) * block_m
    sorted_ids += [sentinel] * (max_len - total)
    expert_ids += [-1] * (max_len // block_m - len(expert_ids))
    return (
        torch.tensor(sorted_ids, dtype=torch.int32),
        torch.tensor(expert_ids, dtype=torch.int32),
        torch.tensor([total], dtype=torch.int32),
    )


def moe_gemm_ref(a, w, topk_weights, topk_ids, mul_routed_weight: bool):
    """Per-slot expert GEMM: out[t, k] = a[t] @ w[ids[t, k]].T (* weights[t, k]).

    a [M, K], w [E, N, K] -> [M, top_k, N].
    """
    ids = topk_ids.long()
    out = torch.einsum("mk,mjnk->mjn", a, w[ids])
    if mul_routed_weight:
        out = out * topk_weights.to(out.dtype).unsqueeze(-1)
    return out


# --- quantization ----------------------------------------------------------------


def quant_units(q: torch.Tensor, scale: torch.Tensor, x: torch.Tensor, qmax: float, eps: float = 1e-10) -> torch.Tensor:
    """Dequantized values, measured in steps of the ideal per-row scale.

    q [..., N] quantized, scale broadcastable to it, x the input. Returns
    q * scale / s where s = max(absmax(x row), eps) / qmax: a correct int8
    kernel is within 0.5 of x / s, a correct fp8 kernel within fp8 rounding.
    """
    s = (x.to(torch.float64).abs().amax(-1, keepdim=True).clamp_min(eps)) / qmax
    return q.to(torch.float64) * scale.to(torch.float64) / s.to(q.device)


def quant_units_ref(x: torch.Tensor, qmax: float, eps: float = 1e-10) -> torch.Tensor:
    s = (x.to(torch.float64).abs().amax(-1, keepdim=True).clamp_min(eps)) / qmax
    return x.to(torch.float64) / s


def grouped(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """[..., N] -> [..., N // group_size, group_size]."""
    return x.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)


# --- normalization ----------------------------------------------------------------
# Liger and Unsloth compute LayerNorm and RMSNorm per row in float32 with the
# fused backward of the Triton tutorial: they save the row mean (LayerNorm) and
# the inverse standard deviation, then form dX = rstd * (dY*W - mean(dY*W) -
# xhat * mean(dY*W*xhat)). On rows where every value is close to the row mean
# (LayerNorm) or with one column (RMSNorm), 1 - xhat^2 is tiny, so this
# difference cancels: one float32 step in the saved mean or rstd becomes an
# error of up to a few percent of dX (issues 3 and 89). Any float32
# implementation rounds the mean and rstd; PyTorch's autograd rounds them in
# other places, so how far it is off varies from case to case and is no
# measure of what float32 can achieve. In float32 the references below do the
# kernels' arithmetic, so the oracle's case-dtype comparison measures that.
# The float64 reference, which defines the exact answer, is unchanged.


class _Float32LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, B, eps):
        mean = X.mean(-1, keepdim=True)
        xc = X - mean
        rstd = torch.rsqrt((xc * xc).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(X, W, mean, rstd)
        return xc * rstd * W + B

    @staticmethod
    def backward(ctx, dY):
        X, W, mean, rstd = ctx.saved_tensors
        xhat = (X - mean) * rstd
        wdy = dY * W
        c1 = (xhat * wdy).mean(-1, keepdim=True)
        c2 = wdy.mean(-1, keepdim=True)
        dX = (wdy - (xhat * c1 + c2)) * rstd
        n = X.shape[-1]
        return dX, (dY * xhat).reshape(-1, n).sum(0), dY.reshape(-1, n).sum(0), None


def layer_norm_ref(X, W, B, eps):
    """LayerNorm over the last dim; in float32 it does the fused kernels' arithmetic."""
    if X.dtype == torch.float32:
        return _Float32LayerNorm.apply(X, W, B, eps)
    return torch.nn.functional.layer_norm(X, (X.shape[-1],), W, B, eps)


class _Float32RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, eps, offset):
        rstd = torch.rsqrt((X * X).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(X, W, rstd)
        ctx.offset = offset
        return X * rstd * (W + offset)

    @staticmethod
    def backward(ctx, dY):
        X, W, rstd = ctx.saved_tensors
        normed = X * rstd
        wdy = dY * (W + ctx.offset)
        dX = rstd * (wdy - normed * (wdy * normed).mean(-1, keepdim=True))
        return dX, (dY * normed).reshape(-1, X.shape[-1]).sum(0), None, None


def rms_norm_ref(X, W, eps, offset: float = 0.0):
    """X * rsqrt(mean(X^2) + eps) * (W + offset); in float32 it does the fused kernels' arithmetic."""
    if X.dtype == torch.float32:
        return _Float32RMSNorm.apply(X, W, eps, offset)
    return X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * (offset + W)
