"""Float64 references and input plumbing shared by the LLM-serving projects.

vLLM and SGLang implement the same operations (varlen prefill attention,
paged decode attention, attention-state merging, fused MoE, int8/fp8
activation quantization), so their targets share these references and the
helpers that turn the fuzzer's plain tensors into the batch metadata the
kernels expect (sequence lengths, KV slot tables, expert routing).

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
