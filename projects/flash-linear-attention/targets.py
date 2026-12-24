"""flash-linear-attention (https://github.com/fla-org/flash-linear-attention).

Normalization and reduction kernels shared by fla's attention layers, with
their options fuzzed alongside the tensors: output dtypes, the fused residual
add and pre-norm output of rms_norm, logit scaling and softcapping in
logsumexp.

Sequence-mixing ops (most of fla's kernels): the chunked, fused-chunk,
fused-recurrent and parallel implementations of an op are each compared
against fla's own ``naive_`` reference for that op, a plain PyTorch loop over
time steps. Tolerances are relative to the largest element of each output, as
in fla's own tests. fla's naive functions compute in float32 whatever they are
given, so every reference that calls one carries the _exact decorator, which
keeps float64 inputs in float64.
"""

import functools
import math
import random
import unittest.mock

import torch
import torch.nn.functional as F
from fla.modules.activations import logsigmoid as fla_logsigmoid
from fla.modules.activations import powglu as fla_powglu
from fla.modules.activations import sigmoid as fla_sigmoid
from fla.modules.activations import sigmoidglu as fla_sigmoidglu
from fla.modules.activations import swiglu as fla_swiglu
from fla.modules.activations import swish as fla_swish
from fla.modules.activations.ops import elu_p1 as fla_elu_p1
from fla.modules.causal_conv1d.ops import causal_conv1d as fla_causal_conv1d
from fla.modules.fused_linear_cross_entropy.ops import logsumexp_fwd
from fla.modules.norm.fused_norm_gate import layer_norm_gated as fla_layer_norm_gated
from fla.modules.norm.fused_norm_gate import rms_norm_gated as fla_rms_norm_gated
from fla.modules.rotary.ops import rotary_embedding as fla_rotary_embedding
from fla.modules.rotary.ops import rotary_embedding_ref as fla_rotary_embedding_ref
from fla.modules.token_shift.ops import token_shift as fla_token_shift
from fla.modules.norm.l2norm import l2norm
from fla.modules.norm.layernorm import rms_norm as fla_rms_norm
from fla.ops.gla import chunk_gla, fused_recurrent_gla
from fla.ops.gla.naive import naive_recurrent_gla
from fla.ops.simple_gla import chunk_simple_gla, fused_chunk_simple_gla, fused_recurrent_simple_gla, parallel_simple_gla
from fla.ops.simple_gla.naive import naive_parallel_simple_gla, naive_recurrent_simple_gla
from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule
from fla.ops.delta_rule.naive import delta_rule_recurrence
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.kda.naive import naive_recurrent_kda
from fla.ops.abc import chunk_abc
from fla.ops.abc.naive import naive_recurrent_abc
from fla.ops.gsa import chunk_gsa, fused_recurrent_gsa
from fla.ops.gsa.naive import naive_recurrent_gsa
from fla.ops.hgrn import chunk_hgrn, fused_recurrent_hgrn
from fla.ops.hgrn.naive import naive_recurrent_hgrn
from fla.ops.rwkv6 import chunk_rwkv6, fused_recurrent_rwkv6
from fla.ops.rwkv6.recurrent_naive import naive_recurrent_rwkv6
from fla.ops.attn import parallel_attn
from fla.ops.attn.naive import naive_parallel_attn
from fla.ops.comba import chunk_comba, fused_recurrent_comba
from fla.ops.comba.naive import naive_recurrent_comba
from fla.ops.gated_oja_rule2 import chunk_gated_oja_rule2, fused_recurrent_gated_oja_rule2
from fla.ops.gated_oja_rule2.naive import naive_recurrent_gated_oja_rule2
from fla.ops.gdn2 import chunk_gdn2, fused_recurrent_gdn2
from fla.ops.gdn2.naive import naive_recurrent_gdn2
from fla.ops.stickbreaking_attn import parallel_stickbreaking_attn
from fla.ops.stickbreaking_attn.naive import naive_stickbreaking_attn
from fla.ops.triadic_gdn import chunk_triadic_gdn, fused_recurrent_triadic_gdn
from fla.ops.triadic_gdn.naive import naive_recurrent_triadic_gdn

from fla.ops.linear_attn import chunk_linear_attn, fused_chunk_linear_attn, fused_recurrent_linear_attn
from fla.ops.linear_attn.naive import naive_recurrent_linear_attn
from fla.ops.retention import chunk_retention, fused_chunk_retention, fused_recurrent_retention, parallel_retention
from fla.ops.retention.naive import naive_retention
from fla.ops.based import fused_chunk_based, parallel_based
from fla.ops.based.naive import naive_parallel_based
from fla.ops.rebased import parallel_rebased
from fla.ops.rebased.naive import naive_parallel_rebased
from fla.ops.forgetting_attn import parallel_forgetting_attn
from fla.ops.forgetting_attn.naive import naive_forgetting_attn
from fla.ops.gated_delta_product import chunk_gated_delta_product
from fla.ops.gated_delta_product.naive import naive_recurrent_gated_delta_product
from fla.ops.momentum_delta_rule import chunk_momentum_delta_rule, fused_recurrent_momentum_delta_rule
from fla.ops.momentum_delta_rule.naive import recurrent_momentum_delta_rule_ref
from fla.ops.precond_gated_delta_rule import chunk_precond_gated_delta_rule, fused_recurrent_precond_gated_delta_rule
from fla.ops.precond_gated_delta_rule.naive import naive_recurrent_precond_gated_delta_rule
from fla.ops.precond_kda import chunk_precond_kda, fused_recurrent_precond_kda
from fla.ops.precond_kda.naive import naive_recurrent_precond_kda
from fla.ops.iso_kdn import chunk_iso_kdn, fused_recurrent_iso_kdn, iso_kdn_gain
from fla.ops.iso_kdn.naive import naive_iso_kdn_gain, naive_recurrent_iso_kdn
from fla.ops.gka import chunk_gka, fused_recurrent_gka
from fla.ops.gka.naive import naive_recurrent_gka, naive_recurrent_gka_chebyshev
from fla.ops.mesa_net import chunk_mesa_net, mesa_net_decoding_one_step
from fla.ops.mesa_net.naive import naive_mesa_net_decoding_one_step, naive_mesa_net_exact
from fla.ops.path_attn import parallel_path_attn
from fla.ops.path_attn.naive import naive_path_attn
from fla.ops.parallax import parallel_parallax
from fla.ops.parallax.naive import naive_parallax
from fla.ops.nsa import parallel_nsa
from fla.ops.nsa.naive import naive_nsa
from fla.ops.wall_attn import parallel_wall_attn
from fla.ops.wall_attn import naive as wall_attn_naive
from fla.ops.wall_attn.naive import naive_wall_attn
from fla.ops.attnres import fused_attnres
from fla.ops.attnres.naive import naive_attnres
from fla.ops.hc import fused_hc_post, fused_hc_pre
from fla.ops.hc.naive import naive_hc_post, naive_hc_pre
from fla.ops.log_linear_attn import chunk_log_linear_attn
from fla.ops.log_linear_attn.naive import naive_log_linear_attn
from fla.ops.ttt import chunk_ttt_linear, fused_chunk_ttt_linear
from fla.ops.ttt.naive import chunk_ttt_linear_ref
from fla.ops.slstm import fused_recurrent_slstm
from fla.ops.slstm.naive import naive_recurrent_slstm
from fla.ops.generalized_delta_rule import (
    chunk_dplr_delta_rule,
    chunk_iplr_delta_rule,
    fused_recurrent_dplr_delta_rule,
    fused_recurrent_iplr_delta_rule,
)
from fla.ops.generalized_delta_rule.dplr.naive import dplr_recurrence
from fla.ops.generalized_delta_rule.iplr.naive import iplr_recurrence
from fla.ops.rwkv7 import fused_mul_recurrent_rwkv7
from fla.ops.rwkv7.gate_output_correction import gate_output_correction
from fla.ops.rwkv7.naive import naive_gate_output_correction
from fla.ops.cyfa import chunk_cyfa, fused_recurrent_cyfa
from fla.ops.cyfa import utils as cyfa_utils
from fla.ops.cyfa.naive import naive_recurrent_cyfa
from torch.overrides import TorchFunctionMode

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
from gpu_kernel_fuzz.spec import VALUE_DISTRIBUTIONS

ROWS = Dim(min=1, max=64, hints=(1, 8, 16, 32, 64))
HIDDEN = Dim(min=1, max=8192)
DIMS = {"M": ROWS, "N": HIDDEN}
ROW_N = ("M", "N")

# Dtypes are named in params (cases are stored as JSON).
_DTYPES = {None: None, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _round_to(t, name):
    # The reference runs in float64; an explicit output dtype rounds the result once.
    return t if name is None else t.to(_DTYPES[name]).to(t.dtype)


_l2_params = Params(eps=(1e-6, 1e-5), output_dtype=(None, "float32", "bfloat16"))


def l2_norm(x, eps, output_dtype):
    return l2norm(x, eps=eps, output_dtype=_DTYPES[output_dtype])


def l2_norm_ref(x, eps, output_dtype):
    # fla adds eps inside the square root: x / sqrt(sum(x^2) + eps).
    return _round_to(x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps), output_dtype)


# rms_norm(x, weight, bias, residual, eps, prenorm, residual_in_fp32): with a
# residual it normalizes x + residual; prenorm also returns that sum (in fp32
# with residual_in_fp32 when no residual is given, else in the residual's dtype).
_rms_params = Params(
    eps=(1e-5, 1e-6),
    use_bias=(False, True),
    use_residual=(False, True),
    prenorm=(False, True),
    residual_in_fp32=(False, True),
)


def rms_norm(x, weight, bias, residual, eps, use_bias, use_residual, prenorm, residual_in_fp32):
    out = fla_rms_norm(
        x,
        weight,
        bias if use_bias else None,
        residual=residual if use_residual else None,
        eps=eps,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
    )
    if prenorm:
        y, res = out
        return y, res
    return out[0] if isinstance(out, tuple) else out


class _ResidualRMSNorm(torch.autograd.Function):
    """fla's rms_norm arithmetic with a residual, for the reference in fp16/bf16.

    With a residual, fla adds x + residual in float32, takes rstd from that
    float32 sum, and saves the sum rounded to the residual's dtype
    (residual_in_fp32 has no effect then). The backward rebuilds
    xhat = rounded sum * float32 rstd, so xhat is off by one rounding step of
    the sum. When dx cancels (one column: dx = w * dy * rstd * (1 - xhat^2),
    and 1 - xhat^2 = eps / (s^2 + eps) is tiny), that step dominates dx
    (issue 56: 8% of dx, which is 4.9e-4 of w * dy * rstd, one fp16 step).
    PyTorch's own autograd rounds differently, so it is no measure of what
    this design can achieve. The oracle compares the kernel's error with this
    reference's error in the case dtype; the exact float64 reference is
    unchanged.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, residual, eps, prenorm):
        s32 = x.float() + residual.float()
        rstd = torch.rsqrt(s32.pow(2).mean(-1, keepdim=True) + eps)
        y = s32 * rstd * weight.float()
        if bias is not None:
            y = y + bias.float()
        s = s32.to(residual.dtype)
        ctx.save_for_backward(s, weight, rstd)
        ctx.has_bias = bias is not None
        ctx.dtypes = (x.dtype, residual.dtype)
        y = y.to(x.dtype)
        return (y, s) if prenorm else y

    @staticmethod
    def backward(ctx, dy, ds=None):
        s, weight, rstd = ctx.saved_tensors
        xhat = s.float() * rstd
        dyf = dy.float()
        wdy = dyf * weight.float()
        dx = (wdy - xhat * (xhat * wdy).mean(-1, keepdim=True)) * rstd
        if ds is not None:
            dx = dx + ds.float()
        rows = (-1, s.shape[-1])
        dw = (dyf * xhat).reshape(rows).sum(0).to(weight.dtype)
        db = dyf.reshape(rows).sum(0).to(weight.dtype) if ctx.has_bias else None
        x_dtype, res_dtype = ctx.dtypes
        return dx.to(x_dtype), dw, db, dx.to(res_dtype), None, None


def rms_norm_ref(x, weight, bias, residual, eps, use_bias, use_residual, prenorm, residual_in_fp32):
    if use_residual and x.dtype in (torch.float16, torch.bfloat16):
        return _ResidualRMSNorm.apply(x, weight, bias if use_bias else None, residual, eps, prenorm)
    s = x + residual if use_residual else x
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight
    if use_bias:
        y = y + bias
    return (y, s) if prenorm else y


_lse_params = Params(scale=(None, 0.5, 2.0), softcapping=(None, 30.0), dtype=(None, "float16", "bfloat16"))


def logsumexp(x, scale, softcapping, dtype):
    return logsumexp_fwd(x, scale=scale, softcapping=softcapping, dtype=_DTYPES[dtype])


def logsumexp_ref(x, scale, softcapping, dtype):
    if scale is not None:
        x = x * scale
    if softcapping is not None:
        x = softcapping * torch.tanh(x / softcapping)
    return _round_to(torch.logsumexp(x, dim=-1), dtype)


# --- Sequence-mixing ops against fla's naive references -----------------------
# Inputs are [B, T, H, K] queries and keys, [B, T, H, V] values and a
# [B, H, K, V] float32 state. T straddles the chunk size (64) and K, V the
# kernels' block sizes.
BATCH = Dim(min=1, max=3, hints=(1, 2))
TIME = Dim(min=1, max=200, hints=(16, 32, 64, 128))
HEADS = Dim(min=1, max=3, hints=(1, 2))
KEY = Dim(min=1, max=80, hints=(16, 32, 64))
VALUE = Dim(min=1, max=80, hints=(16, 32, 64))
SEQ_DIMS = {"B": BATCH, "T": TIME, "H": HEADS, "K": KEY, "V": VALUE}
QK = ("B", "T", "H", "K")
VAL = ("B", "T", "H", "V")
STATE = ("B", "H", "K", "V")

# Values that keep a recurrence finite: "large" and "mixed_scale" overflow the
# state in a few steps, in the kernel and in the reference alike.
SEQ_VALUES = ("normal", "small", "constant", "zeros", "peaked", "ties")
# Without "peaked": for parallax attention its outliers flip softmax ranks
# (like gsa), and the log-linear and DPLR chunked backward passes overflow
# float16 on them (bfloat16 and float32 pass).
PEAK_FREE_VALUES = ("normal", "small", "constant", "zeros", "ties")
# Parallax gradients also cancel exactly on "constant" inputs (as for simple GLA).
PARALLAX_VALUES = ("normal", "small", "zeros", "ties")
# Delta-rule ops subtract what the state already holds for a key. With
# "constant" values every step has the same key, the update cancels to
# rounding noise, and half-precision gradients are noise as well.
# GSA and ABC pass accumulated logits through a softmax over the slots; with
# "peaked" values the logits are in the hundreds and one half-precision
# rounding step flips the winner.
SLOT_VALUES = ("normal", "small", "constant", "zeros", "ties")
DELTA_VALUES = ("normal", "small", "zeros", "peaked", "ties")
# Simple GLA computes the gate gradient as the difference of q.dq and k.dk
# sums. With "constant" values q equals k, the exact gradient cancels to zero
# and the kernel returns float rounding of two large sums. "peaked" values
# (100x elements in k) make those sums large enough that fp16 rounding of dk
# alone leaves a gradient of several units where the exact one is 0 (issue 114).
SGLA_VALUES = ("normal", "small", "zeros", "ties")
# Per dtype (atol, rtol); atol is relative to the largest element of each
# output (atol_scale="output"). fla's tests allow 0.5% of the output's norm.
SEQ_TOLERANCES = {torch.float32: (5e-4, 1e-3), torch.float16: (2e-2, 2e-2), torch.bfloat16: (6e-2, 5e-2)}
# Limits the kernels state in an assertion: not findings.
SEQ_UNSUPPORTED = (
    r"requires even K and V",
    # chunk_gka backward with 16-bit inputs and K < 64 or V < 32
    r"backward is not supported for K=",
    # TTT-Linear has no variable-length backward
    r"bwd of varlen is not implemented",
)
SEQ_GRAD_TOLERANCES = {torch.float32: (1e-3, 2e-3), torch.float16: (3e-2, 3e-2), torch.bfloat16: (1.5e-1, 1e-1)}


def _seq_bounds(B, T, seed):
    """Boundaries of B sequences of random lengths (each at least 1) that share B * T tokens."""
    cuts = sorted(random.Random(seed).sample(range(1, B * T), B - 1))
    return [0, *cuts, B * T]


def _flat(tensors):
    """[B, T, ...] -> [1, B * T, ...]: how fla takes a variable-length batch."""
    return [t.reshape(1, -1, *t.shape[2:]) for t in tensors]


def _varlen(tensors, varlen, split_seed):
    """The tensors and cu_seqlens to call a kernel with: the batch as it is
    (cu_seqlens None), or packed into one row of B sequences of random lengths."""
    if not varlen:
        return tensors, None
    B, T = tensors[0].shape[:2]
    cu_seqlens = torch.tensor(_seq_bounds(B, T, split_seed), dtype=torch.long, device=tensors[0].device)
    return _flat(tensors), cu_seqlens


def _state_rows(state, i):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(_state_rows(s, i) for s in state)
    return state[i : i + 1]


def _cat_states(states):
    if states[0] is None:
        return None
    if isinstance(states[0], tuple):
        return tuple(_cat_states([s[j] for s in states]) for j in range(len(states[0])))
    return torch.cat(states)


def _naive(step, tensors, state=None, varlen=False, split_seed=0, reverse=False):
    """Run a naive reference the way the kernel is asked to run.

    step(*tensors, state) -> (o, final state). A variable-length batch is
    run one sequence at a time on the slices the kernel gets through
    cu_seqlens; a reversed recurrence runs on the time-flipped sequence.
    """

    def run(tensors, state):
        if reverse:
            tensors = [t.flip(1) for t in tensors]
        o, final = step(*tensors, state)
        return (o.flip(1) if reverse else o), final

    if not varlen:
        return run(tensors, state)
    B, T = tensors[0].shape[:2]
    bounds = _seq_bounds(B, T, split_seed)
    tensors = _flat(tensors)
    outs, finals = [], []
    for i, (bos, eos) in enumerate(zip(bounds, bounds[1:])):
        o, final = run([t[:, bos:eos] for t in tensors], _state_rows(state, i))
        outs.append(o)
        finals.append(final)
    return torch.cat(outs, 1), _cat_states(finals)


class _Float64Naive(TorchFunctionMode):
    """Run a naive reference that casts everything to float32 in float64 instead.

    In float32 the "exact" answer has rounding noise of its own, and the
    reference's error in the case dtype, measured against itself, is 0.
    """

    def __enter__(self):
        # Tensors made without a dtype (torch.zeros(B, H, K, V)) follow the default.
        self.default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        return super().__enter__()

    def __exit__(self, *exc):
        # Leave the mode first: it would widen the float32 passed here too.
        super().__exit__(*exc)
        torch.set_default_dtype(self.default_dtype)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        def widen(x):
            return torch.float64 if x is torch.float32 else x

        if func is torch.Tensor.float:
            func = torch.Tensor.double
        return func(*map(widen, args), **{k: widen(v) for k, v in (kwargs or {}).items()})


def _exact(reference):
    """Decorator for references that call an fla naive function: float64
    inputs ask for the exact answer, so compute it in float64 (issue 105).
    In any other dtype the naive function runs as fla wrote it."""

    @functools.wraps(reference)
    def run(*args, **kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)]
        if not any(t.dtype == torch.float64 for t in tensors):
            return reference(*args, **kwargs)
        # x.float() copies a float64 input; x.double() returns x itself. Copy
        # here, so that in-place updates in a naive function miss the inputs.
        def copy(x):
            return x.clone() if isinstance(x, torch.Tensor) else x

        with _Float64Naive():
            return reference(*map(copy, args), **{k: copy(v) for k, v in kwargs.items()})

    return run


def _v_first(state, state_v_first):
    """A [.., K, V] state in the layout the kernel was asked for ([.., V, K] with state_v_first)."""
    if state is None or not state_v_first:
        return state
    return state.transpose(-1, -2).contiguous()


def _outputs(o, final=None):
    """(o, final states...) as a flat tuple of tensors."""
    if final is None:
        return (o,)
    return (o, *final) if isinstance(final, tuple) else (o, final)


def _seq_target(name, kernel, reference, inputs, params, dims=SEQ_DIMS, **options):
    options.setdefault("backward", True)
    options.setdefault("values", SEQ_VALUES)
    options.setdefault("tolerances", SEQ_TOLERANCES)
    options.setdefault("atol_scale", "output")
    options.setdefault("grad_tolerances", SEQ_GRAD_TOLERANCES)
    return Target(
        name,
        kernel,
        reference,
        inputs,
        dims,
        params=params,
        max_numel=1 << 15,
        unsupported=SEQ_UNSUPPORTED,
        **options,
    )


def _delta_target(name, kernel, reference, inputs, params, **options):
    options.setdefault("values", DELTA_VALUES)
    return _seq_target(name, kernel, reference, inputs, params, **options)


def _qkv(*more):
    return [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL), *more, Tensor("h0", STATE, dtype=torch.float32)]


# GLA: h_t = h_{t-1} * exp(g_t) + k_t v_t^T with a per-key-dim log gate g.
_gla_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    state_v_first=(False, True),
    varlen=(False, True),
    split_seed=Seed(),
)
_gla_params = Params(**_gla_space)
_gla_recurrent_params = Params(reverse=(False, True), **_gla_space)
_gla_inputs = _qkv(Tensor("g", QK, map="log_sigmoid"))


def gla_chunk(q, k, v, g, h0, scale, use_initial_state, output_final_state, state_v_first, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    o, ht = chunk_gla(
        q, k, v, g,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def gla_fused_recurrent(q, k, v, g, h0, reverse, scale, use_initial_state, output_final_state, state_v_first, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    o, ht = fused_recurrent_gla(
        q, k, v,
        gk=g,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def gla_ref(q, k, v, g, h0, scale, use_initial_state, output_final_state, state_v_first, varlen, split_seed, reverse=False):
    def step(q, k, v, g, h):
        o, ht = naive_recurrent_gla(q, k, v, g, initial_state=h, output_final_state=output_final_state)
        # naive_recurrent_gla always scales the queries by K ** -0.5.
        return (o if scale is None else o * (scale * q.shape[-1] ** 0.5)), ht

    o, ht = _naive(step, (q, k, v, g), h0 if use_initial_state else None, varlen, split_seed, reverse)
    return _outputs(o, _v_first(ht, state_v_first))


# Simple GLA: one scalar log gate per head and step (g), or a constant
# per-head decay (g_gamma).
_sgla_space = dict(
    gate=("g", "g_gamma"),
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_sgla_chunk_params = Params(state_v_first=(False, True), **_sgla_space)
_sgla_recurrent_params = Params(state_v_first=(False, True), reverse=(False, True), **_sgla_space)
_sgla_fused_chunk_params = Params(**_sgla_space)
_sgla_parallel_params = Params(scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_sgla_inputs = _qkv(Tensor("g", ("B", "T", "H"), map="log_sigmoid"), Tensor("g_gamma", ("H",), map="log_sigmoid"))


_SGLA_GRADS = ("q", "k", "v", "g", "h0")


def _sgla_gates(g, g_gamma, gate):
    return (g, None) if gate == "g" else (None, g_gamma)


def simple_gla_chunk(q, k, v, g, g_gamma, h0, state_v_first, gate, scale, use_initial_state, output_final_state, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    g, g_gamma = _sgla_gates(g, g_gamma, gate)
    o, ht = chunk_simple_gla(
        q, k, v,
        g=g,
        g_gamma=g_gamma,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def simple_gla_fused_recurrent(
    q, k, v, g, g_gamma, h0, state_v_first, reverse, gate, scale, use_initial_state, output_final_state, varlen, split_seed
):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    g, g_gamma = _sgla_gates(g, g_gamma, gate)
    o, ht = fused_recurrent_simple_gla(
        q, k, v,
        g=g,
        g_gamma=g_gamma,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def simple_gla_fused_chunk(q, k, v, g, g_gamma, h0, gate, scale, use_initial_state, output_final_state, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    g, g_gamma = _sgla_gates(g, g_gamma, gate)
    o, ht = fused_chunk_simple_gla(
        q, k, v,
        g=g,
        g_gamma=g_gamma,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def simple_gla_ref(
    q, k, v, g, g_gamma, h0, gate, scale, use_initial_state, output_final_state, varlen, split_seed,
    state_v_first=False, reverse=False,
):
    if gate == "g_gamma":
        # A constant decay per head is the same gate at every step.
        g = g_gamma.expand_as(g)

    def step(q, k, v, g, h):
        return naive_recurrent_simple_gla(q, k, v, g, scale=scale, initial_state=h, output_final_state=output_final_state)

    o, ht = _naive(step, (q, k, v, g), h0 if use_initial_state else None, varlen, split_seed, reverse)
    return _outputs(o, _v_first(ht, state_v_first))


def simple_gla_parallel(q, k, v, g, scale, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    return parallel_simple_gla(q, k, v, g=g, scale=scale, cu_seqlens=cu_seqlens)[0]


@_exact
def simple_gla_parallel_ref(q, k, v, g, scale, varlen, split_seed):
    def step(q, k, v, g, h):
        return naive_parallel_simple_gla(q, k, v, g, scale=scale)[0], None

    return _naive(step, (q, k, v, g), None, varlen, split_seed)[0]


# Delta-rule family: the state is updated towards v_t along k_t, which is
# stable for keys of unit norm and beta in (0, 1), so keys are generated
# with unit norm and beta through a sigmoid. With use_qk_l2norm_in_kernel the
# kernel normalizes q and k itself (again, for k).
def _l2(x):
    # fla's l2norm: eps (1e-6) is added inside the square root.
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


_BTH = ("B", "T", "H")
_delta_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    use_qk_l2norm_in_kernel=(False, True),
    varlen=(False, True),
    split_seed=Seed(),
)
_delta_params = Params(**_delta_space)
_delta_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def delta_rule_chunk(q, k, v, beta, h0, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed):
    (q, k, v, beta), cu_seqlens = _varlen((q, k, v, beta), varlen, split_seed)
    o, ht = chunk_delta_rule(
        q, k, v, beta,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def delta_rule_fused_recurrent(
    q, k, v, beta, h0, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    (q, k, v, beta), cu_seqlens = _varlen((q, k, v, beta), varlen, split_seed)
    o, ht = fused_recurrent_delta_rule(
        q, k, v, beta,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def delta_rule_ref(q, k, v, beta, h0, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed):
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)

    def step(q, k, v, beta, h):
        # delta_rule_recurrence takes [B, H, T, ...] and always scales the queries by K ** -0.5.
        o, ht = delta_rule_recurrence(
            *(t.transpose(1, 2) for t in (q, k, v, beta)), initial_state=h, output_final_state=output_final_state
        )
        o = o.transpose(1, 2)
        return (o if scale is None else o * (scale * q.shape[-1] ** 0.5)), ht

    o, ht = _naive(step, (q, k, v, beta), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# Gated delta rule (scalar log gate per head) and KDA (per-key-dim log gate).
# beta_mode: beta as given, or passed through a sigmoid in the kernel, which
# may then be doubled (allow_neg_eigval).
_gdr_space = dict(
    beta_mode=("plain", "sigmoid", "sigmoid_neg_eigval"),
    state_v_first=(False, True),
    **_delta_space,
)
_gdr_params = Params(**_gdr_space)
_gdr_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("g", _BTH, map="log_sigmoid"),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]
_kda_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("g", QK, map="log_sigmoid"),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def _beta_ref(beta, beta_mode):
    if beta_mode == "plain":
        return beta
    return beta.sigmoid() * (2.0 if beta_mode == "sigmoid_neg_eigval" else 1.0)


def _gated_delta(
    fn, q, k, v, g, beta, h0, beta_mode, state_v_first, scale, use_initial_state, output_final_state,
    use_qk_l2norm_in_kernel, varlen, split_seed,
):
    (q, k, v, g, beta), cu_seqlens = _varlen((q, k, v, g, beta), varlen, split_seed)
    o, ht = fn(
        q, k, v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=beta_mode != "plain",
        allow_neg_eigval=beta_mode == "sigmoid_neg_eigval",
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def _gated_delta_ref(
    naive, q, k, v, g, beta, h0, beta_mode, state_v_first, scale, use_initial_state, output_final_state,
    use_qk_l2norm_in_kernel, varlen, split_seed,
):
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)
    beta = _beta_ref(beta, beta_mode)

    def step(q, k, v, g, beta, h):
        return naive(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h, output_final_state=output_final_state)

    o, ht = _naive(step, (q, k, v, g, beta), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, _v_first(ht, state_v_first))


def gated_delta_rule_chunk(q, k, v, g, beta, h0, **settings):
    return _gated_delta(chunk_gated_delta_rule, q, k, v, g, beta, h0, **settings)


def gated_delta_rule_fused_recurrent(q, k, v, g, beta, h0, **settings):
    return _gated_delta(fused_recurrent_gated_delta_rule, q, k, v, g, beta, h0, **settings)


def gated_delta_rule_ref(q, k, v, g, beta, h0, **settings):
    return _gated_delta_ref(naive_recurrent_gated_delta_rule, q, k, v, g, beta, h0, **settings)


def kda_chunk(q, k, v, g, beta, h0, **settings):
    return _gated_delta(chunk_kda, q, k, v, g, beta, h0, **settings)


def kda_fused_recurrent(q, k, v, g, beta, h0, **settings):
    return _gated_delta(fused_recurrent_kda, q, k, v, g, beta, h0, **settings)


def kda_ref(q, k, v, g, beta, h0, **settings):
    return _gated_delta_ref(naive_recurrent_kda, q, k, v, g, beta, h0, **settings)


# HGRN: h_t = exp(g_t) * h_{t-1} + x_t on [B, T, D] inputs.
HIDDEN_SEQ = Dim(min=1, max=300, hints=(16, 32, 64, 128, 256))
HGRN_DIMS = {"B": BATCH, "T": TIME, "D": HIDDEN_SEQ}
_hgrn_inputs = [
    Tensor("x", ("B", "T", "D")),
    Tensor("g", ("B", "T", "D"), map="log_sigmoid"),
    Tensor("h0", ("B", "D")),
]
_hgrn_chunk_params = Params(use_initial_state=(True, False), output_final_state=(True, False))
_hgrn_recurrent_params = Params(
    use_initial_state=(True, False), output_final_state=(True, False), varlen=(False, True), split_seed=Seed()
)


def hgrn_chunk(x, g, h0, use_initial_state, output_final_state):
    o, ht = chunk_hgrn(x, g, initial_state=h0 if use_initial_state else None, output_final_state=output_final_state)
    return _outputs(o, ht)


def hgrn_fused_recurrent(x, g, h0, use_initial_state, output_final_state, varlen, split_seed):
    (x, g), cu_seqlens = _varlen((x, g), varlen, split_seed)
    o, ht = fused_recurrent_hgrn(
        x, g, initial_state=h0 if use_initial_state else None, output_final_state=output_final_state, cu_seqlens=cu_seqlens
    )
    return _outputs(o, ht)


@_exact
def hgrn_ref(x, g, h0, use_initial_state, output_final_state, varlen=False, split_seed=0):
    def step(x, g, h):
        return naive_recurrent_hgrn(x, g, initial_state=h, output_final_state=output_final_state)

    o, ht = _naive(step, (x, g), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# RWKV6: per-key-dim log decay w and a per-head bonus u for the current token.
_rwkv6_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_rwkv6_params = Params(**_rwkv6_space)
_rwkv6_recurrent_params = Params(reverse=(False, True), **_rwkv6_space)
_rwkv6_inputs = [
    Tensor("r", QK),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("w", QK, map="log_sigmoid"),
    Tensor("u", ("H", "K")),
    Tensor("h0", STATE, dtype=torch.float32),
]


def rwkv6_chunk(r, k, v, w, u, h0, scale, use_initial_state, output_final_state, varlen, split_seed):
    (r, k, v, w), cu_seqlens = _varlen((r, k, v, w), varlen, split_seed)
    o, ht = chunk_rwkv6(
        r, k, v, w, u,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def rwkv6_fused_recurrent(r, k, v, w, u, h0, reverse, scale, use_initial_state, output_final_state, varlen, split_seed):
    (r, k, v, w), cu_seqlens = _varlen((r, k, v, w), varlen, split_seed)
    o, ht = fused_recurrent_rwkv6(
        r, k, v, w, u,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
    )
    # The backward of fused_recurrent_rwkv6 takes no gradient for the final
    # state (fla's tests differentiate through o only), so the state is
    # compared as a value and left out of the backward check.
    return _outputs(o, None if ht is None else ht.detach())


def rwkv6_fused_recurrent_ref(r, k, v, w, u, h0, reverse, scale, use_initial_state, output_final_state, varlen, split_seed):
    o, *ht = rwkv6_ref(r, k, v, w, u, h0, scale, use_initial_state, output_final_state, varlen, split_seed, reverse)
    return (o, *(h.detach() for h in ht))


@_exact
def rwkv6_ref(r, k, v, w, u, h0, scale, use_initial_state, output_final_state, varlen, split_seed, reverse=False):
    def step(r, k, v, w, h):
        # naive_recurrent_rwkv6 takes [B, H, T, ...].
        o, ht = naive_recurrent_rwkv6(
            *(t.transpose(1, 2) for t in (r, k, v, w)), u, scale=scale, initial_state=h, output_final_state=output_final_state
        )
        return o.transpose(1, 2), ht

    o, ht = _naive(step, (r, k, v, w), h0 if use_initial_state else None, varlen, split_seed, reverse)
    return _outputs(o, ht)


# GSA and ABC: two linked recurrences through M memory slots, with the
# states hk [B, H, K, M] and hv [B, H, M, V]. Without explicit gates, the
# slot logits s are turned into gates by a kernel of their own.
SLOTS = Dim(min=1, max=48, hints=(16, 32))
SLOT_DIMS = {**SEQ_DIMS, "M": SLOTS}
# chunk_abc builds a block of M elements (tl.full([S]) in logcumsumexp_fwd_kernel),
# which Triton only compiles for a power of two.
ABC_DIMS = {**SEQ_DIMS, "M": Dim(choices=(1, 2, 4, 8, 16, 32, 64))}
_SLOT = ("B", "T", "H", "M")
_slot_states = [
    Tensor("hk0", ("B", "H", "K", "M"), dtype=torch.float32),
    Tensor("hv0", ("B", "H", "M", "V"), dtype=torch.float32),
]
_gsa_inputs = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("s", _SLOT),
    Tensor("g", _SLOT, map="log_sigmoid"),
    *_slot_states,
]
_abc_inputs = [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL), Tensor("s", _SLOT), *_slot_states]
_gsa_space = dict(
    use_gate=(True, False),
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_gsa_chunk_params = Params(checkpoint_level=(2, 0, 1), **_gsa_space)
_gsa_recurrent_params = Params(reverse=(False, True), **_gsa_space)
_abc_params = Params(use_initial_state=(True, False), output_final_state=(True, False))


def gsa_chunk(
    q, k, v, s, g, hk0, hv0, checkpoint_level, use_gate, scale, use_initial_state, output_final_state, varlen, split_seed
):
    (q, k, v, s, g), cu_seqlens = _varlen((q, k, v, s, g), varlen, split_seed)
    o, final = chunk_gsa(
        q, k, v, s,
        g=g if use_gate else None,
        scale=scale,
        initial_state=(hk0, hv0) if use_initial_state else None,
        output_final_state=output_final_state,
        checkpoint_level=checkpoint_level,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, tuple(final) if output_final_state else None)


def gsa_fused_recurrent(
    q, k, v, s, g, hk0, hv0, reverse, use_gate, scale, use_initial_state, output_final_state, varlen, split_seed
):
    (q, k, v, s, g), cu_seqlens = _varlen((q, k, v, s, g), varlen, split_seed)
    o, final = fused_recurrent_gsa(
        q, k, v, s,
        g=g if use_gate else None,
        scale=scale,
        initial_state=(hk0, hv0) if use_initial_state else None,
        output_final_state=output_final_state,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, tuple(final) if output_final_state else None)


@_exact
def gsa_ref(
    q, k, v, s, g, hk0, hv0, use_gate, scale, use_initial_state, output_final_state, varlen, split_seed,
    checkpoint_level=2, reverse=False,
):
    if reverse and not use_gate:
        # The kernel derives the gates from s in forward time order, then
        # runs the recurrence backwards; the naive reference defines no such case.
        raise ValueError("reverse needs explicit gates")

    def step(q, k, v, s, g, h):
        return naive_recurrent_gsa(
            q, k, v, s, g=g if use_gate else None, scale=scale, initial_state=h, output_final_state=output_final_state
        )

    o, final = _naive(step, (q, k, v, s, g), (hk0, hv0) if use_initial_state else None, varlen, split_seed, reverse)
    return _outputs(o, final)


def abc_chunk(q, k, v, s, hk0, hv0, use_initial_state, output_final_state):
    o, final = chunk_abc(
        q, k, v, s, initial_state=(hk0, hv0) if use_initial_state else None, output_final_state=output_final_state
    )
    # As with fused_recurrent_rwkv6, the backward takes no gradient for the
    # final states: they are compared as values only.
    return _outputs(o, tuple(h.detach() for h in final) if output_final_state else None)


@_exact
def abc_ref(q, k, v, s, hk0, hv0, use_initial_state, output_final_state):
    # naive_recurrent_abc takes [B, H, T, ...].
    o, final = naive_recurrent_abc(
        *(t.transpose(1, 2) for t in (q, k, v, s)),
        initial_state=(hk0, hv0) if use_initial_state else None,
        output_final_state=output_final_state,
    )
    return _outputs(o.transpose(1, 2), None if final is None else tuple(h.detach() for h in final))


# Comba: a delta rule whose erase direction p is the key or a scaled copy of it.
_comba_params = Params(p_mode=("half", "key", "none"), **_delta_space)


def _comba_p(k, p_mode):
    # Halving is exact in every float dtype, so kernel and reference see the same p.
    return {"half": k * 0.5, "key": k, "none": None}[p_mode]


def comba_chunk(
    q, k, v, g, beta, h0, p_mode, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    (q, k, v, g, beta), cu_seqlens = _varlen((q, k, v, g, beta), varlen, split_seed)
    o, ht = chunk_comba(
        q=q, k=k, v=v, p=_comba_p(k, p_mode), g=g, beta=beta,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def comba_fused_recurrent(
    q, k, v, g, beta, h0, p_mode, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    (q, k, v, g, beta), cu_seqlens = _varlen((q, k, v, g, beta), varlen, split_seed)
    o, ht = fused_recurrent_comba(
        q=q, k=k, v=v, p=_comba_p(k, p_mode), g=g, beta=beta,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def comba_ref(
    q, k, v, g, beta, h0, p_mode, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    p = k if p_mode == "none" else _comba_p(k, p_mode)
    if use_qk_l2norm_in_kernel:
        q, k, p = _l2(q), _l2(k), _l2(p)

    def step(q, k, v, p, g, beta, h):
        return naive_recurrent_comba(
            q=q, k=k, v=v, p=p, beta=beta, g=g, scale=scale, initial_state=h, output_final_state=output_final_state
        )

    o, ht = _naive(step, (q, k, v, p, g, beta), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# GDN-2: per-key-dim log decay g and erase gate b, per-value-dim write gate w.
_gdn2_params = Params(state_v_first=(False, True), **_delta_space)
_gdn2_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("g", QK, map="log_sigmoid"),
    Tensor("b", QK, map="sigmoid"),
    Tensor("w", VAL, map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def _gdn2(
    fn, q, k, v, g, b, w, h0, state_v_first, scale, use_initial_state, output_final_state,
    use_qk_l2norm_in_kernel, varlen, split_seed,
):
    (q, k, v, g, b, w), cu_seqlens = _varlen((q, k, v, g, b, w), varlen, split_seed)
    o, ht = fn(
        q=q, k=k, v=v, g=g, b=b, w=w,
        scale=scale,
        initial_state=_v_first(h0, state_v_first) if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def gdn2_chunk(q, k, v, g, b, w, h0, **settings):
    return _gdn2(chunk_gdn2, q, k, v, g, b, w, h0, **settings)


def gdn2_fused_recurrent(q, k, v, g, b, w, h0, **settings):
    return _gdn2(fused_recurrent_gdn2, q, k, v, g, b, w, h0, **settings)


@_exact
def gdn2_ref(
    q, k, v, g, b, w, h0, state_v_first, scale, use_initial_state, output_final_state,
    use_qk_l2norm_in_kernel, varlen, split_seed,
):
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)

    def step(q, k, v, g, b, w, h):
        return naive_recurrent_gdn2(
            q=q, k=k, v=v, g=g, b=b, w=w, scale=scale, initial_state=h, output_final_state=output_final_state
        )

    o, ht = _naive(step, (q, k, v, g, b, w), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, _v_first(ht, state_v_first))


# Triadic GDN: each head keeps E state slices, written with the joint key k2 (x) k.
SLICES = Dim(min=1, max=6, hints=(2, 4))
TRIADIC_DIMS = {**SEQ_DIMS, "E": SLICES}
_BTHE = ("B", "T", "H", "E")
_triadic_params = Params(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_triadic_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("k2", _BTHE, map="unit_norm"),
    Tensor("q2", _BTHE),
    Tensor("g", _BTHE, map="log_sigmoid"),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("h0", ("B", "H", "E", "K", "V"), dtype=torch.float32),
]


def _triadic(fn, q, k, v, k2, q2, g, beta, h0, scale, use_initial_state, output_final_state, varlen, split_seed):
    (q, k, v, k2, q2, g, beta), cu_seqlens = _varlen((q, k, v, k2, q2, g, beta), varlen, split_seed)
    o, ht = fn(
        q=q, k=k, v=v, k2=k2, q2=q2, g=g, beta=beta,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def triadic_gdn_chunk(q, k, v, k2, q2, g, beta, h0, **settings):
    return _triadic(chunk_triadic_gdn, q, k, v, k2, q2, g, beta, h0, **settings)


def triadic_gdn_fused_recurrent(q, k, v, k2, q2, g, beta, h0, **settings):
    return _triadic(fused_recurrent_triadic_gdn, q, k, v, k2, q2, g, beta, h0, **settings)


@_exact
def triadic_gdn_ref(q, k, v, k2, q2, g, beta, h0, scale, use_initial_state, output_final_state, varlen, split_seed):
    def step(q, k, v, k2, q2, g, beta, h):
        return naive_recurrent_triadic_gdn(
            q=q, k=k, v=v, k2=k2, q2=q2, g=g, beta=beta, scale=scale, initial_state=h, output_final_state=output_final_state
        )

    o, ht = _naive(step, (q, k, v, k2, q2, g, beta), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# Gated Oja rule 2: a [K, M] slot memory, erased along the unit-norm slot
# code v and written with the gated key.
_oja2_params = Params(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    use_q_l2norm=(False, True),
    use_k_l2norm=(False, True),
    varlen=(False, True),
    split_seed=Seed(),
)
_oja2_inputs = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", VAL, map="unit_norm"),
    Tensor("gv", VAL, map="log_sigmoid"),
    Tensor("b", VAL, map="sigmoid"),
    Tensor("c", QK, map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def _oja2(
    fn, q, k, v, gv, b, c, h0, scale, use_initial_state, output_final_state, use_q_l2norm, use_k_l2norm, varlen, split_seed
):
    (q, k, v, gv, b, c), cu_seqlens = _varlen((q, k, v, gv, b, c), varlen, split_seed)
    o, ht = fn(
        q=q, k=k, v=v, gv=gv, b=b, c=c,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_q_l2norm=use_q_l2norm,
        use_k_l2norm=use_k_l2norm,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


def gated_oja_rule2_chunk(q, k, v, gv, b, c, h0, **settings):
    return _oja2(chunk_gated_oja_rule2, q, k, v, gv, b, c, h0, **settings)


def gated_oja_rule2_fused_recurrent(q, k, v, gv, b, c, h0, **settings):
    return _oja2(fused_recurrent_gated_oja_rule2, q, k, v, gv, b, c, h0, **settings)


@_exact
def gated_oja_rule2_ref(
    q, k, v, gv, b, c, h0, scale, use_initial_state, output_final_state, use_q_l2norm, use_k_l2norm, varlen, split_seed
):
    if use_q_l2norm:
        q = _l2(q)
    if use_k_l2norm:
        k = _l2(k)

    def step(q, k, v, gv, b, c, h):
        return naive_recurrent_gated_oja_rule2(
            q=q, k=k, v=v, gv=gv, b=b, c=c, scale=scale, initial_state=h, output_final_state=output_final_state
        )

    o, ht = _naive(step, (q, k, v, gv, b, c), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# Softmax attention with optional log-decay gates (forgetting attention),
# sliding window and attention sink, and stick-breaking attention.
_attn_params = Params(
    use_gate=(False, True),
    use_sink_bias=(False, True),
    window_size=(None, 1, 7, 64),
    scale=(None, 0.5),
    varlen=(False, True),
    split_seed=Seed(),
)
_attn_inputs = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("g", _BTH, map="log_sigmoid"),
    Tensor("sink_bias", ("H",)),
]


def attn_parallel(q, k, v, g, sink_bias, use_gate, use_sink_bias, window_size, scale, varlen, split_seed):
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    return parallel_attn(
        q, k, v,
        g=g if use_gate else None,
        scale=scale,
        window_size=window_size,
        cu_seqlens=cu_seqlens,
        sink_bias=sink_bias if use_sink_bias else None,
    )


def _naive_parallel_attn_same_dtype(q, k, v, scale, window_size, g, sink_bias):
    """fla's naive_parallel_attn, with the gate cumsum kept in the input dtype.

    The naive reference takes g.float(), so with a gate its scores are float32
    and its last einsum fails on float16 or bfloat16 v. Without this, the
    oracle had no same-dtype reference error for gated cases, and the
    standalone repro crashed on its "PyTorch bfloat16" line (issue 116).
    """
    B, T, HQ, K = q.shape
    H = k.shape[2]
    G = HQ // H
    scale = K**-0.5 if scale is None else scale
    scores = torch.einsum("bqhgd,bkhd->bhgqk", q.reshape(B, T, H, G, K), k) * scale
    row = torch.arange(T, device=q.device)[:, None]
    col = torch.arange(T, device=q.device)[None, :]
    mask = col > row
    if window_size is not None:
        mask = mask | (row - col >= window_size)
    scores = scores.masked_fill(mask, float("-inf"))
    g_cumsum = g.cumsum(1).reshape(B, T, H, G).permute(0, 2, 3, 1)
    scores = scores + (g_cumsum[..., :, None] - g_cumsum[..., None, :])
    if sink_bias is None:
        o = torch.einsum("bhgqk,bkhd->bqhgd", F.softmax(scores, dim=-1), v)
        return o.reshape(B, T, HQ, -1)
    sink = sink_bias.reshape(H, G)[None, :, :, None]
    max_logits = torch.maximum(scores.max(dim=-1).values, sink)
    probs = torch.exp(scores - max_logits[..., None])
    denom = probs.sum(dim=-1) + torch.exp(sink - max_logits)
    o = torch.einsum("bhgqk,bkhd->bqhgd", probs, v)
    return (o / denom.permute(0, 3, 1, 2)[..., None]).reshape(B, T, HQ, -1)


def _attn_probs(q, k, scale, window_size, g, sink_bias):
    """Attention probabilities [B, H, G, T, T] and the sink's share [B, H, G, T]
    (None without a sink), in the dtype of q, as parallel_attn defines them."""
    B, T, HQ, K = q.shape
    H = k.shape[2]
    G = HQ // H
    scores = torch.einsum("bqhgd,bkhd->bhgqk", q.reshape(B, T, H, G, K), k) * scale
    row = torch.arange(T, device=q.device)[:, None]
    col = torch.arange(T, device=q.device)[None, :]
    mask = col > row
    if window_size is not None:
        mask = mask | (row - col >= window_size)
    if g is not None:
        g_cumsum = g.cumsum(1).reshape(B, T, H, G).permute(0, 2, 3, 1)
        scores = scores + (g_cumsum[..., :, None] - g_cumsum[..., None, :])
    scores = scores.masked_fill(mask, float("-inf"))
    if sink_bias is None:
        return F.softmax(scores, dim=-1), None
    sink = sink_bias.reshape(H, G)[None, :, :, None].to(scores.dtype)
    max_logits = torch.maximum(scores.max(dim=-1).values, sink)
    probs = torch.exp(scores - max_logits[..., None])
    sink_probs = torch.exp(sink - max_logits)
    denom = probs.sum(dim=-1) + sink_probs
    return probs / denom[..., None], sink_probs / denom


class _FlashAttnGrad(torch.autograd.Function):
    """forward(q, k, v, g, sink_bias) from `forward`, with the backward that
    parallel_attn computes: FlashAttention's, which forms
    delta = sum(o * do) from the output o as stored (in the input dtype),
    keeps p, dp and ds in float32, and rounds ds and p to the input dtype
    before its dq, dk and dv matmuls.

    delta stands for sum_j p_j (do . v_j). When the sink takes nearly no
    mass and v is nearly constant, do . v_j - delta cancels to under 1% of
    its terms, and one ulp of the stored o moves dq by tens of percent
    (issue 116: o rounds to exactly v in bfloat16, so the kernel's dq is 0
    where the exact one is 0.26). PyTorch's own autograd in bfloat16 takes
    delta from p instead and does not lose those digits, so it is not a
    fair measure of the rounding this design allows.
    """

    @staticmethod
    def forward(ctx, forward, scale, window_size, q, k, v, g, sink_bias):
        o = forward(q, k, v, g, sink_bias)
        ctx.scale, ctx.window_size = scale, window_size
        ctx.save_for_backward(q, k, v, g, sink_bias, o)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, sink_bias, o = ctx.saved_tensors
        dtype = q.dtype
        B, T, HQ, K = q.shape
        H, V = k.shape[2], v.shape[-1]
        G = HQ // H

        def f32(t):
            return None if t is None else t.float()

        qf, kf, vf, gf, sf = f32(q), f32(k), f32(v), f32(g), f32(sink_bias)
        p, p_sink = _attn_probs(qf, kf, ctx.scale, ctx.window_size, gf, sf)
        do5 = do.to(dtype).float().reshape(B, T, H, G, V)
        delta = (o.to(dtype).float().reshape(B, T, H, G, V) * do5).sum(-1).permute(0, 2, 3, 1)
        dp = torch.einsum("bqhgv,bkhv->bhgqk", do5, vf)
        ds = p * (dp - delta[..., None])
        ds_low = ds.to(dtype).float()
        q5 = qf.reshape(B, T, H, G, K)
        dq = torch.einsum("bhgqk,bkhd->bqhgd", ds_low, kf).reshape(B, T, HQ, K) * ctx.scale
        dk = torch.einsum("bhgqk,bqhgd->bkhd", ds_low, q5) * ctx.scale
        dv = torch.einsum("bhgqk,bqhgv->bkhv", p.to(dtype).float(), do5)
        dg = dsink = None
        if g is not None:
            # g_cumsum[t] - g_cumsum[s] enters score (t, s); g_cumsum is a
            # prefix sum of g, so dg is a suffix sum of its gradient.
            dgc = (ds.sum(-1) - ds.sum(-2)).permute(0, 3, 1, 2).reshape(B, T, HQ)
            dg = dgc.flip(1).cumsum(1).flip(1).to(g.dtype)
        if sink_bias is not None:
            dsink = -(p_sink * delta).sum((0, 3)).reshape(sink_bias.shape).to(sink_bias.dtype)
        return None, None, None, dq.to(dtype), dk.to(k.dtype), dv.to(v.dtype), dg, dsink


@_exact
def attn_parallel_ref(q, k, v, g, sink_bias, use_gate, use_sink_bias, window_size, scale, varlen, split_seed):
    def naive(q, k, v, g, sink_bias):
        if g is not None and q.dtype in (torch.float16, torch.bfloat16):
            return _naive_parallel_attn_same_dtype(q, k, v, scale, window_size, g, sink_bias)
        o, _ = naive_parallel_attn(q, k, v, scale=scale, window_size=window_size, g=g, sink_bias=sink_bias)
        return o

    def step(q, k, v, g, h):
        args = (q, k, v, g if use_gate else None, sink_bias if use_sink_bias else None)
        if q.dtype in (torch.float16, torch.bfloat16):
            # PyTorch in the case dtype, for the oracle's same-dtype error,
            # with the kernel's FlashAttention backward (see _FlashAttnGrad).
            # The gated naive reference casts g to float32 and then fails
            # on 16-bit v, so the gate stays in the input dtype here.
            return _FlashAttnGrad.apply(naive, _attn_scale(q, scale), window_size, *args), None
        return naive(*args), None

    return _naive(step, (q, k, v, g), None, varlen, split_seed)[0]


def _attn_underflow(v, varlen, **inputs):
    """Target.underflow_slack: a key whose weight is below float32's smallest
    normal number contributes nothing on a GPU. With a sink logit about 88
    above every score, every weight is, and parallel_attn's exp2(sink - max)
    overflows its denominator to inf, so it returns 0 for outputs of up to
    T * max|v| times that number (issue 113). Stick-breaking attention with
    every score near -94 has weights of 2.2e-41, which round to 0 in bfloat16
    (same exponent range as float32) before the product with v (issue 121).
    With varlen, one packed sequence can hold nearly all B * T tokens."""
    keys = v.shape[0] * v.shape[1] if varlen else v.shape[1]
    return keys * float(v.abs().max()) * torch.finfo(torch.float32).smallest_normal


def _attn_scale(q, scale):
    """The scale parallel_attn applies to q . k: 1/sqrt(K) unless given."""
    return q.shape[-1] ** -0.5 if scale is None else scale


_stickbreaking_params = Params(attend_current=(False, True), scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_stickbreaking_inputs = [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL)]


def stickbreaking_attn_parallel(q, k, v, attend_current, scale, varlen, split_seed):
    (q, k, v), cu_seqlens = _varlen((q, k, v), varlen, split_seed)
    return parallel_stickbreaking_attn(q, k, v, scale=scale, attend_current=attend_current, cu_seqlens=cu_seqlens)


@_exact
def stickbreaking_attn_ref(q, k, v, attend_current, scale, varlen, split_seed):
    def step(q, k, v, h):
        # (o, rem): rem travels as the "state" so both are concatenated over sequences.
        o, rem = naive_stickbreaking_attn(q, k, v, scale=scale, attend_current=attend_current)
        return o, rem

    if not varlen:
        return step(q, k, v, None)
    B, T = q.shape[:2]
    bounds = _seq_bounds(B, T, split_seed)
    q, k, v = _flat((q, k, v))
    parts = [step(q[:, bos:eos], k[:, bos:eos], v[:, bos:eos], None) for bos, eos in zip(bounds, bounds[1:])]
    return torch.cat([o for o, _ in parts], 1), torch.cat([rem for _, rem in parts], 1)


# Linear attention: h_t = h_{t-1} + k_t v_t^T, optionally normalized by
# q_t . (sum of keys so far), whose running sum is a second state z [B, 1, H, K].
_linear_space = dict(
    normalize=(False, True),
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_linear_params = Params(**_linear_space)
_linear_recurrent_params = Params(reverse=(False, True), **_linear_space)
_linear_inputs = _qkv(Tensor("z0", ("B", "H", "K"), dtype=torch.float32))


def _linear_state(h0, z0, normalize, use_initial_state):
    if not use_initial_state:
        return None
    return (h0, z0.unsqueeze(1)) if normalize else h0


def _linear(fn, q, k, v, h0, z0, normalize, scale, use_initial_state, output_final_state, varlen, split_seed, **more):
    (q, k, v), cu_seqlens = _varlen((q, k, v), varlen, split_seed)
    o, ht = fn(
        q, k, v,
        scale=scale,
        initial_state=_linear_state(h0, z0, normalize, use_initial_state),
        output_final_state=output_final_state,
        normalize=normalize,
        cu_seqlens=cu_seqlens,
        **more,
    )
    if not output_final_state:
        # With normalize, the kernels return (None, z state) here although
        # the docstring promises None; the z state is still compared when asked for.
        return o
    return _outputs(o, tuple(ht) if isinstance(ht, (tuple, list)) else ht)


def linear_attn_chunk(q, k, v, h0, z0, **settings):
    return _linear(chunk_linear_attn, q, k, v, h0, z0, **settings)


def linear_attn_fused_chunk(q, k, v, h0, z0, **settings):
    return _linear(fused_chunk_linear_attn, q, k, v, h0, z0, **settings)


def linear_attn_fused_recurrent(q, k, v, h0, z0, reverse, **settings):
    return _linear(fused_recurrent_linear_attn, q, k, v, h0, z0, reverse=reverse, **settings)


@_exact
def linear_attn_ref(
    q, k, v, h0, z0, normalize, scale, use_initial_state, output_final_state, varlen, split_seed, reverse=False
):
    def step(q, k, v, h):
        # The reference computes in float32 and cannot mix in a state of another dtype.
        if h is not None:
            h = tuple(x.float() for x in h) if isinstance(h, tuple) else h.float()
        o, ht = naive_recurrent_linear_attn(
            q, k, v, scale=scale, initial_state=h, output_final_state=output_final_state, normalize=normalize
        )
        return o, tuple(ht) if isinstance(ht, (tuple, list)) else ht

    o, ht = _naive(step, (q, k, v), _linear_state(h0, z0, normalize, use_initial_state), varlen, split_seed, reverse)
    return _outputs(o, ht)


# RetNet retention: simple GLA with a fixed decay per head, 1 - 2^(-5 - h).
# naive_retention has no state, so the kernels run without one.
_retention_space = dict(scale=(None,), varlen=(False, True), split_seed=Seed())
_retention_params = Params(**_retention_space)
_retention_recurrent_params = Params(reverse=(False, True), state_v_first=(False, True), **_retention_space)
_retention_inputs = [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL)]


def _retention(fn, q, k, v, scale, varlen, split_seed, **more):
    (q, k, v), cu_seqlens = _varlen((q, k, v), varlen, split_seed)
    return fn(q, k, v, scale=scale, cu_seqlens=cu_seqlens, **more)[0]


def retention_chunk(q, k, v, **settings):
    return _retention(chunk_retention, q, k, v, **settings)


def retention_fused_chunk(q, k, v, **settings):
    return _retention(fused_chunk_retention, q, k, v, **settings)


def retention_fused_recurrent(q, k, v, **settings):
    return _retention(fused_recurrent_retention, q, k, v, **settings)


def retention_parallel(q, k, v, **settings):
    return _retention(parallel_retention, q, k, v, **settings)


@_exact
def retention_ref(q, k, v, scale, varlen, split_seed, reverse=False, state_v_first=False):
    def step(q, k, v, h):
        # naive_retention takes [B, H, T, ...] and scales the queries by K ** -0.5.
        return naive_retention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2), None

    return _naive(step, (q, k, v), None, varlen, split_seed, reverse)[0]


# Based (Taylor feature map, 1 + s + s^2 / 2) and ReBased (s^2) attention.
# fused_chunk_based asserts K <= 16.
BASED_DIMS = {**SEQ_DIMS, "K": Dim(min=1, max=16, hints=(8, 16))}
_based_params = Params(use_norm=(True, False), scale=(None, 0.5))
# The kernels cast the feature-mapped scores to the input dtype before
# multiplying them with v, so "peaked" values (scores in the thousands,
# squared) overflow half precision even though the normalized output is
# small. Like "large", that is outside the inputs these kernels are built for.
BASED_VALUES = ("normal", "small", "constant", "zeros", "ties")
_based_inputs = [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL)]


def based_fused_chunk(q, k, v, use_norm, scale):
    return fused_chunk_based(q, k, v, scale=scale, use_norm=use_norm)


def based_parallel(q, k, v, use_norm, scale):
    return parallel_based(q, k, v, scale=scale, use_norm=use_norm)


@_exact
def based_ref(q, k, v, use_norm, scale):
    # naive_parallel_based takes [B, H, T, ...].
    o = naive_parallel_based(*(t.transpose(1, 2) for t in (q, k, v)), scale=scale, use_norm=use_norm)
    return o.transpose(1, 2)


_rebased_params = Params(use_normalize=(True, False), use_scale=(True, False), eps=(1e-5, 1e-3))


def rebased_parallel(q, k, v, use_normalize, use_scale, eps):
    return parallel_rebased(q, k, v, eps=eps, use_scale=use_scale, use_normalize=use_normalize)


@_exact
def rebased_ref(q, k, v, use_normalize, use_scale, eps):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    scale = None if use_scale else 1.0
    o = naive_parallel_rebased(q, k, v, scale=scale, use_norm=False)
    if use_normalize:
        # naive_parallel_rebased normalizes with a fixed 1e-6; the kernel takes eps.
        z = naive_parallel_rebased(q, k, torch.ones_like(v[..., :1]), scale=scale, use_norm=False)
        o = o / (z + eps)
    return o.transpose(1, 2)


# Forgetting attention with grouped queries: HQ = H * G query heads share
# each key/value head.
GROUPS = Dim(min=1, max=3, hints=(1, 2))
GQA_DIMS = {**SEQ_DIMS, "G": GROUPS}
_forgetting_params = Params(window_size=(None, 1, 7, 64), scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_forgetting_inputs = [
    Tensor("q", ("B", "T", "H", "G", "K")),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("g", ("B", "T", "H", "G"), map="log_sigmoid"),
]


def _heads(*tensors):
    """Merge the [H, G] head dims into H * G query heads (head h * G + j)."""
    return [t.flatten(2, 3) for t in tensors]


def forgetting_attn_parallel(q, k, v, g, window_size, scale, varlen, split_seed):
    q, g = _heads(q, g)
    (q, k, v, g), cu_seqlens = _varlen((q, k, v, g), varlen, split_seed)
    return parallel_forgetting_attn(q, k, v, g, scale=scale, window_size=window_size, cu_seqlens=cu_seqlens)


@_exact
def forgetting_attn_ref(q, k, v, g, window_size, scale, varlen, split_seed):
    q, g = _heads(q, g)

    def step(q, k, v, g, h):
        return naive_forgetting_attn(q, k, v, g, scale=scale, window_size=window_size), None

    return _naive(step, (q, k, v, g), None, varlen, split_seed)[0]


def _f32(*tensors):
    """float32 copies (float64 under _exact) for naive references that cannot mix dtypes."""
    return [None if t is None else t.float() for t in tensors]


# Gated DeltaProduct: n_h Householder (delta-rule) steps per token, with keys,
# values and betas given per step ([B, T * n_h, ...], step i * n_h + j).
HOUSEHOLDER = Dim(choices=(1, 2, 3))
GDP_DIMS = {**SEQ_DIMS, "NH": HOUSEHOLDER}
_gdp_params = Params(use_gate=(True, False), **_delta_space)
_gdp_inputs = [
    Tensor("q", QK),
    Tensor("k", ("B", "T", "NH", "H", "K"), map="unit_norm"),
    Tensor("v", ("B", "T", "NH", "H", "V")),
    Tensor("g", _BTH, map="log_sigmoid"),
    Tensor("beta", ("B", "T", "NH", "H"), map="sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def _steps(t):
    """[B, T, n_h, ...] -> [B, T * n_h, ...]."""
    return t.flatten(1, 2)


def gated_delta_product_chunk(
    q, k, v, g, beta, h0, use_gate, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    n_h = k.shape[2]
    (q, k, v, g, beta), cu_seqlens = _varlen((q, k, v, g, beta), varlen, split_seed)
    o, ht = chunk_gated_delta_product(
        q, _steps(k), _steps(v), g if use_gate else None, _steps(beta),
        num_householder=n_h,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


@_exact
def gated_delta_product_ref(
    q, k, v, g, beta, h0, use_gate, scale, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed
):
    n_h = k.shape[2]
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)

    def step(q, k, v, g, beta, h):
        o, ht = naive_recurrent_gated_delta_product(
            q, _steps(k), _steps(v), g if use_gate else None, _steps(beta),
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            initial_state=h,
            output_final_state=True,
            num_householder=n_h,
        )
        return o, ht if output_final_state else None

    o, ht = _naive(step, (q, k, v, g, beta), h0 if use_initial_state else None, varlen, split_seed)
    return _outputs(o, ht)


# Momentum delta rule: S_t = alpha_t S_{t-1} - beta_t M_t with a momentum
# M_t = mu_t M_{t-1} + eta_t k_t (p_t S_{t-1} - v_t)^T. The state is the
# stacked (S, M) [2, B, H, K, V]. No variable-length support.
_momentum_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    use_qk_l2norm_in_kernel=(True, False),
    use_p_times_alpha=(True, False),
)
_momentum_params = Params(**_momentum_space)
_momentum_chunk_params = Params(chunk_size=(64, 16, 32), **_momentum_space)
_momentum_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("p", QK, map="unit_norm"),
    Tensor("log_alpha", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("log_mu", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("eta", _BTH, map="sigmoid"),
    Tensor("s0", STATE, dtype=torch.float32),
    Tensor("m0", STATE, dtype=torch.float32),
]


def _momentum(fn, q, k, v, p, log_alpha, log_mu, beta, eta, s0, m0, scale, use_initial_state, output_final_state,
              use_qk_l2norm_in_kernel, use_p_times_alpha, **more):
    o, state = fn(
        q, k, v, log_alpha, log_mu, p=p, beta=beta, eta=eta,
        scale=scale,
        initial_state=torch.stack((s0, m0)) if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_p_times_alpha=use_p_times_alpha,
        **more,
    )
    return _outputs(o, None if state is None else (state[0], state[1]))


def momentum_delta_rule_chunk(*args, **settings):
    return _momentum(chunk_momentum_delta_rule, *args, **settings)


def momentum_delta_rule_fused_recurrent(*args, **settings):
    return _momentum(fused_recurrent_momentum_delta_rule, *args, **settings)


@_exact
def momentum_delta_rule_ref(
    q, k, v, p, log_alpha, log_mu, beta, eta, s0, m0, scale, use_initial_state, output_final_state,
    use_qk_l2norm_in_kernel, use_p_times_alpha, chunk_size=64,
):
    if use_qk_l2norm_in_kernel:
        q, k, p = _l2(q), _l2(k), _l2(p)
    if use_p_times_alpha:
        p = p * log_alpha.exp().unsqueeze(-1)
    o, state = recurrent_momentum_delta_rule_ref(
        q=q, k=k, v=v, log_alpha=log_alpha, log_mu=log_mu, p=p, beta=beta, eta=eta,
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        initial_S=s0 if use_initial_state else None,
        initial_M=m0 if use_initial_state else None,
        output_final_state=output_final_state,
    )
    return _outputs(o, None if state is None else (state[0], state[1]))


# Preconditioned gated delta rule and KDA: keys are rescaled by a squashed
# running estimate A [B, H, K] of their second moment (the ATK state). The
# gated delta rule supports grouped values: HV = H * G value heads, each
# group sharing a key head and its ATK state.
_precond_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    transpose_state_layout=(False, True),
    x=(1.5, 3.0),
    varlen=(False, True),
    split_seed=Seed(),
)
# The naive reference always normalizes q and k. Without in-kernel
# normalization the kernel's gradients skip that step, so the chunked op (the
# one with a backward) is fuzzed with it on, as fla uses it.
_precond_gdr_params = Params(use_qk_l2norm_in_kernel=(True,), **_precond_space)
_precond_gdr_recurrent_params = Params(use_qk_l2norm_in_kernel=(True, False), **_precond_space)
_BTHG = ("B", "T", "H", "G")
_precond_gdr_inputs = [
    Tensor("q", QK, map="unit_norm"),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", ("B", "T", "H", "G", "V")),
    Tensor("g_atk", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("g", _BTHG, dtype=torch.float32, map="log_sigmoid"),
    Tensor("beta_atk", _BTH, map="sigmoid"),
    Tensor("beta", _BTHG, map="sigmoid"),
    Tensor("log_atk_scale", ("H",), dtype=torch.float32, map="log_sigmoid"),
    Tensor("h0", ("B", "H", "G", "K", "V"), dtype=torch.float32),
    Tensor("a0", ("B", "H", "K"), dtype=torch.float32, map="sigmoid"),
]


def _precond_outputs(o, ht, at, output_final_state, transpose_state_layout):
    if not output_final_state:
        return o
    return o, _v_first(ht, transpose_state_layout), at


def _precond_gdr(
    fn, q, k, v, g_atk, g, beta_atk, beta, log_atk_scale, h0, a0, use_qk_l2norm_in_kernel, scale, use_initial_state,
    output_final_state, transpose_state_layout, x, varlen, split_seed,
):
    v, g, beta = _heads(v, g, beta)
    (q, k, v, g_atk, g, beta_atk, beta), cu_seqlens = _varlen((q, k, v, g_atk, g, beta_atk, beta), varlen, split_seed)
    o, ht, at = fn(
        q=q, k=k, v=v, g_atk=g_atk, g=g, beta_atk=beta_atk, beta=beta,
        scale=scale,
        initial_state=_v_first(h0.flatten(1, 2), transpose_state_layout) if use_initial_state else None,
        initial_A_state=a0 if use_initial_state else None,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        transpose_state_layout=transpose_state_layout,
        x=x,
        log_atk_scale=log_atk_scale,
        cu_seqlens=cu_seqlens,
    )
    return (o, ht, at) if output_final_state else o


def precond_gated_delta_rule_chunk(*args, **settings):
    return _precond_gdr(chunk_precond_gated_delta_rule, *args, **settings)


def precond_gated_delta_rule_fused_recurrent(*args, **settings):
    return _precond_gdr(fused_recurrent_precond_gated_delta_rule, *args, **settings)


@_exact
def precond_gated_delta_rule_ref(
    q, k, v, g_atk, g, beta_atk, beta, log_atk_scale, h0, a0, use_qk_l2norm_in_kernel, scale, use_initial_state,
    output_final_state, transpose_state_layout, x, varlen, split_seed,
):
    # The naive reference always normalizes q and k; the kernel is given unit-norm ones.
    v, g, beta = _heads(v, g, beta)

    def step(q, k, v, g_atk, g, beta_atk, beta, state):
        h, a = state if state is not None else (None, None)
        o, ht, at = naive_recurrent_precond_gated_delta_rule(
            *_f32(q, k, v, g_atk, g, beta_atk, beta),
            scale=scale,
            initial_state=None if h is None else h.float(),
            initial_A_state=None if a is None else a.float(),
            output_final_state=output_final_state,
            x=x,
            log_atk_scale=log_atk_scale.float(),
        )
        return o, (ht, at) if output_final_state else None

    state = (h0.flatten(1, 2), a0) if use_initial_state else None
    o, final = _naive(step, (q, k, v, g_atk, g, beta_atk, beta), state, varlen, split_seed)
    if not output_final_state:
        return o
    ht, at = final
    return o, _v_first(ht, transpose_state_layout), at


_precond_kda_params = Params(**_precond_space)
_precond_kda_recurrent_params = Params(use_qk_l2norm_in_kernel=(True, False), **_precond_space)
_precond_kda_inputs = [
    Tensor("q", QK, map="unit_norm"),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("g", QK, dtype=torch.float32, map="log_sigmoid"),
    Tensor("g_atk", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("beta_atk", _BTH, map="sigmoid"),
    Tensor("beta", _BTH, map="sigmoid"),
    Tensor("log_atk_scale", ("H",), dtype=torch.float32, map="log_sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
    Tensor("a0", ("B", "H", "K"), dtype=torch.float32, map="sigmoid"),
]


def _precond_kda(
    fn, q, k, v, g, g_atk, beta_atk, beta, log_atk_scale, h0, a0, scale, use_initial_state, output_final_state,
    transpose_state_layout, x, varlen, split_seed, **more,
):
    (q, k, v, g, g_atk, beta_atk, beta), cu_seqlens = _varlen((q, k, v, g, g_atk, beta_atk, beta), varlen, split_seed)
    o, ht, at = fn(
        q=q, k=k, v=v, g=g, g_atk=g_atk, beta_atk=beta_atk, beta=beta,
        scale=scale,
        initial_state=_v_first(h0, transpose_state_layout) if use_initial_state else None,
        initial_A_state=a0 if use_initial_state else None,
        output_final_state=output_final_state,
        transpose_state_layout=transpose_state_layout,
        x=x,
        log_atk_scale=log_atk_scale,
        cu_seqlens=cu_seqlens,
        **more,
    )
    return (o, ht, at) if output_final_state else o


def precond_kda_chunk(*args, **settings):
    return _precond_kda(chunk_precond_kda, *args, **settings)


def precond_kda_fused_recurrent(*args, **settings):
    return _precond_kda(fused_recurrent_precond_kda, *args, **settings)


@_exact
def precond_kda_ref(
    q, k, v, g, g_atk, beta_atk, beta, log_atk_scale, h0, a0, scale, use_initial_state, output_final_state,
    transpose_state_layout, x, varlen, split_seed, use_qk_l2norm_in_kernel=True,
):
    # The chunked kernel always normalizes q and k; the naive reference never does.
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)

    def step(q, k, v, g, g_atk, beta_atk, beta, state):
        h, a = state if state is not None else (None, None)
        o, ht, at = naive_recurrent_precond_kda(
            *_f32(q, k, v, g, g_atk, beta_atk, beta),
            scale=scale,
            initial_state=None if h is None else h.float(),
            initial_A_state=None if a is None else a.float(),
            output_final_state=output_final_state,
            x=x,
            log_atk_scale=log_atk_scale.float(),
        )
        return o, (ht, at) if output_final_state else None

    o, final = _naive(
        step, (q, k, v, g, g_atk, beta_atk, beta), (h0, a0) if use_initial_state else None, varlen, split_seed
    )
    if not output_final_state:
        return o
    ht, at = final
    return o, _v_first(ht, transpose_state_layout), at


# IsoKDN: KDA whose write strength beta is an isotropic Kalman gain, from a
# scalar precision c per value head driven by positive process noise omega
# and observation noise r. Grouped values: HV = H * G.
_iso_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    info_scale=(None, 4.0),
    use_qk_l2norm_in_kernel=(False, True),
    state_v_first=(False, True),
    varlen=(False, True),
    split_seed=Seed(),
)
_iso_params = Params(**_iso_space)
# The kernel's gain assumes unit-norm keys and takes no gradient through
# their norm, while the naive gain uses |k|^2. Without in-kernel
# normalization the key gradients differ, so the chunked op (the one with a
# backward) normalizes in the kernel, as fla uses it.
_iso_chunk_params = Params(**{**_iso_space, "use_qk_l2norm_in_kernel": (True,)})
# The gain assumes unit-norm keys; "zeros" would make them zero vectors.
ISO_VALUES = ("normal", "small", "peaked", "ties")
_iso_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", ("B", "T", "H", "G", "V")),
    Tensor("g", ("B", "T", "H", "G", "K"), map="log_sigmoid"),
    Tensor("omega", _BTHG, values="positive"),
    Tensor("r", _BTHG, values="positive"),
    Tensor("h0", ("B", "H", "G", "K", "V"), dtype=torch.float32),
    Tensor("c0", ("B", "H", "G"), dtype=torch.float32, values="positive"),
]


def _iso_kdn(
    fn, q, k, v, g, omega, r, h0, c0, scale, use_initial_state, output_final_state, info_scale,
    use_qk_l2norm_in_kernel, state_v_first, varlen, split_seed,
):
    v, g, omega, r = _heads(v, g, omega, r)
    (q, k, v, g, omega, r), cu_seqlens = _varlen((q, k, v, g, omega, r), varlen, split_seed)
    o, final = fn(
        q, k, v, g, omega, r,
        scale=scale,
        initial_state=(_v_first(h0.flatten(1, 2), state_v_first), c0.flatten(1, 2)) if use_initial_state else None,
        output_final_state=output_final_state,
        info_scale=info_scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, tuple(final) if output_final_state else None)


def iso_kdn_chunk(*args, **settings):
    return _iso_kdn(chunk_iso_kdn, *args, **settings)


def iso_kdn_fused_recurrent(*args, **settings):
    return _iso_kdn(fused_recurrent_iso_kdn, *args, **settings)


@_exact
def iso_kdn_ref(
    q, k, v, g, omega, r, h0, c0, scale, use_initial_state, output_final_state, info_scale,
    use_qk_l2norm_in_kernel, state_v_first, varlen, split_seed,
):
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)
    v, g, omega, r = _heads(v, g, omega, r)

    def step(q, k, v, g, omega, r, state):
        o, final = naive_recurrent_iso_kdn(
            q, k, v, g, omega, r,
            scale=scale,
            initial_state=state,
            output_final_state=True,
            info_scale=info_scale,
        )
        return o, final if output_final_state else None

    state = (h0.flatten(1, 2), c0.flatten(1, 2)) if use_initial_state else None
    o, final = _naive(step, (q, k, v, g, omega, r), state, varlen, split_seed)
    if final is None:
        return o
    return o, _v_first(final[0], state_v_first), final[1]


# The gain alone, as computed for unit-norm keys.
_iso_gain_params = Params(
    use_initial_state=(True, False), output_final_state=(True, False), info_scale=(None, 4.0), varlen=(False, True),
    split_seed=Seed(),
)
_iso_gain_inputs = [
    Tensor("g", QK, map="log_sigmoid"),
    Tensor("omega", _BTH, values="positive"),
    Tensor("r", _BTH, values="positive"),
    Tensor("c0", ("B", "H"), dtype=torch.float32, values="positive"),
]


def iso_kdn_gain_kernel(g, omega, r, c0, use_initial_state, output_final_state, info_scale, varlen, split_seed):
    (g, omega, r), cu_seqlens = _varlen((g, omega, r), varlen, split_seed)
    beta, ct = iso_kdn_gain(
        g, omega, r,
        initial_state=c0 if use_initial_state else None,
        output_final_state=output_final_state,
        info_scale=info_scale,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(beta, ct)


@_exact
def iso_kdn_gain_ref(g, omega, r, c0, use_initial_state, output_final_state, info_scale, varlen, split_seed):
    def step(g, omega, r, c):
        k = torch.full_like(g, g.shape[-1] ** -0.5)
        return naive_iso_kdn_gain(
            k, g, omega, r, initial_state=c, output_final_state=output_final_state, info_scale=info_scale
        )

    beta, ct = _naive(step, (g, omega, r), c0 if use_initial_state else None, varlen, split_seed)
    return _outputs(beta, ct)


# GKA: a ridge-regression readout, x_t = (H_t + lamb I)^-1 q_t with
# lamb = ridge_ratio * ||H_t||_F, over decayed key and key-value states.
# The kernels solve with num_iter Chebyshev iterations: their outputs are
# compared with the naive reference that runs the same iterations, and
# their gradients (the exact gradients of the ridge solution) with the
# naive reference that solves exactly.
_gka_space = dict(
    gates=("both", "same", "g", "none"),
    use_alpha=(True, False),
    scale=(None, 0.5),
    ridge_ratio=(0.02, 0.1),
    num_iter=(30, 8),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_gka_params = Params(**_gka_space)
_gka_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", VAL),
    Tensor("g", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("gk", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("alpha", _BTH, map="sigmoid"),
    Tensor("hkk0", ("B", "H", "K", "K"), dtype=torch.float32),
    Tensor("hkv0", STATE, dtype=torch.float32),
]


def _gka_atol_scale(q, k, v, g, gk, alpha, hkk0, hkv0, gates, use_alpha, scale, ridge_ratio, num_iter,
                    use_initial_state, output_final_state, varlen, split_seed, **_):
    """How far rounding can move the outputs: scale * |q_mix_t| . |h_kv_t| for o.

    When H_t is far from full rank (fewer tokens than K), the ridge solution
    x_t is dominated by its component outside the span of the keys, 1 /
    ridge_ratio times larger than q_t, which h_kv_t then nearly cancels. The
    output keeps only the rounding of that large component: in half
    precision, much more than the rounding of the output itself.
    """
    hkk0 = hkk0 @ hkk0.transpose(-1, -2) / hkk0.shape[-1]

    def step(q, k, v, g, gk, alpha, state):
        g, gk = _gka_gates(g, gk, gates)
        B, T, H, K = q.shape
        h_kk, h_kv = state if state is not None else (q.new_zeros(B, H, K, K), q.new_zeros(B, H, K, v.shape[-1]))
        bound = []
        for t in range(T):
            if gk is not None:
                h_kk = h_kk * gk[:, t].exp()[..., None, None]
            if g is not None:
                h_kv = h_kv * g[:, t].exp()[..., None, None]
            h_kk = h_kk + k[:, t, ..., :, None] * k[:, t, ..., None, :]
            h_kv = h_kv + k[:, t, ..., :, None] * v[:, t, ..., None, :]
            lamb = ridge_ratio * torch.linalg.matrix_norm(h_kk)
            # pinv: with all-zero keys the system is 0 x = q.
            x = (torch.linalg.pinv(h_kk + lamb[..., None, None] * torch.eye(K, dtype=q.dtype)) @ q[:, t, ..., None])[..., 0]
            if use_alpha:
                x = q[:, t] + alpha[:, t, :, None] * (x - q[:, t])
            bound.append(torch.einsum("bhk,bhkv->bhv", x.abs(), h_kv.abs()))
        return (K ** -0.5 if scale is None else scale) * torch.stack(bound, 1), (h_kk, h_kv)

    bound, (h_kk, h_kv) = _naive(step, (q, k, v, g, gk, alpha), (hkk0, hkv0) if use_initial_state else None, varlen, split_seed)
    # Like atol_scale="output", one scale per output: the largest such bound.
    return [float(bound.max()), float(h_kk.abs().max()), float(h_kv.abs().max())]


def _gka_gates(g, gk, gates):
    return {"both": (g, gk), "same": (g, g), "g": (g, None), "none": (None, None)}[gates]


def _gka(fn, q, k, v, g, gk, alpha, hkk0, hkv0, gates, use_alpha, scale, ridge_ratio, num_iter, use_initial_state,
         output_final_state, varlen, split_seed):
    (q, k, v, g, gk, alpha), cu_seqlens = _varlen((q, k, v, g, gk, alpha), varlen, split_seed)
    g, gk = _gka_gates(g, gk, gates)
    # h_kk must stay symmetric positive semi-definite.
    hkk0 = hkk0 @ hkk0.transpose(-1, -2) / hkk0.shape[-1]
    o, final = fn(
        q, k, v, g=g, gk=gk,
        alpha=alpha if use_alpha else None,
        scale=scale,
        ridge_ratio=ridge_ratio,
        num_iter=num_iter,
        initial_state=(hkk0, hkv0) if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, tuple(final) if output_final_state else None)


def gka_chunk(*args, **settings):
    return _gka(chunk_gka, *args, **settings)


def gka_fused_recurrent(*args, **settings):
    return _gka(fused_recurrent_gka, *args, **settings)


@_exact
def gka_ref(q, k, v, g, gk, alpha, hkk0, hkv0, gates, use_alpha, scale, ridge_ratio, num_iter, use_initial_state,
            output_final_state, varlen, split_seed):
    exact = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, g, gk, alpha, hkk0, hkv0))
    hkk0 = hkk0 @ hkk0.transpose(-1, -2) / hkk0.shape[-1]

    def step(q, k, v, g, gk, alpha, state):
        g, gk = _gka_gates(g, gk, gates)
        common = dict(
            g=g, gk=gk, alpha=alpha if use_alpha else None, scale=scale, ridge_ratio=ridge_ratio,
            initial_state=state, output_final_state=output_final_state,
        )
        if exact:
            return naive_recurrent_gka(q, k, v, **common)
        return naive_recurrent_gka_chebyshev(q, k, v, num_iter=num_iter, **common)

    o, final = _naive(step, (q, k, v, g, gk, alpha), (hkk0, hkv0) if use_initial_state else None, varlen, split_seed)
    return _outputs(o, final)


# MesaNet: the readout solves (H_kk + diag(lamb)) x = q_t by conjugate
# gradient. CG converges in K steps in exact arithmetic; in float32 it can
# take more, so the kernel runs 2 K iterations and is compared with the
# exact solve. Keys and values share the head dim K. lamb is kept in
# [0.25, 1] as in fla's tests.
MESA_DIMS = {"B": BATCH, "T": TIME, "H": HEADS, "K": KEY}
# CG in float32 with K iterations: fla's tests allow 0.7% of the output's norm.
MESA_TOLERANCES = {torch.float32: (5e-3, 5e-3), torch.float16: (3e-2, 3e-2), torch.bfloat16: (8e-2, 6e-2)}
# The backward solves with CG too.
# "peaked" keys without in-kernel normalization make the system too badly
# conditioned for a fixed number of float32 CG steps (unconverged or non-finite).
MESA_VALUES = ("normal", "small", "zeros", "ties")
MESA_GRAD_TOLERANCES = {**SEQ_GRAD_TOLERANCES, torch.float32: (5e-3, 5e-3)}
_mesa_params = Params(
    use_initial_state=(True, False),
    output_final_state=(True, False),
    use_qk_l2norm_in_kernel=(False, True),
    varlen=(False, True),
    split_seed=Seed(),
)
_mesa_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", QK),
    Tensor("g", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("beta", _BTH, dtype=torch.float32, map="sigmoid"),
    Tensor("lamb", ("H", "K"), dtype=torch.float32, map="sigmoid"),
    Tensor("hkk0", ("B", "H", "K", "K"), dtype=torch.float32),
    Tensor("hkv0", ("B", "H", "K", "K"), dtype=torch.float32),
]


def _mesa_state(hkk0, hkv0):
    # h_kk is a decayed sum of k k^T: symmetric positive semi-definite.
    return hkk0 @ hkk0.transpose(-1, -2) / hkk0.shape[-1], hkv0


def mesa_net_chunk(q, k, v, g, beta, lamb, hkk0, hkv0, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed):
    (q, k, v, g, beta), cu_seqlens = _varlen((q, k, v, g, beta), varlen, split_seed)
    hkk0, hkv0 = _mesa_state(hkk0, hkv0)
    o, hkk, hkv = chunk_mesa_net(
        q, k, v, g, beta, 0.25 + 0.75 * lamb,
        h_kk_init=hkk0 if use_initial_state else None,
        h_kv_init=hkv0 if use_initial_state else None,
        output_final_state=output_final_state,
        max_CG_iteration=2 * q.shape[-1],
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
    return (o, hkk, hkv) if output_final_state else o


@_exact
def mesa_net_ref(q, k, v, g, beta, lamb, hkk0, hkv0, use_initial_state, output_final_state, use_qk_l2norm_in_kernel, varlen, split_seed):
    if use_qk_l2norm_in_kernel:
        q, k = _l2(q), _l2(k)
    hkk0, hkv0 = _mesa_state(hkk0, hkv0)

    def step(q, k, v, g, beta, state):
        hkk, hkv = state if state is not None else (None, None)
        o, hkk, hkv = naive_mesa_net_exact(*_f32(q, k, v, g, 0.25 + 0.75 * lamb, beta), *_f32(hkk, hkv))
        return o, (hkk, hkv)

    o, (hkk, hkv) = _naive(step, (q, k, v, g, beta), (hkk0, hkv0) if use_initial_state else None, varlen, split_seed)
    return (o, hkk, hkv) if output_final_state else o


# One decoding step of MesaNet against the naive step, both with the same
# number of CG iterations.
MESA_STEP_DIMS = {"B": Dim(min=1, max=8, hints=(1, 4)), "H": HEADS, "K": KEY}
_mesa_step_params = Params(max_CG_iteration=(30, 1, 5))
_mesa_step_inputs = [
    Tensor("q", ("B", "H", "K")),
    Tensor("k", ("B", "H", "K"), map="unit_norm"),
    Tensor("v", ("B", "H", "K")),
    Tensor("g", ("B", "H"), dtype=torch.float32, map="log_sigmoid"),
    Tensor("lamb", ("H", "K"), dtype=torch.float32, map="sigmoid"),
    Tensor("beta", ("B", "H"), dtype=torch.float32, map="sigmoid"),
    Tensor("hkk0", ("B", "H", "K", "K"), dtype=torch.float32),
    Tensor("hkv0", ("B", "H", "K", "K"), dtype=torch.float32),
]


def mesa_net_decoding(q, k, v, g, lamb, beta, hkk0, hkv0, max_CG_iteration):
    hkk0, hkv0 = _mesa_state(hkk0, hkv0)
    return tuple(mesa_net_decoding_one_step(q, k, v, g, 0.25 + 0.75 * lamb, beta, hkk0, hkv0, max_CG_iteration))


@_exact
def mesa_net_decoding_ref(q, k, v, g, lamb, beta, hkk0, hkv0, max_CG_iteration):
    hkk0, hkv0 = _mesa_state(hkk0, hkv0)
    return naive_mesa_net_decoding_one_step(
        *_f32(q, k, v, g, 0.25 + 0.75 * lamb, beta, hkk0, hkv0), max_CG_iteration=max_CG_iteration
    )


# PaTH attention: softmax attention whose keys are transformed by the
# Householder products (I - beta_t w_t w_t^T) between key and query, with
# optional forgetting gates and grouped queries. Head dims must be 16, 32,
# 64 or 128; w, beta and g are float32. beta is kept in (0, 2).
PATH_DIMS = {
    **GQA_DIMS,
    "K": Dim(choices=(16, 32, 64)),
    "V": Dim(choices=(16, 32, 64)),
}
_path_params = Params(use_gate=(True, False), scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_path_inputs = [
    Tensor("q", ("B", "T", "H", "G", "K")),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("w", QK, dtype=torch.float32, map="unit_norm"),
    Tensor("beta", _BTH, dtype=torch.float32, map="sigmoid"),
    Tensor("g", _BTHG, dtype=torch.float32, map="log_sigmoid"),
]


def path_attn_parallel(q, k, v, w, beta, g, use_gate, scale, varlen, split_seed):
    q, g = _heads(q, g)
    (q, k, v, w, beta, g), cu_seqlens = _varlen((q, k, v, w, beta, g), varlen, split_seed)
    o, _ = parallel_path_attn(
        q, k, v, w, 2 * beta, g if use_gate else None,
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        cu_seqlens=cu_seqlens,
    )
    return o


@_exact
def path_attn_ref(q, k, v, w, beta, g, use_gate, scale, varlen, split_seed):
    q, g = _heads(q, g)

    def step(q, k, v, w, beta, g, h):
        return naive_path_attn(
            q, k, v, w, 2 * beta, g if use_gate else torch.zeros_like(g),
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
        ), None

    return _naive(step, (q, k, v, w, beta, g), None, varlen, split_seed)[0]


# Parallax: softmax attention with a first-order correction from secondary
# queries r. Half precision only; q, k, v share the head dim.
PARALLAX_DIMS = {k: v for k, v in GQA_DIMS.items() if k != "V"}
_parallax_params = Params(window_size=(None, 1, 7, 64), scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_parallax_inputs = [
    Tensor("q", ("B", "T", "H", "G", "K")),
    Tensor("r", ("B", "T", "H", "G", "K")),
    Tensor("k", QK),
    Tensor("v", QK),
]


def parallax_parallel(q, r, k, v, window_size, scale, varlen, split_seed):
    q, r = _heads(q, r)
    (q, r, k, v), cu_seqlens = _varlen((q, r, k, v), varlen, split_seed)
    return parallel_parallax(q, r, k, v, scale=scale, window_size=window_size, cu_seqlens=cu_seqlens)


@_exact
def parallax_ref(q, r, k, v, window_size, scale, varlen, split_seed):
    q, r = _heads(q, r)

    def step(q, r, k, v, h):
        return naive_parallax(q, r, k, v, scale=scale, window_size=window_size), None

    return _naive(step, (q, r, k, v), None, varlen, split_seed)[0]


# NSA selected-block attention, with the blocks given explicitly: the top-k
# selection from compressed scores is left out, since near-ties would make
# the chosen blocks differ, and so is the sliding-window branch, which both
# fla's kernel and its naive reference hand to flash-attn. NSA needs HQ / H
# to be a power of 2 of at least 16.
NSA_DIMS = {
    "B": BATCH,
    "T": Dim(min=1, max=160, hints=(16, 32, 64, 128)),
    "H": Dim(min=1, max=2, hints=(1,)),
    "G": Dim(choices=(16, 32)),
    "K": Dim(min=1, max=64, hints=(16, 32, 64)),
    "V": Dim(min=1, max=64, hints=(16, 32, 64)),
}
_nsa_params = Params(
    block_size=(16, 32, 64),
    block_count=(1, 2, 4),
    scale=(None, 0.5),
    varlen=(False, True),
    split_seed=Seed(),
    block_seed=Seed(),
)
_nsa_inputs = [
    Tensor("q", ("B", "T", "H", "G", "K")),
    Tensor("k", QK),
    Tensor("v", VAL),
]


def _nsa_blocks(q, block_size, block_count, varlen, split_seed, block_seed):
    """[1 or B, T, H, S] indices of up to S distinct past blocks per query (-1 pads), sorted."""
    B, T, H = q.shape[:3]
    bounds = _seq_bounds(B, T, split_seed) if varlen else None
    rng = torch.Generator().manual_seed(block_seed)
    rows = 1 if varlen else B
    length = B * T if varlen else T
    idx = torch.full((rows, length, H, block_count), -1, dtype=torch.long)
    for b in range(rows):
        for i in range(length):
            # Position within its own sequence.
            t = i if bounds is None else i - max(x for x in bounds if x <= i)
            for h in range(H):
                pick = torch.randperm(t // block_size + 1, generator=rng)[:block_count]
                idx[b, i, h, : len(pick)] = pick
    return idx.sort(-1)[0].to(q.device)


def _nsa(fn, q, k, v, block_size, block_count, scale, varlen, split_seed, block_seed):
    blocks = _nsa_blocks(k, block_size, block_count, varlen, split_seed, block_seed)
    (q,) = _heads(q)
    (q, k, v), cu_seqlens = _varlen((q, k, v), varlen, split_seed)
    return fn(
        q, k, v,
        block_indices=blocks,
        block_counts=block_count,
        block_size=block_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )


def nsa_parallel(q, k, v, **settings):
    return _nsa(parallel_nsa, q, k, v, **settings)


@_exact
def nsa_ref(q, k, v, **settings):
    return _nsa(naive_nsa, q, k, v, **settings)


# Wall attention: logits q_i . k_j with a per-channel decay exp(P_i - P_j),
# P = cumsum(g); grouped queries, optional scalar gate, sliding window and
# attention sink.
_wall_params = Params(
    use_g_scalar=(False, True),
    use_sink_bias=(False, True),
    window_size=(None, 1, 7, 64),
    scale=(None, 0.5),
    varlen=(False, True),
    split_seed=Seed(),
)
_wall_inputs = [
    Tensor("q", ("B", "T", "H", "G", "K")),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("g", ("B", "T", "H", "G", "K"), dtype=torch.float32, map="log_sigmoid"),
    Tensor("g_scalar", _BTHG, dtype=torch.float32, map="log_sigmoid"),
    Tensor("sink_bias", ("H", "G"), dtype=torch.float32),
]


def wall_attn_parallel(q, k, v, g, g_scalar, sink_bias, use_g_scalar, use_sink_bias, window_size, scale, varlen, split_seed):
    q, g, g_scalar = _heads(q, g, g_scalar)
    (q, k, v, g, g_scalar), cu_seqlens = _varlen((q, k, v, g, g_scalar), varlen, split_seed)
    return parallel_wall_attn(
        q, k, v, g,
        g_scalar=g_scalar if use_g_scalar else None,
        sink_bias=sink_bias.flatten() if use_sink_bias else None,
        scale=q.shape[-1] ** -0.5 if scale is None else scale,
        window_size=window_size,
        cu_seqlens=cu_seqlens,
    )


@_exact
def wall_attn_ref(q, k, v, g, g_scalar, sink_bias, use_g_scalar, use_sink_bias, window_size, scale, varlen, split_seed):
    q, g, g_scalar = _heads(q, g, g_scalar)
    (q, k, v, g, g_scalar), cu_seqlens = _varlen((q, k, v, g, g_scalar), varlen, split_seed)
    # The naive reference computes in float32 and cannot mix in another dtype.
    q, k, v, g, g_scalar, sink_bias = _f32(q, k, v, g, g_scalar, sink_bias)
    # It takes prefix sums of g with fla's Triton cumsum, which has no
    # autograd; a PyTorch cumsum gives the reference gradients for g.
    with unittest.mock.patch.object(wall_attn_naive, "chunk_global_cumsum", _global_cumsum):
        return naive_wall_attn(
            q, k, v, g,
            g_scalar=g_scalar if use_g_scalar else None,
            sink_bias=sink_bias.flatten() if use_sink_bias else None,
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            window_size=window_size,
            cu_seqlens=cu_seqlens,
        )


def _global_cumsum(x, cu_seqlens=None, scale=1.0):
    """Prefix sums over time ([B, T, ...]), restarting at each cu_seqlens boundary."""
    if cu_seqlens is None:
        return x.cumsum(1) * scale
    bounds = cu_seqlens.tolist()
    return torch.cat([x[:, a:b].cumsum(1) for a, b in zip(bounds[:-1], bounds[1:])], 1) * scale


# AttnRes: a softmax over L residual sources of rms_norm(source) . query,
# mixing the sources; optionally RMS-normalized again.
ATTNRES_DIMS = {
    "L": Dim(min=1, max=12, hints=(2, 4, 8)),
    "N": Dim(min=1, max=64, hints=(1, 16, 32)),
    "D": Dim(min=1, max=1024, hints=(64, 128, 256, 512)),
}
_attnres_params = Params(
    use_output_norm=(False, True),
    rms_eps=(1e-6, 1e-5),
    scale=(1.0, 0.125),
    return_weights=(False, True),
    checkpoint_level=(1, 0),
)
_attnres_inputs = [
    Tensor("query", ("D",)),
    Tensor("residuals", ("L", "N", "D")),
    Tensor("rms_weight", ("D",)),
    Tensor("output_rms_weight", ("D",)),
]


def attnres_fused(query, residuals, rms_weight, output_rms_weight, use_output_norm, rms_eps, scale, return_weights, checkpoint_level):
    return fused_attnres(
        query, list(residuals.unbind(0)), rms_weight,
        output_rms_weight=output_rms_weight if use_output_norm else None,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=return_weights,
        checkpoint_level=checkpoint_level,
    )


@_exact
def attnres_ref(query, residuals, rms_weight, output_rms_weight, use_output_norm, rms_eps, scale, return_weights, checkpoint_level):
    return naive_attnres(
        query, list(residuals.unbind(0)), rms_weight,
        output_rms_weight=output_rms_weight if use_output_norm else None,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=return_weights,
    )


# Hyper-connections: N residual streams read out with weights `pre` and
# updated with a mixing matrix and the branch output weighted by `post`.
HC_DIMS = {
    "M": Dim(min=1, max=64, hints=(1, 16, 32)),
    "N": Dim(min=1, max=8, hints=(1, 4, 8)),
    "D": Dim(min=1, max=2048, hints=(64, 128, 256, 512, 1024)),
}
_hc_post_params = Params(use_mixing=(True, False))


def hc_pre_fused(x, pre):
    return fused_hc_pre(x, pre)


@_exact
def hc_pre_ref(x, pre):
    return naive_hc_pre(x, pre)


def hc_pre_scale(x, pre):
    # Rounding grows with sum_n |pre_n x_nd|, not with |out|.
    return torch.einsum("mnd,mn->md", x.abs(), pre.abs())


def hc_post_fused(x, branch, post, mixing, use_mixing):
    return fused_hc_post(x, branch, post, mixing if use_mixing else None)


@_exact
def hc_post_ref(x, branch, post, mixing, use_mixing):
    return naive_hc_post(x, branch, post, mixing if use_mixing else None)


def hc_post_scale(x, branch, post, mixing, use_mixing):
    mixed = torch.einsum("mnk,mkd->mnd", mixing.abs(), x.abs()) if use_mixing else x.abs()
    return mixed + post.abs()[..., None] * branch.abs()[:, None, :]


# Log-linear attention: a Fenwick-tree hierarchy of L levels of decayed
# states, mixed per token with level_scales. Queries and keys have H heads,
# values H * G (grouped values). L must cover ceil(log2(T)) + 1 levels, and
# the kernel takes key dims that are multiples of 64 and power-of-two value dims.
LOG_LINEAR_DIMS = {
    **GQA_DIMS,
    "K": Dim(choices=(64,)),
    "V": Dim(choices=(16, 32, 64)),
    "L": Dim(choices=(9, 10, 12)),
}
_log_linear_params = Params(scale=(1.0, None, 0.5), varlen=(False, True), split_seed=Seed())
_log_linear_inputs = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", ("B", "T", "H", "G", "V")),
    Tensor("g", _BTHG, dtype=torch.float32, map="log_sigmoid"),
    Tensor("level_scales", ("B", "T", "H", "G", "L")),
]


def log_linear_attn_chunk(q, k, v, g, level_scales, scale, varlen, split_seed):
    v, g, level_scales = _heads(v, g, level_scales)
    (q, k, v, g, level_scales), cu_seqlens = _varlen((q, k, v, g, level_scales), varlen, split_seed)
    return chunk_log_linear_attn(q, k, v, g, level_scales, cu_seqlens=cu_seqlens, scale=scale)[0]


@_exact
def log_linear_attn_ref(q, k, v, g, level_scales, scale, varlen, split_seed):
    v, g, level_scales = _heads(v, g, level_scales)

    def step(q, k, v, g, level_scales, h):
        return naive_log_linear_attn(q, k, v, g, level_scales, scale=scale), None

    return _naive(step, (q, k, v, g, level_scales), None, varlen, split_seed)[0]


# TTT-Linear: a linear model W, b per head trained online, one gradient
# step per mini-batch of chunk_size tokens on a layer-normalized
# reconstruction loss; keys and values share the head dim. Learning rates
# eta are kept small, as in fla's tests.
TTT_DIMS = {k: v for k, v in SEQ_DIMS.items() if k != "V"}
# "peaked" keys give inner-model values in the thousands, and the kernels
# store intermediates in the input dtype; that overflows float16 (NaN output)
# while the reference stays finite. bfloat16 and float32 pass. "constant"
# inputs make the eta gradient cancel exactly, which float16 cannot resolve.
TTT_VALUES = ("normal", "small", "zeros", "ties")
_ttt_params = Params(
    chunk_size=(16, 32, 64),
    scale=(None, 0.5),
    eps=(1e-6, 1e-5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_ttt_inputs = [
    Tensor("q", QK),
    Tensor("k", QK, map="unit_norm"),
    Tensor("v", QK),
    Tensor("w", ("H", "K")),
    Tensor("b", ("H", "K")),
    Tensor("eta", ("B", "T", "H"), map="sigmoid"),
    Tensor("h0", ("B", "H", "K", "K"), dtype=torch.float32),
    Tensor("hb0", ("B", "H", "K"), dtype=torch.float32),
]


def _ttt(fn, q, k, v, w, b, eta, h0, hb0, chunk_size, scale, eps, use_initial_state, output_final_state, varlen, split_seed):
    (q, k, v, eta), cu_seqlens = _varlen((q, k, v, eta), varlen, split_seed)
    o, ht, hbt = fn(
        q, k, v, w, b, 0.01 * eta.unsqueeze(-1),
        scale=scale,
        eps=eps,
        chunk_size=chunk_size,
        initial_state=h0 if use_initial_state else None,
        initial_state_bias=hb0.unsqueeze(2) if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return (o, ht, hbt) if output_final_state else o


def ttt_linear_chunk(*args, **settings):
    return _ttt(chunk_ttt_linear, *args, **settings)


def ttt_linear_fused_chunk(*args, **settings):
    return _ttt(fused_chunk_ttt_linear, *args, **settings)


@_exact
def ttt_linear_ref(q, k, v, w, b, eta, h0, hb0, chunk_size, scale, eps, use_initial_state, output_final_state, varlen, split_seed):
    def step(q, k, v, eta, state):
        h, hb = state if state is not None else (None, None)
        o, ht, hbt = chunk_ttt_linear_ref(
            *_f32(q, k, v), w, b, 0.01 * eta.unsqueeze(-1).float(),
            scale=scale,
            eps=eps,
            mini_batch_size=chunk_size,
            initial_state=None if h is None else h.float(),
            initial_state_bias=None if hb is None else hb.float().unsqueeze(2),
            output_final_state=True,
        )
        return o, (ht, hbt)

    o, (ht, hbt) = _naive(step, (q, k, v, eta), (h0, hb0) if use_initial_state else None, varlen, split_seed)
    return (o, ht, hbt) if output_final_state else o


# sLSTM: four gate pre-activations x [B, T, 4, H, D] plus a head-wise
# recurrent matrix [H, 4, D, D], scaled by about D ** -0.5 as in fla's tests (a
# larger recurrent gain makes the recurrence chaotic, so any rounding
# difference grows); states (h, c, n, m) with n > 0. The final state and m0
# take no gradient: they are compared as values.
SLSTM_DIMS = {"B": BATCH, "T": TIME, "H": HEADS, "D": Dim(min=1, max=64, hints=(16, 32, 64))}
_slstm_params = Params(use_initial_state=(True, False), output_final_state=(True, False), varlen=(False, True), split_seed=Seed())
_slstm_inputs = [
    Tensor("x", ("B", "T", "F", "H", "D")),
    Tensor("recurrent_weight", ("H", "F", "D", "D")),
    Tensor("h0", ("B", "H", "D"), dtype=torch.float32),
    Tensor("c0", ("B", "H", "D"), dtype=torch.float32),
    Tensor("n0", ("B", "H", "D"), dtype=torch.float32, values="positive"),
    Tensor("m0", ("B", "H", "D"), dtype=torch.float32),
]
SLSTM_DIMS["F"] = Dim(choices=(4,))


def _slstm_weight(recurrent_weight):
    # A power-of-two scale is exact in every dtype, so the kernel and the
    # reference see the same weights (the recurrence amplifies any rounding).
    D = recurrent_weight.shape[-1]
    return recurrent_weight * 2.0 ** -round(math.log2(D) / 2)


def slstm_fused_recurrent(x, recurrent_weight, h0, c0, n0, m0, use_initial_state, output_final_state, varlen, split_seed):
    (x,), cu_seqlens = _varlen((x,), varlen, split_seed)
    y, final = fused_recurrent_slstm(
        x, _slstm_weight(recurrent_weight),
        initial_state=(h0, c0, n0, m0) if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(y, tuple(s.detach() for s in final) if output_final_state else None)


@_exact
def slstm_ref(x, recurrent_weight, h0, c0, n0, m0, use_initial_state, output_final_state, varlen, split_seed):
    def step(x, state):
        return naive_recurrent_slstm(
            x, _slstm_weight(recurrent_weight), initial_state=state, output_final_state=output_final_state
        )

    y, final = _naive(step, (x,), (h0, c0, n0, m0) if use_initial_state else None, varlen, split_seed)
    return _outputs(y, tuple(s.detach() for s in final) if output_final_state else None)


# DPLR / IPLR delta rules (RWKV-7's recurrence): S_t = (Diag(exp(gk_t)) +
# b_t a_t^T) S_{t-1} + k_t v_t^T, here with RWKV-7's a = -kk and
# b = kk * c for a unit-norm kk and c in (0, 1), which keeps S bounded.
# IPLR has no decay.
_plr_space = dict(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_plr_params = Params(**_plr_space)
_plr_recurrent_params = Params(reverse=(False, True), **_plr_space)
_plr_inputs = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("kk", QK, map="unit_norm"),
    Tensor("c", QK, map="sigmoid"),
    Tensor("gk", QK, dtype=torch.float32, map="log_sigmoid"),
    Tensor("h0", STATE, dtype=torch.float32),
]


def _plr(fn, q, k, v, kk, c, gk, h0, scale, use_initial_state, output_final_state, varlen, split_seed, decay=True, **more):
    (q, k, v, kk, c, gk), cu_seqlens = _varlen((q, k, v, kk, c, gk), varlen, split_seed)
    gates = dict(gk=gk) if decay else {}
    o, ht = fn(
        q, k, v, -kk, kk * c, **gates,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        **more,
    )
    return _outputs(o, ht)


def dplr_delta_rule_chunk(*args, **settings):
    return _plr(chunk_dplr_delta_rule, *args, **settings)


def dplr_delta_rule_fused_recurrent(*args, **settings):
    return _plr(fused_recurrent_dplr_delta_rule, *args, **settings)


def iplr_delta_rule_chunk(*args, **settings):
    return _plr(chunk_iplr_delta_rule, *args, decay=False, **settings)


def iplr_delta_rule_fused_recurrent(*args, **settings):
    return _plr(fused_recurrent_iplr_delta_rule, *args, decay=False, **settings)


@_exact
def _plr_ref(q, k, v, kk, c, gk, h0, scale, use_initial_state, output_final_state, varlen, split_seed, reverse=False, decay=True):
    a, b = -kk, kk * c

    def step(q, k, v, a, b, gk, h):
        # The naive recurrences take [B, H, T, ...] and scale q by K ** -0.5.
        args = [t.transpose(1, 2) for t in _f32(q, k, v, a, b, gk)]
        h = None if h is None else h.float()
        if decay:
            o, ht = dplr_recurrence(*args, initial_state=h, output_final_state=output_final_state)
        else:
            o, ht = iplr_recurrence(*args[:5], initial_state=h, output_final_state=output_final_state)
        o = o.transpose(1, 2)
        return (o if scale is None else o * (scale * q.shape[-1] ** 0.5)), ht

    o, ht = _naive(step, (q, k, v, a, b, gk), h0 if use_initial_state else None, varlen, split_seed, reverse)
    return _outputs(o, ht)


def dplr_delta_rule_ref(*args, **settings):
    return _plr_ref(*args, **settings)


def iplr_delta_rule_ref(*args, **settings):
    return _plr_ref(*args, decay=False, **settings)


# RWKV-7's fused recurrence takes kk and the in-context learning rate c and
# forms a = -kk, b = kk * c itself; scale is 1 unless given.
_rwkv7_params = Params(scale=(1.0, 0.5), **{k: v for k, v in _plr_space.items() if k != "scale"})


def rwkv7_fused_mul_recurrent(q, k, v, kk, c, gk, h0, scale, use_initial_state, output_final_state, varlen, split_seed):
    (q, k, v, kk, c, gk), cu_seqlens = _varlen((q, k, v, kk, c, gk), varlen, split_seed)
    o, ht = fused_mul_recurrent_rwkv7(
        q, gk, k, v, kk, c,
        scale=scale,
        initial_state=h0 if use_initial_state else None,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    return _outputs(o, ht)


# RWKV-7 output correction and gate: (o + (r . k . r_k) v) * g.
_goc_inputs = [
    Tensor("o", ("B", "T", "H", "V")),
    Tensor("r", QK),
    Tensor("k", QK),
    Tensor("r_k", ("H", "K")),
    Tensor("v", VAL),
    Tensor("g", ("B", "T", "H", "V")),
]


def rwkv7_gate_output_correction(o, r, k, r_k, v, g):
    return gate_output_correction(o.flatten(2), r, k, r_k, v, g.flatten(2))


@_exact
def rwkv7_gate_output_correction_ref(o, r, k, r_k, v, g):
    return naive_gate_output_correction(o.flatten(2), r, k, r_k, v, g.flatten(2))


# CyclicFlowAttention: M memory slots written along a rotating phase lambda;
# the readout is a softmax through an [M - 1, M - 1] readout table near the
# identity. q and k are RMS-normalized with weights near 1. The CyFA kernels
# require CUDA tensors.
CYFA_DIMS = {**SEQ_DIMS, "M": Dim(choices=(64, 128))}
CYFA_INPUTS = [
    Tensor("q", QK),
    Tensor("k", QK),
    Tensor("v", VAL),
    Tensor("g", _BTH, dtype=torch.float32, map="log_sigmoid"),
    Tensor("delta", _BTH, dtype=torch.float32, map="sigmoid"),
    Tensor("beta", _BTH, dtype=torch.float32, map="sigmoid"),
    Tensor("readout", ("H", "M", "M"), dtype=torch.float32),
    Tensor("q_norm_weight", ("K",), dtype=torch.float32),
    Tensor("k_norm_weight", ("K",), dtype=torch.float32),
    Tensor("hk0", ("B", "H", "K", "M"), dtype=torch.float32),
    Tensor("hv0", ("B", "H", "M", "V"), dtype=torch.float32),
    Tensor("lambda0", ("B", "H"), dtype=torch.float32, values="positive"),
]
_cyfa_params = Params(
    scale=(None, 0.5),
    use_initial_state=(True, False),
    output_final_state=(True, False),
    varlen=(False, True),
    split_seed=Seed(),
)
_cyfa_chunk_params = Params(checkpoint_level=(0, 1), **_cyfa_params.space)


def _cyfa_args(g, readout, q_norm_weight, k_norm_weight, hk0, hv0, lambda0, use_initial_state):
    readout = readout[:, 1:, 1:]  # the table is [M - 1, M - 1]
    M1 = readout.shape[-1]
    return dict(
        g=0.1 * g,
        readout=torch.eye(M1, dtype=readout.dtype, device=readout.device) + 0.05 * readout,
        q_norm_weight=1 + 0.1 * q_norm_weight,
        k_norm_weight=1 + 0.1 * k_norm_weight,
        q_norm_eps=1e-6,
        k_norm_eps=1e-6,
        initial_state=(0.1 * hk0, 0.1 * hv0, 17 + lambda0) if use_initial_state else None,
    )


def _cyfa(fn, q, k, v, g, delta, beta, readout, q_norm_weight, k_norm_weight, hk0, hv0, lambda0, scale, use_initial_state,
          output_final_state, varlen, split_seed, **more):
    (q, k, v, g, delta, beta), cu_seqlens = _varlen((q, k, v, g, delta, beta), varlen, split_seed)
    args = _cyfa_args(g, readout, q_norm_weight, k_norm_weight, hk0, hv0, lambda0, use_initial_state)
    o, final = fn(
        q=q, k=k, v=v, delta=delta, beta=beta, scale=scale, output_final_state=output_final_state,
        cu_seqlens=cu_seqlens, **args, **more,
    )
    return _outputs(o, tuple(final) if output_final_state else None)


def cyfa_chunk(*args, **settings):
    return _cyfa(chunk_cyfa, *args, **settings)


def cyfa_fused_recurrent(*args, **settings):
    return _cyfa(fused_recurrent_cyfa, *args, **settings)


@_exact
def cyfa_ref(*args, checkpoint_level=0, **settings):
    # fla caches the Fourier basis of the readout. The kernels share that cache,
    # so the reference builds its own basis, in the dtype it computes in.
    uncached = cyfa_utils._readout_basis.__wrapped__
    with unittest.mock.patch.object(cyfa_utils, "_readout_basis", uncached):
        return _cyfa(naive_recurrent_cyfa, *args, **settings)


# l2norm and rms_norm also fuzz their backward ("-backward" targets). They go
# through fla's input guard and autotuner, which run on CPU since the
# interpreter shim answers driver queries. logsumexp_fwd is a forward-only
# helper (no autograd).

# --- fla.modules: activations, short convolution, gated norms, token shift, RoPE --
# The layers fla's models build around the sequence-mixing ops. Each is
# compared with its definition in float64 (RoPE with fla's own reference).
def unary_activation(x, op, temperature):
    if op == "logsigmoid":
        return fla_logsigmoid(x, temperature)
    return {"sigmoid": fla_sigmoid, "swish": fla_swish, "elu_p1": fla_elu_p1}[op](x)


def unary_activation_ref(x, op, temperature):
    if op == "logsigmoid":
        return F.logsigmoid(x) / temperature
    if op == "sigmoid":
        return torch.sigmoid(x)
    if op == "swish":
        return x * torch.sigmoid(x)
    return F.elu(x) + 1.0


def glu_activation(x, y, op, power):
    if op == "powglu":
        return fla_powglu(x, y, power)
    return {"swiglu": fla_swiglu, "sigmoidglu": fla_sigmoidglu}[op](x, y)


def glu_activation_ref(x, y, op, power):
    if op == "swiglu":
        return x * torch.sigmoid(x) * y
    if op == "sigmoidglu":
        return torch.sigmoid(x) * y
    # PowGLU: x ** (power / (sqrt(x) + 1)) * sigmoid(x) for x > 0, swish below.
    xp = torch.where(x > 0, x, torch.ones_like(x))
    gate = torch.where(x > 0, xp ** (power / (xp.sqrt() + 1)), x) * torch.sigmoid(x)
    return gate * y


# Depthwise causal convolution: y_t = act(sum_k w[:, k] x_{t-W+1+k} + b) + r_t.
# initial_state [B, D, W] holds the W inputs before t = 0 (the oldest unused).
def causal_conv1d(x, weight, bias, residual, init, use_bias, use_residual, use_init, final_state, activation):
    y, state = fla_causal_conv1d(
        x,
        weight,
        bias if use_bias else None,
        residual if use_residual else None,
        initial_state=init if use_init else None,
        output_final_state=final_state,
        activation=activation,
    )
    return (y, state) if final_state else y


def causal_conv1d_ref(x, weight, bias, residual, init, use_bias, use_residual, use_init, final_state, activation):
    B, T, D = x.shape
    W = weight.shape[1]
    before = init.transpose(1, 2) if use_init else x.new_zeros(B, W, D)
    xp = torch.cat([before, x], dim=1)
    y = sum(weight[:, k] * xp[:, 1 + k:1 + k + T] for k in range(W))
    if use_bias:
        y = y + bias
    if activation == "swish":
        y = y * torch.sigmoid(y)
    if use_residual:
        y = y + residual
    if not final_state:
        return y
    return y, xp[:, -W:].transpose(1, 2)


CONV_DIMS = {
    "B": Dim(min=1, max=3, hints=(1, 2)),
    "T": Dim(min=1, max=200, hints=(1, 3, 16, 64, 65, 128)),
    "D": Dim(min=1, max=300, hints=(16, 64, 128, 256)),
    "W": Dim(min=2, max=4, hints=(2, 3, 4)),
}
_conv_params = Params(
    use_bias=(False, True),
    use_residual=(False, True),
    use_init=(False, True),
    final_state=(False, True),
    activation=(None, "swish"),
)


def norm_gated(x, g, weight, bias, residual, rms, activation, use_bias, use_residual, prenorm, residual_in_fp32, eps):
    fn = fla_rms_norm_gated if rms else fla_layer_norm_gated
    out = fn(
        x, g, weight, bias if use_bias else None, activation=activation,
        residual=residual if use_residual else None, prenorm=prenorm, residual_in_fp32=residual_in_fp32, eps=eps,
    )
    return out


def norm_gated_ref(x, g, weight, bias, residual, rms, activation, use_bias, use_residual, prenorm, residual_in_fp32,
                   eps):
    s = x + residual if use_residual else x
    if rms:
        y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    else:
        y = (s - s.mean(-1, keepdim=True)) * torch.rsqrt(s.var(-1, unbiased=False, keepdim=True) + eps)
    y = y * weight
    if use_bias:
        y = y + bias
    y = y * (g * torch.sigmoid(g) if activation == "swish" else torch.sigmoid(g))
    return (y, s) if prenorm else y


_norm_gated_params = Params(
    rms=(True, False),
    activation=("swish", "sigmoid"),
    use_bias=(False, True),
    use_residual=(False, True),
    prenorm=(False, True),
    residual_in_fp32=(False, True),
    eps=(1e-6, 1e-5),
)


# Token shift: x_{t-1} - x_t, with x_{-1} from the cache (zeros without one).
def token_shift(x, cache, use_cache, output_cache):
    out = fla_token_shift(x, cache=cache if use_cache else None, output_cache=output_cache)
    return out


def token_shift_ref(x, cache, use_cache, output_cache):
    prev = cache[:, None] if use_cache else x.new_zeros(x.shape[0], 1, x.shape[2])
    y = torch.cat([prev, x[:, :-1]], dim=1) - x
    return (y, x[:, -1]) if output_cache else y


SHIFT_DIMS = {
    "B": Dim(min=1, max=3, hints=(1, 2)),
    "T": Dim(min=1, max=200, hints=(1, 2, 16, 64, 65)),
    "D": Dim(min=1, max=512, hints=(16, 64, 256, 512)),
}


# RoPE on the first 2 * R of D head dims (R <= D / 2; the wrapper caps it).
def _rope_tables(cos, sin, D):
    r = max(1, min(cos.shape[1], D // 2))
    return cos[:, :r].contiguous(), sin[:, :r].contiguous()


def rotary(x, cos, sin, interleaved):
    c, s = _rope_tables(cos, sin, x.shape[-1])
    return fla_rotary_embedding(x, c, s, interleaved=interleaved)


@_exact
def rotary_ref(x, cos, sin, interleaved):
    c, s = _rope_tables(cos, sin, x.shape[-1])
    return fla_rotary_embedding_ref(x, c, s, interleaved=interleaved)


ROPE_DIMS = {
    "B": Dim(min=1, max=2, hints=(1, 2)),
    "T": Dim(min=1, max=128, hints=(1, 16, 64, 128)),
    "H": Dim(min=1, max=4, hints=(1, 2, 4)),
    "D": Dim(min=2, max=256, hints=(16, 32, 64, 128, 256)),
    "R": Dim(min=1, max=128, hints=(8, 16, 32, 64, 128)),
}


# Sums of fp16 inputs (the residual add, the convolution taps) overflow on
# "large" and "mixed_scale" values, in PyTorch as well.
NO_OVERFLOW_VALUES = tuple(v for v in VALUE_DISTRIBUTIONS if v not in ("large", "mixed_scale"))


def _rope_magnitude(x, **_):
    # x0 * cos - x1 * sin cancels: allow half an ulp of max |x| per term.
    return max(1.0, float(x.abs().max()))

TARGETS = [
    Target("l2norm", l2_norm, l2_norm_ref, [Tensor("x", ROW_N)], DIMS, params=_l2_params, backward=True),
    Target(
        "rms_norm",
        rms_norm,
        rms_norm_ref,
        [Tensor("x", ROW_N), Tensor("weight", ("N",)), Tensor("bias", ("N",)), Tensor("residual", ROW_N)],
        DIMS,
        params=_rms_params,
        backward=True,
    ),
    # logsumexp_fwd computes and returns float32, so compare at float32
    # tolerance (with a low-precision `dtype`, the oracle allows that
    # dtype's rounding).
    Target(
        "logsumexp",
        logsumexp,
        logsumexp_ref,
        [Tensor("x", ROW_N)],
        DIMS,
        params=_lse_params,
        tolerances={torch.float16: (1e-4, 1e-4), torch.bfloat16: (1e-4, 1e-4)},
    ),
    _seq_target("gla-chunk", gla_chunk, gla_ref, _gla_inputs, _gla_params),
    _seq_target("gla-fused-recurrent", gla_fused_recurrent, gla_ref, _gla_inputs, _gla_recurrent_params),
    # g_gamma is a fixed decay: fla does not compute its gradient.
    _seq_target("simple-gla-chunk", simple_gla_chunk, simple_gla_ref, _sgla_inputs, _sgla_chunk_params, grad_inputs=_SGLA_GRADS, values=SGLA_VALUES),
    _seq_target(
        "simple-gla-fused-recurrent", simple_gla_fused_recurrent, simple_gla_ref, _sgla_inputs, _sgla_recurrent_params, grad_inputs=_SGLA_GRADS, values=SGLA_VALUES
    ),
    _seq_target(
        "simple-gla-fused-chunk", simple_gla_fused_chunk, simple_gla_ref, _sgla_inputs, _sgla_fused_chunk_params, grad_inputs=_SGLA_GRADS, values=SGLA_VALUES
    ),
    _seq_target(
        "simple-gla-parallel",
        simple_gla_parallel,
        simple_gla_parallel_ref,
        [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL), Tensor("g", ("B", "T", "H"), map="log_sigmoid")],
        _sgla_parallel_params,
    ),
    # chunk_delta_rule asserts that its inputs are not float32.
    _delta_target(
        "delta-rule-chunk", delta_rule_chunk, delta_rule_ref, _delta_inputs, _delta_params,
        dtypes=[torch.float16, torch.bfloat16],
    ),
    _delta_target("delta-rule-fused-recurrent", delta_rule_fused_recurrent, delta_rule_ref, _delta_inputs, _delta_params),
    _delta_target("gated-delta-rule-chunk", gated_delta_rule_chunk, gated_delta_rule_ref, _gdr_inputs, _gdr_params),
    # The fused-recurrent gated delta rule and KDA have no backward pass.
    _delta_target(
        "gated-delta-rule-fused-recurrent", gated_delta_rule_fused_recurrent, gated_delta_rule_ref, _gdr_inputs, _gdr_params,
        backward=False,
    ),
    _delta_target("kda-chunk", kda_chunk, kda_ref, _kda_inputs, _gdr_params),
    _delta_target("kda-fused-recurrent", kda_fused_recurrent, kda_ref, _kda_inputs, _gdr_params, backward=False),
    _seq_target("hgrn-chunk", hgrn_chunk, hgrn_ref, _hgrn_inputs, _hgrn_chunk_params, dims=HGRN_DIMS),
    _seq_target("hgrn-fused-recurrent", hgrn_fused_recurrent, hgrn_ref, _hgrn_inputs, _hgrn_recurrent_params, dims=HGRN_DIMS),
    _seq_target("rwkv6-chunk", rwkv6_chunk, rwkv6_ref, _rwkv6_inputs, _rwkv6_params),
    _seq_target(
        "rwkv6-fused-recurrent", rwkv6_fused_recurrent, rwkv6_fused_recurrent_ref, _rwkv6_inputs, _rwkv6_recurrent_params
    ),
    _seq_target("gsa-chunk", gsa_chunk, gsa_ref, _gsa_inputs, _gsa_chunk_params, dims=SLOT_DIMS, values=SLOT_VALUES),
    _seq_target(
        "gsa-fused-recurrent", gsa_fused_recurrent, gsa_ref, _gsa_inputs, _gsa_recurrent_params, dims=SLOT_DIMS, values=SLOT_VALUES
    ),
    _seq_target("abc-chunk", abc_chunk, abc_ref, _abc_inputs, _abc_params, dims=ABC_DIMS, values=SLOT_VALUES),
    _delta_target("comba-chunk", comba_chunk, comba_ref, _gdr_inputs, _comba_params),
    # The fused-recurrent Comba, GDN-2, triadic GDN and Oja rule 2 have no backward pass.
    _delta_target("comba-fused-recurrent", comba_fused_recurrent, comba_ref, _gdr_inputs, _comba_params, backward=False),
    _delta_target("gdn2-chunk", gdn2_chunk, gdn2_ref, _gdn2_inputs, _gdn2_params),
    _delta_target("gdn2-fused-recurrent", gdn2_fused_recurrent, gdn2_ref, _gdn2_inputs, _gdn2_params, backward=False),
    _delta_target("triadic-gdn-chunk", triadic_gdn_chunk, triadic_gdn_ref, _triadic_inputs, _triadic_params, dims=TRIADIC_DIMS),
    _delta_target(
        "triadic-gdn-fused-recurrent", triadic_gdn_fused_recurrent, triadic_gdn_ref, _triadic_inputs, _triadic_params,
        dims=TRIADIC_DIMS, backward=False,
    ),
    _delta_target("gated-oja-rule2-chunk", gated_oja_rule2_chunk, gated_oja_rule2_ref, _oja2_inputs, _oja2_params),
    _delta_target(
        "gated-oja-rule2-fused-recurrent", gated_oja_rule2_fused_recurrent, gated_oja_rule2_ref, _oja2_inputs, _oja2_params,
        backward=False,
    ),
    # "peaked" q and k (100x elements) give scores near 1e4 or more, a fully
    # saturated softmax that fp16 cannot follow (issue 116).
    _seq_target(
        "attn-parallel", attn_parallel, attn_parallel_ref, _attn_inputs, _attn_params,
        values=tuple(v for v in SEQ_VALUES if v != "peaked"), underflow_slack=_attn_underflow,
    ),
    _seq_target(
        "stickbreaking-attn-parallel", stickbreaking_attn_parallel, stickbreaking_attn_ref, _stickbreaking_inputs,
        _stickbreaking_params, underflow_slack=_attn_underflow,
    ),
    _seq_target("linear-attn-chunk", linear_attn_chunk, linear_attn_ref, _linear_inputs, _linear_params),
    _seq_target("linear-attn-fused-chunk", linear_attn_fused_chunk, linear_attn_ref, _linear_inputs, _linear_params),
    _seq_target(
        "linear-attn-fused-recurrent", linear_attn_fused_recurrent, linear_attn_ref, _linear_inputs, _linear_recurrent_params
    ),
    _seq_target("retention-chunk", retention_chunk, retention_ref, _retention_inputs, _retention_params),
    _seq_target("retention-fused-chunk", retention_fused_chunk, retention_ref, _retention_inputs, _retention_params),
    _seq_target(
        "retention-fused-recurrent", retention_fused_recurrent, retention_ref, _retention_inputs, _retention_recurrent_params
    ),
    _seq_target("retention-parallel", retention_parallel, retention_ref, _retention_inputs, _retention_params),
    _seq_target(
        "based-fused-chunk", based_fused_chunk, based_ref, _based_inputs, _based_params, dims=BASED_DIMS, values=BASED_VALUES
    ),
    _seq_target("based-parallel", based_parallel, based_ref, _based_inputs, _based_params, values=BASED_VALUES),
    _seq_target("rebased-parallel", rebased_parallel, rebased_ref, _based_inputs, _rebased_params, values=BASED_VALUES),
    _seq_target(
        "forgetting-attn-parallel", forgetting_attn_parallel, forgetting_attn_ref, _forgetting_inputs, _forgetting_params,
        dims=GQA_DIMS,
    ),
    # chunk_gated_delta_product asserts that its inputs are not float32.
    _delta_target(
        "gated-delta-product-chunk", gated_delta_product_chunk, gated_delta_product_ref, _gdp_inputs, _gdp_params,
        dims=GDP_DIMS, dtypes=[torch.float16, torch.bfloat16],
    ),
    # chunk_momentum_delta_rule asserts that its inputs are not float32.
    _delta_target(
        "momentum-delta-rule-chunk", momentum_delta_rule_chunk, momentum_delta_rule_ref, _momentum_inputs,
        _momentum_chunk_params, dtypes=[torch.float16, torch.bfloat16],
    ),
    _delta_target(
        "momentum-delta-rule-fused-recurrent", momentum_delta_rule_fused_recurrent, momentum_delta_rule_ref,
        _momentum_inputs, _momentum_params,
    ),
    _delta_target(
        "precond-gated-delta-rule-chunk", precond_gated_delta_rule_chunk, precond_gated_delta_rule_ref,
        _precond_gdr_inputs, _precond_gdr_params, dims=GQA_DIMS,
    ),
    # The fused-recurrent preconditioned ops, IsoKDN and GKA have no backward pass.
    _delta_target(
        "precond-gated-delta-rule-fused-recurrent", precond_gated_delta_rule_fused_recurrent,
        precond_gated_delta_rule_ref, _precond_gdr_inputs, _precond_gdr_recurrent_params, dims=GQA_DIMS,
        backward=False,
    ),
    _delta_target("precond-kda-chunk", precond_kda_chunk, precond_kda_ref, _precond_kda_inputs, _precond_kda_params),
    _delta_target(
        "precond-kda-fused-recurrent", precond_kda_fused_recurrent, precond_kda_ref, _precond_kda_inputs,
        _precond_kda_recurrent_params, backward=False,
    ),
    _delta_target(
        "iso-kdn-chunk", iso_kdn_chunk, iso_kdn_ref, _iso_inputs, _iso_chunk_params, dims=GQA_DIMS, values=ISO_VALUES,
    ),
    _delta_target(
        "iso-kdn-fused-recurrent", iso_kdn_fused_recurrent, iso_kdn_ref, _iso_inputs, _iso_params, dims=GQA_DIMS,
        values=ISO_VALUES, backward=False,
    ),
    _seq_target("iso-kdn-gain", iso_kdn_gain_kernel, iso_kdn_gain_ref, _iso_gain_inputs, _iso_gain_params),
    # The GKA solve is ill-conditioned (see _gka_atol_scale); its float32
    # gradients get the same 5e-3 margin as MesaNet's.
    _delta_target(
        "gka-chunk", gka_chunk, gka_ref, _gka_inputs, _gka_params, atol_scale=_gka_atol_scale,
        grad_tolerances=MESA_GRAD_TOLERANCES,
    ),
    _delta_target(
        "gka-fused-recurrent", gka_fused_recurrent, gka_ref, _gka_inputs, _gka_params, atol_scale=_gka_atol_scale,
        backward=False,
    ),
    _delta_target(
        "mesa-net-chunk", mesa_net_chunk, mesa_net_ref, _mesa_inputs, _mesa_params, dims=MESA_DIMS,
        tolerances=MESA_TOLERANCES, grad_tolerances=MESA_GRAD_TOLERANCES, values=MESA_VALUES,
    ),
    _delta_target(
        "mesa-net-decoding", mesa_net_decoding, mesa_net_decoding_ref, _mesa_step_inputs, _mesa_step_params,
        dims=MESA_STEP_DIMS, backward=False, values=MESA_VALUES,
    ),
    # parallel_path_attn casts w and the Householder products to float16 on
    # purpose, so float32 inputs get float16 accuracy.
    _seq_target(
        "path-attn-parallel", path_attn_parallel, path_attn_ref, _path_inputs, _path_params, dims=PATH_DIMS,
        tolerances={**SEQ_TOLERANCES, torch.float32: SEQ_TOLERANCES[torch.float16]},
        grad_tolerances={**SEQ_GRAD_TOLERANCES, torch.float32: SEQ_GRAD_TOLERANCES[torch.float16]},
    ),
    # parallel_parallax takes only half-precision inputs.
    _seq_target(
        "parallax-parallel", parallax_parallel, parallax_ref, _parallax_inputs, _parallax_params, dims=PARALLAX_DIMS,
        dtypes=[torch.float16, torch.bfloat16], values=PARALLAX_VALUES,
    ),
    _seq_target("nsa-parallel", nsa_parallel, nsa_ref, _nsa_inputs, _nsa_params, dims=NSA_DIMS),
    _seq_target("wall-attn-parallel", wall_attn_parallel, wall_attn_ref, _wall_inputs, _wall_params, dims=GQA_DIMS),
    # fused_attnres raises "Triton attnres requires CUDA tensors".
    Target(
        "attnres-fused", attnres_fused, attnres_ref, _attnres_inputs, ATTNRES_DIMS, params=_attnres_params, backward=True,
        requires_gpu=True,
        tolerances={torch.float32: (1e-5, 1e-4), torch.float16: (2e-3, 1e-2), torch.bfloat16: (1.6e-2, 2e-2)},
    ),
    Target(
        "hc-pre-fused", hc_pre_fused, hc_pre_ref,
        [Tensor("x", ("M", "N", "D")), Tensor("pre", ("M", "N"), map="sigmoid")],
        HC_DIMS, atol_scale=hc_pre_scale, backward=True,
    ),
    Target(
        "hc-post-fused", hc_post_fused, hc_post_ref,
        [
            Tensor("x", ("M", "N", "D")),
            Tensor("branch", ("M", "D")),
            Tensor("post", ("M", "N"), map="sigmoid"),
            Tensor("mixing", ("M", "N", "N"), map="sigmoid"),
        ],
        HC_DIMS, params=_hc_post_params, atol_scale=hc_post_scale, backward=True,
    ),
    _seq_target(
        "log-linear-attn-chunk", log_linear_attn_chunk, log_linear_attn_ref, _log_linear_inputs, _log_linear_params,
        dims=LOG_LINEAR_DIMS, values=PEAK_FREE_VALUES,
    ),
    _seq_target(
        "ttt-linear-chunk", ttt_linear_chunk, ttt_linear_ref, _ttt_inputs, _ttt_params, dims=TTT_DIMS, values=TTT_VALUES,
    ),
    _seq_target(
        "ttt-linear-fused-chunk", ttt_linear_fused_chunk, ttt_linear_ref, _ttt_inputs, _ttt_params, dims=TTT_DIMS,
        values=TTT_VALUES,
    ),
    _seq_target(
        "slstm-fused-recurrent", slstm_fused_recurrent, slstm_ref, _slstm_inputs, _slstm_params, dims=SLSTM_DIMS,
        grad_inputs=("x", "recurrent_weight", "h0", "c0", "n0"),
    ),
    _seq_target(
        "dplr-delta-rule-chunk", dplr_delta_rule_chunk, dplr_delta_rule_ref, _plr_inputs, _plr_params,
        values=PEAK_FREE_VALUES,
    ),
    # The fused-recurrent DPLR delta rule and RWKV-7 recurrence are inference-only.
    _seq_target(
        "dplr-delta-rule-fused-recurrent", dplr_delta_rule_fused_recurrent, dplr_delta_rule_ref, _plr_inputs,
        _plr_recurrent_params, backward=False,
    ),
    # chunk_iplr_delta_rule has no backward pass yet.
    _seq_target(
        "iplr-delta-rule-chunk", iplr_delta_rule_chunk, iplr_delta_rule_ref, _plr_inputs, _plr_params, backward=False,
    ),
    _seq_target(
        "iplr-delta-rule-fused-recurrent", iplr_delta_rule_fused_recurrent, iplr_delta_rule_ref, _plr_inputs, _plr_params
    ),
    _seq_target(
        "rwkv7-fused-mul-recurrent", rwkv7_fused_mul_recurrent, dplr_delta_rule_ref, _plr_inputs, _rwkv7_params,
        backward=False,
    ),
    Target(
        "rwkv7-gate-output-correction", rwkv7_gate_output_correction, rwkv7_gate_output_correction_ref, _goc_inputs,
        SEQ_DIMS, max_numel=1 << 15, backward=True,
    ),
    _seq_target(
        "cyfa-chunk", cyfa_chunk, cyfa_ref, CYFA_INPUTS, _cyfa_chunk_params, dims=CYFA_DIMS,
        requires_gpu=True,
    ),
    _seq_target(
        "cyfa-fused-recurrent", cyfa_fused_recurrent, cyfa_ref, CYFA_INPUTS, _cyfa_params,
        dims=CYFA_DIMS, requires_gpu=True, backward=False,
    ),
    Target(
        "unary_activation",
        unary_activation,
        unary_activation_ref,
        [Tensor("x", ROW_N)],
        DIMS,
        params=Params(op=("swish", "sigmoid", "logsigmoid", "elu_p1"), temperature=(1.0, 2.0)),
        backward=True,
    ),
    Target(
        "glu_activation",
        glu_activation,
        glu_activation_ref,
        [Tensor("x", ROW_N), Tensor("y", ROW_N)],
        DIMS,
        params=Params(op=("swiglu", "sigmoidglu", "powglu"), power=(3.0, 2.0)),
        backward=True,
    ),
    Target(
        "causal_conv1d",
        causal_conv1d,
        causal_conv1d_ref,
        [
            Tensor("x", ("B", "T", "D")),
            Tensor("weight", ("D", "W")),
            Tensor("bias", ("D",)),
            Tensor("residual", ("B", "T", "D")),
            Tensor("init", ("B", "D", "W")),
        ],
        CONV_DIMS,
        params=_conv_params,
        values=NO_OVERFLOW_VALUES,
        backward=True,
    ),
    Target(
        "norm_gated",
        norm_gated,
        norm_gated_ref,
        [Tensor("x", ROW_N), Tensor("g", ROW_N), Tensor("weight", ("N",)), Tensor("bias", ("N",)), Tensor("residual", ROW_N)],
        DIMS,
        params=_norm_gated_params,
        values=tuple(v for v in NO_OVERFLOW_VALUES if v != "constant"),
        backward=True,
    ),
    Target(
        "token_shift",
        token_shift,
        token_shift_ref,
        [Tensor("x", ("B", "T", "D")), Tensor("cache", ("B", "D"))],
        SHIFT_DIMS,
        params=Params(use_cache=(False, True), output_cache=(False, True)),
        backward=True,
    ),
    Target(
        "rotary",
        rotary,
        rotary_ref,
        [Tensor("x", ("B", "T", "H", "D")), Tensor("cos", ("T", "R"), values="unit"), Tensor("sin", ("T", "R"), values="unit")],
        ROPE_DIMS,
        params=Params(interleaved=(False, True)),
        atol_scale=_rope_magnitude,
        backward=True,
        grad_inputs=("x",),
    ),
]
