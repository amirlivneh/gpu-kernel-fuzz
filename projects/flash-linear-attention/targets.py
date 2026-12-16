"""flash-linear-attention (https://github.com/fla-org/flash-linear-attention).

Normalization and reduction kernels shared by fla's attention layers, with
their options fuzzed alongside the tensors: output dtypes, the fused residual
add and pre-norm output of rms_norm, logit scaling and softcapping in
logsumexp.

Sequence-mixing ops (most of fla's kernels): the chunked, fused-chunk,
fused-recurrent and parallel implementations of an op are each compared
against fla's own ``naive_`` reference for that op, a plain PyTorch loop over
time steps. fla's naive functions compute in float32 whatever they are given,
so tolerances are relative to the largest element of each output, as in
fla's own tests.
"""

import random

import torch
from fla.modules.fused_linear_cross_entropy.ops import logsumexp_fwd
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

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor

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


def rms_norm_ref(x, weight, bias, residual, eps, use_bias, use_residual, prenorm, residual_in_fp32):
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
# and the kernel returns float rounding of two large sums.
SGLA_VALUES = ("normal", "small", "zeros", "peaked", "ties")
# Per dtype (atol, rtol); atol is relative to the largest element of each
# output (atol_scale="output"). fla's tests allow 0.5% of the output's norm.
SEQ_TOLERANCES = {torch.float32: (5e-4, 1e-3), torch.float16: (2e-2, 2e-2), torch.bfloat16: (6e-2, 5e-2)}
# Limits the kernels state in an assertion: not findings.
SEQ_UNSUPPORTED = (r"requires even K and V",)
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
    return Target(
        name,
        kernel,
        reference,
        inputs,
        dims,
        params=params,
        tolerances=SEQ_TOLERANCES,
        grad_tolerances=SEQ_GRAD_TOLERANCES,
        atol_scale="output",
        max_numel=1 << 15,
        unsupported=SEQ_UNSUPPORTED,
        **options,
    )


def _delta_target(name, kernel, reference, inputs, params, **options):
    return _seq_target(name, kernel, reference, inputs, params, values=DELTA_VALUES, **options)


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


def attn_parallel_ref(q, k, v, g, sink_bias, use_gate, use_sink_bias, window_size, scale, varlen, split_seed):
    def step(q, k, v, g, h):
        o, _ = naive_parallel_attn(
            q, k, v,
            scale=scale,
            window_size=window_size,
            g=g if use_gate else None,
            sink_bias=sink_bias if use_sink_bias else None,
        )
        return o, None

    return _naive(step, (q, k, v, g), None, varlen, split_seed)[0]


_stickbreaking_params = Params(attend_current=(False, True), scale=(None, 0.5), varlen=(False, True), split_seed=Seed())
_stickbreaking_inputs = [Tensor("q", QK), Tensor("k", QK), Tensor("v", VAL)]


def stickbreaking_attn_parallel(q, k, v, attend_current, scale, varlen, split_seed):
    (q, k, v), cu_seqlens = _varlen((q, k, v), varlen, split_seed)
    return parallel_stickbreaking_attn(q, k, v, scale=scale, attend_current=attend_current, cu_seqlens=cu_seqlens)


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


# l2norm and rms_norm also fuzz their backward ("-backward" targets). They go
# through fla's input guard and autotuner, which run on CPU since the
# interpreter shim answers driver queries. logsumexp_fwd is a forward-only
# helper (no autograd).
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
    _seq_target("attn-parallel", attn_parallel, attn_parallel_ref, _attn_inputs, _attn_params),
    _seq_target(
        "stickbreaking-attn-parallel", stickbreaking_attn_parallel, stickbreaking_attn_ref, _stickbreaking_inputs,
        _stickbreaking_params,
    ),
]
