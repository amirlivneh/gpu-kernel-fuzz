"""FlagGems (https://github.com/FlagOpen/FlagGems): Triton versions of ATen ops.

FlagGems is a natural fit for differential fuzzing: every op has an exact
PyTorch counterpart, used here (in float64) as the reference.

Inputs are 3D where the ATen arguments can be fuzzed too: the reduction `dim`
(FlagGems runs a different kernel for the innermost dim than for the others),
`keepdim`, `half_to_float` for the softmaxes, the accumulation `dtype` of
cumsum, and a normalized_shape spanning one or two trailing dims for rms_norm.

Most ops share one wrapper per family (unary, binary, reduction, ...). The
op is a single-valued setting, so a reproducer calls the same wrapper with
`op="exp"` and needs nothing else from this file.

On CPU the ops run in Triton's interpreter; gpu_kernel_fuzz.interpreter_compat
makes FlagGems importable there (see "FlagGems" in that module).
"""

import dataclasses

import torch
import torch.nn.functional as F
import flag_gems.ops as gems
from flag_gems.ops.cumsum import cumsum as gems_cumsum
from flag_gems.ops.log_softmax import log_softmax as gems_log_softmax
from flag_gems.ops.rms_norm import rms_norm as gems_rms_norm
from flag_gems.ops.softmax import softmax as gems_softmax

from gpu_kernel_fuzz import Dim, Params, Target, Tensor

BATCH = Dim(min=1, max=8, hints=(1, 2, 4, 8))
ROWS = Dim(min=1, max=256, hints=(1, 8, 32, 64, 128, 256))
COLS = Dim(min=1, max=16384)
DIMS = {"B": BATCH, "M": ROWS, "N": COLS}
BMN = ("B", "M", "N")
# Smaller shapes for ops whose kernels loop per element in the interpreter.
SMALL = {"B": BATCH, "M": Dim(min=1, max=64, hints=(1, 8, 32, 64)), "N": Dim(min=1, max=2048)}
ALL_FLOATS = [torch.float32, torch.float16, torch.bfloat16]
# Value classes for ops that return an index or an order: exactly tied inputs
# have several right answers.
NO_TIES = ("normal", "small", "large", "mixed_scale", "tiny", "peaked")

_HALF = (torch.float16, torch.bfloat16)
_softmax_params = Params(dim=(-1, 1, 0), half_to_float=(False, True))


def _half_to_float(x, half_to_float):
    # ATen only accepts half_to_float for half-precision inputs.
    return half_to_float and x.dtype in _HALF


def softmax(x, dim, half_to_float):
    return gems_softmax(x, dim, _half_to_float(x, half_to_float))


def log_softmax(x, dim, half_to_float):
    return gems_log_softmax(x, dim, _half_to_float(x, half_to_float))


def softmax_ref(x, dim, half_to_float):
    return torch.softmax(x, dim)


def log_softmax_ref(x, dim, half_to_float):
    return torch.log_softmax(x, dim)


_cumsum_params = Params(dim=(-1, 1, 0), dtype=(None, "float32", "float64"))
_DTYPES = {None: None, "float32": torch.float32, "float64": torch.float64}


def cumsum(x, dim, dtype):
    return gems_cumsum(x, dim=dim, dtype=_DTYPES[dtype])


def cumsum_ref(x, dim, dtype):
    return torch.cumsum(x, dim)


# normalized_shape over the last dim (weight [N]) or the last two ([M, N]).
_rms_params = Params(eps=(1e-6, 1e-5), norm_dims=(1, 2))


def rms_norm(x, weight, eps, norm_dims):
    w = weight if norm_dims == 2 else weight[0]
    return gems_rms_norm(x, list(x.shape[-norm_dims:]), w, eps)


def rms_norm_ref(x, weight, eps, norm_dims):
    w = weight if norm_dims == 2 else weight[0]
    axes = tuple(range(-norm_dims, 0))
    return x * torch.rsqrt(x.pow(2).mean(axes, keepdim=True) + eps) * w


# --- Element-wise unary ops ------------------------------------------------------
# op -> PyTorch reference.
UNARY_REFS = {
    "abs": torch.abs,
    "neg": torch.neg,
    "exp": torch.exp,
    "exp2": torch.exp2,
    "expm1": torch.expm1,
    "sin": torch.sin,
    "cos": torch.cos,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": torch.relu,
    "elu": F.elu,
    "celu": F.celu,
    "selu": F.selu,
    "mish": F.mish,
    "softplus": F.softplus,
    "leaky_relu": F.leaky_relu,
    "log_sigmoid": F.logsigmoid,
    "hardsigmoid": F.hardsigmoid,
    "hardswish": F.hardswish,
    "hardtanh": F.hardtanh,
    "erf": torch.erf,
    "reciprocal": torch.reciprocal,
    "sign": torch.sign,
    "floor": torch.floor,
    "ceil": torch.ceil,
    "trunc": torch.trunc,
    "round": torch.round,
    "atan": torch.atan,
    "asinh": torch.asinh,
    "sinh": torch.sinh,
    "cosh": torch.cosh,
    "angle": torch.angle,
    "isnan": torch.isnan,
    "isinf": torch.isinf,
    "isfinite": torch.isfinite,
    "logical_not": torch.logical_not,
    "nan_to_num": torch.nan_to_num,
    "lgamma": torch.lgamma,
    "digamma": torch.digamma,
    "i0": torch.i0,
    # Restricted domains: the argument is drawn positive or in [-1, 1].
    "log": torch.log,
    "log2": torch.log2,
    "log10": torch.log10,
    "log1p": torch.log1p,
    "sqrt": torch.sqrt,
    "rsqrt": torch.rsqrt,
    "acosh": lambda x: torch.acosh(x + 1.0),
    "asin": torch.asin,
    "acos": torch.acos,
    "atanh": torch.atanh,
    "erfinv": torch.erfinv,
}
_POSITIVE = ("log", "log2", "log10", "log1p", "sqrt", "rsqrt", "acosh")
_UNIT = ("asin", "acos", "atanh", "erfinv")


def unary(x, op):
    if op == "acosh":
        return gems.acosh(x + 1.0)
    return getattr(gems, op)(x)


def unary_ref(x, op):
    return UNARY_REFS[op](x)


def _unary_target(op):
    values = ("positive",) if op in _POSITIVE else ("unit",) if op in _UNIT else ("normal", "small", "large", "mixed_scale", "zeros", "tiny", "peaked")
    return Target(
        op,
        unary,
        unary_ref,
        [Tensor("x", ("M", "N"))],
        {"M": ROWS, "N": COLS},
        params=Params(op=(op,)),
        values=values,
    )


# --- Element-wise binary ops -----------------------------------------------------
# b broadcasts against a [M, N]: same shape, one row, one column, or a 0-d tensor.
BINARY_REFS = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "true_divide": torch.true_divide,
    "maximum": torch.maximum,
    "minimum": torch.minimum,
    "atan2": torch.atan2,
    "hypot": torch.hypot,
    "logaddexp": torch.logaddexp,
    "pow_tensor_tensor": lambda a, b: torch.pow(a.abs(), b),
    "eq": torch.eq,
    "ne": torch.ne,
    "lt": torch.lt,
    "le": torch.le,
    "gt": torch.gt,
    "ge": torch.ge,
    "logical_and": torch.logical_and,
    "logical_or": torch.logical_or,
    "floor_divide": torch.floor_divide,
    "remainder": torch.remainder,
}
_binary_params = {"broadcast": ("none", "row", "col", "scalar")}


def _broadcast(b, broadcast):
    if broadcast == "row":
        return b[:1]
    if broadcast == "col":
        return b[:, :1]
    if broadcast == "scalar":
        return b[0, 0]
    return b


def binary(a, b, op, broadcast):
    b = _broadcast(b, broadcast)
    if op == "pow_tensor_tensor":
        return gems.pow_tensor_tensor(a.abs(), b)
    return getattr(gems, op)(a, b)


def binary_ref(a, b, op, broadcast):
    return BINARY_REFS[op](a, _broadcast(b, broadcast))


def _binary_target(op):
    # floor_divide and remainder jump at multiples of b: rounding a to the
    # dtype moves the answer by a whole step, which no tolerance covers.
    values = ("normal", "large", "mixed_scale", "peaked") if op in ("floor_divide", "remainder") else None
    return Target(
        op,
        binary,
        binary_ref,
        [Tensor("a", ("M", "N")), Tensor("b", ("M", "N"))],
        {"M": ROWS, "N": COLS},
        params=Params(op=(op,), **_binary_params),
        **({"values": values} if values else {}),
    )


# --- Reductions over one dim ---------------------------------------------------
_reduce_params = {"dim": (-1, 1, 0), "keepdim": (False, True)}

REDUCE_REFS = {
    "sum_dim": lambda x, dim, keepdim: x.sum(dim, keepdim=keepdim),
    "mean_dim": lambda x, dim, keepdim: x.mean(dim, keepdim=keepdim),
    "amax": lambda x, dim, keepdim: x.amax(dim, keepdim=keepdim),
    "amin": lambda x, dim, keepdim: x.amin(dim, keepdim=keepdim),
    "max_dim": lambda x, dim, keepdim: tuple(torch.max(x, dim, keepdim=keepdim)),
    "min_dim": lambda x, dim, keepdim: tuple(torch.min(x, dim, keepdim=keepdim)),
    "argmax": lambda x, dim, keepdim: x.argmax(dim, keepdim=keepdim),
    "argmin": lambda x, dim, keepdim: x.argmin(dim, keepdim=keepdim),
    "prod_dim": lambda x, dim, keepdim: x.prod(dim, keepdim=keepdim),
    "logsumexp": lambda x, dim, keepdim: torch.logsumexp(x, dim, keepdim=keepdim),
    "std": lambda x, dim, keepdim: torch.std(x, dim, keepdim=keepdim),
    "var_mean": lambda x, dim, keepdim: tuple(torch.var_mean(x, dim, keepdim=keepdim)),
    "vector_norm": lambda x, dim, keepdim: torch.linalg.vector_norm(x, 2, dim, keepdim=keepdim),
    "all_dim": lambda x, dim, keepdim: (x > 0).all(dim, keepdim=keepdim),
    "any_dim": lambda x, dim, keepdim: (x > 0).any(dim, keepdim=keepdim),
    "count_nonzero": lambda x, dim, keepdim: torch.count_nonzero(x, dim),
}


def reduce(x, op, dim, keepdim):
    if op in ("all_dim", "any_dim"):
        return getattr(gems, op)(x > 0, dim, keepdim)
    if op == "count_nonzero":
        return gems.count_nonzero(x, dim)
    if op in ("sum_dim", "mean_dim", "amax", "amin", "std", "var_mean"):
        return getattr(gems, op)(x, [dim], keepdim=keepdim)
    if op == "vector_norm":
        return gems.vector_norm(x, 2, [dim], keepdim)
    if op in ("max_dim", "min_dim"):
        return tuple(getattr(gems, op)(x, dim, keepdim))
    if op == "logsumexp":
        return gems.logsumexp(x, [dim], keepdim)
    return getattr(gems, op)(x, dim, keepdim)


def reduce_ref(x, op, dim, keepdim):
    return REDUCE_REFS[op](x, dim, keepdim)


def _reduce_target(op):
    kw = {}
    if op in ("max_dim", "min_dim", "argmax", "argmin"):
        kw["values"] = NO_TIES
    if op == "prod_dim":
        # Long products overflow or vanish in every dtype; keep factors near 1.
        kw["values"] = ("unit", "positive")
        kw["dims"] = {"B": BATCH, "M": ROWS, "N": Dim(min=1, max=64)}
    return Target(
        op,
        reduce,
        reduce_ref,
        [Tensor("x", BMN)],
        kw.pop("dims", DIMS),
        params=Params(op=(op,), **_reduce_params),
        **kw,
    )


# --- Scans -----------------------------------------------------------------------
def scan(x, op, dim):
    out = getattr(gems, op)(x, dim)
    return tuple(out) if op in ("cummax", "cummin") else out


def scan_ref(x, op, dim):
    out = getattr(torch, op)(x, dim)
    return tuple(out) if op in ("cummax", "cummin") else out


def _scan_target(op):
    return Target(
        op,
        scan,
        scan_ref,
        [Tensor("x", BMN)],
        DIMS if op != "cumprod" else {"B": BATCH, "M": ROWS, "N": Dim(min=1, max=256)},
        params=Params(op=(op,), dim=(-1, 1, 0)),
        values=NO_TIES if op in ("cummax", "cummin") else ("unit", "positive") if op == "cumprod" else None,
        tolerances={torch.float32: (1e-4, 1e-4), torch.float16: (3e-2, 1e-2), torch.bfloat16: (2e-1, 2e-2)},
    )


# --- Normalization ---------------------------------------------------------------
def layer_norm(x, weight, bias, eps, affine):
    return gems.layer_norm(x, [x.shape[-1]], weight if affine else None, bias if affine else None, eps)[0]


def layer_norm_ref(x, weight, bias, eps, affine):
    return F.layer_norm(x, (x.shape[-1],), weight if affine else None, bias if affine else None, eps)


def group_norm(x, weight, bias, groups, eps):
    b, c, n = x.shape
    g = groups if c % groups == 0 else 1
    return gems.group_norm(x, weight, bias, b, c, n, g, eps)[0]


def group_norm_ref(x, weight, bias, groups, eps):
    c = x.shape[1]
    g = groups if c % groups == 0 else 1
    return F.group_norm(x, g, weight, bias, eps)


def batch_norm(x, weight, bias, eps):
    return gems.batch_norm(x, weight, bias, None, None, True, 0.1, eps)[0]


def batch_norm_ref(x, weight, bias, eps):
    return F.batch_norm(x, None, None, weight, bias, True, 0.1, eps)


def glu(x, dim):
    return gems.glu(x, dim)


def glu_ref(x, dim):
    return F.glu(x, dim)


# --- Backward ops (explicit ATen backward kernels) ---------------------------------
def softmax_backward(grad, x, dim):
    out = torch.softmax(x, dim)
    return gems.softmax_backward(grad, out, dim, x.dtype)


def softmax_backward_ref(grad, x, dim):
    out = torch.softmax(x, dim)
    return out * (grad - (grad * out).sum(dim, keepdim=True))


def log_softmax_backward(grad, x, dim):
    out = torch.log_softmax(x, dim)
    return gems.log_softmax_backward(grad, out, dim, x.dtype)


def log_softmax_backward_ref(grad, x, dim):
    out = torch.log_softmax(x, dim)
    return grad - torch.exp(out) * grad.sum(dim, keepdim=True)


# silu_backward is left out: on CPU tensors its device check
# (torch_device_fn.current_device() != saved.device.index) never passes and
# it recurses until RecursionError.
ACT_BACKWARD = {
    "gelu_backward": lambda x: F.gelu(x),
    "sigmoid_backward": torch.sigmoid,
    "tanh_backward": torch.tanh,
}


def activation_backward(grad, x, op):
    if op in ("sigmoid_backward", "tanh_backward"):
        return getattr(gems, op)(grad, ACT_BACKWARD[op](x))
    return getattr(gems, op)(grad, x)


def activation_backward_ref(grad, x, op):
    if op in ("sigmoid_backward", "tanh_backward"):
        y = ACT_BACKWARD[op](x)
        return grad * (y * (1 - y) if op == "sigmoid_backward" else 1 - y * y)
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        (g,) = torch.autograd.grad(ACT_BACKWARD[op](x), x, grad)
    return g


# --- Matrix products -------------------------------------------------------------
def _sum_abs_products(a, b):
    """|a| @ |b|: the scale of each output's rounding error."""
    return a.abs().to(torch.float64) @ b.abs().to(torch.float64)


def mm(a, b):
    return gems.mm(a, b)


def mm_ref(a, b):
    return a @ b


def mm_scale(a, b):
    return _sum_abs_products(a, b)


def bmm(a, b):
    return gems.bmm(a, b)


def bmm_ref(a, b):
    return torch.bmm(a, b)


def bmm_scale(a, b):
    return _sum_abs_products(a, b)


def addmm(bias, a, b, beta, alpha):
    return gems.addmm(bias, a, b, beta=beta, alpha=alpha)


def addmm_ref(bias, a, b, beta, alpha):
    return beta * bias + alpha * (a @ b)


def addmm_scale(bias, a, b, beta, alpha):
    return abs(alpha) * _sum_abs_products(a, b) + abs(beta) * bias.abs().to(torch.float64)


def mv(a, v):
    return gems.mv(a, v[:, 0])


def mv_ref(a, v):
    return a @ v[:, 0]


def mv_scale(a, v):
    return _sum_abs_products(a, v[:, :1])[:, 0]


def linear(x, w, bias, use_bias):
    return gems.linear(x, w, bias[0] if use_bias else None)


def linear_ref(x, w, bias, use_bias):
    return F.linear(x, w, bias[0] if use_bias else None)


def linear_scale(x, w, bias, use_bias):
    return _sum_abs_products(x, w.T) + (bias[0].abs().to(torch.float64) if use_bias else 0)


MM_DIMS = {
    "B": Dim(min=1, max=4, hints=(1, 2, 4)),
    "M": Dim(min=1, max=128, hints=(1, 16, 32, 64, 128)),
    "K": Dim(min=1, max=256, hints=(1, 16, 32, 64, 128, 256)),
    "N": Dim(min=1, max=128, hints=(1, 16, 32, 64, 128)),
    "ONE": Dim(min=1, max=1),
}
MM_VALUES = ("normal", "small", "mixed_scale", "zeros", "peaked")


# --- Indexing, sorting and data movement ---------------------------------------------
def gather(x, index, dim):
    return gems.gather(x, dim, _index_for(index, x, dim))


def gather_ref(x, index, dim):
    return torch.gather(x, dim, _index_for(index, x, dim))


def _index_for(index, x, dim):
    """index (drawn in [0, N)) wrapped into the range of x's dim."""
    return index % x.shape[dim]


def index_select(x, index, dim):
    return gems.index_select(x, dim, index[0, 0] % x.shape[dim])


def index_select_ref(x, index, dim):
    return torch.index_select(x, dim, index[0, 0] % x.shape[dim])


def index_add(x, index, src, alpha):
    return gems.index_add(x, 0, index[0, :, 0] % x.shape[0], src, alpha=alpha)


def index_add_ref(x, index, src, alpha):
    return torch.index_add(x, 0, index[0, :, 0] % x.shape[0], src, alpha=alpha)


def embedding(weight, index, padding_idx):
    return gems.embedding(weight, index % weight.shape[0], padding_idx)


def embedding_ref(weight, index, padding_idx):
    return F.embedding(index % weight.shape[0], weight)


def topk(x, k, largest):
    k = min(k, x.shape[-1])
    return tuple(gems.topk(x, k, -1, largest, True))[0]


def topk_ref(x, k, largest):
    k = min(k, x.shape[-1])
    return torch.topk(x, k, -1, largest, True).values


def sort(x, descending, dim):
    return gems.sort(x, dim, descending)


def sort_ref(x, descending, dim):
    return tuple(torch.sort(x, dim=dim, descending=descending, stable=True))


def flip(x, dims):
    return gems.flip(x, list(dims))


def flip_ref(x, dims):
    return torch.flip(x, list(dims))


def cat(a, b, dim):
    return gems.cat([a, b], dim)


def cat_ref(a, b, dim):
    return torch.cat([a, b], dim)


def stack(a, b, dim):
    return gems.stack([a, b], dim)


def stack_ref(a, b, dim):
    return torch.stack([a, b], dim)


def repeat(x, sizes):
    return gems.repeat(x, list(sizes))


def repeat_ref(x, sizes):
    return x.repeat(*sizes)


def pad(x, padding, value):
    return gems.pad(x, list(padding), "constant", value)


def pad_ref(x, padding, value):
    return F.pad(x, list(padding), "constant", value)


def triu(x, diagonal):
    return gems.triu(x, diagonal)


def triu_ref(x, diagonal):
    return torch.triu(x, diagonal)


def tril(x, diagonal):
    return gems.tril(x, diagonal)


def tril_ref(x, diagonal):
    return torch.tril(x, diagonal)


def masked_fill(x, mask, value):
    return gems.masked_fill(x, mask > 0, value)


def masked_fill_ref(x, mask, value):
    return x.masked_fill(mask > 0, value)


def clamp(x, lo, hi):
    return gems.clamp(x, lo, hi)


def clamp_ref(x, lo, hi):
    return torch.clamp(x, lo, hi)


def lerp(a, b, w):
    return gems.lerp_tensor(a, b, w)


def lerp_ref(a, b, w):
    return torch.lerp(a, b, w)


def addcmul(x, a, b, value):
    return gems.addcmul(x, a, b, value=value)


def addcmul_ref(x, a, b, value):
    return torch.addcmul(x, a, b, value=value)


def addcdiv(x, a, b, value):
    return gems.addcdiv(x, a, b, value=value)


def addcdiv_ref(x, a, b, value):
    return torch.addcdiv(x, a, b, value=value)


# --- Losses ----------------------------------------------------------------------------
_REDUCTIONS = {0: "none", 1: "mean", 2: "sum"}


def mse_loss(x, y, reduction):
    return gems.mse_loss(x, y, reduction)


def mse_loss_ref(x, y, reduction):
    return F.mse_loss(x, y, reduction=_REDUCTIONS[reduction])


def l1_loss(x, y, reduction):
    return gems.l1_loss(x, y, reduction)


def l1_loss_ref(x, y, reduction):
    return F.l1_loss(x, y, reduction=_REDUCTIONS[reduction])


def smooth_l1_loss(x, y, reduction, beta):
    return gems.smooth_l1_loss(x, y, reduction, beta)


def smooth_l1_loss_ref(x, y, reduction, beta):
    return F.smooth_l1_loss(x, y, reduction=_REDUCTIONS[reduction], beta=beta)


def nll_loss(logp, target, reduction, ignore_index):
    t = target[:, 0] % logp.shape[1]
    return gems.nll_loss_forward(logp, t, None, reduction, ignore_index)[0]


def nll_loss_ref(logp, target, reduction, ignore_index):
    t = target[:, 0] % logp.shape[1]
    return F.nll_loss(logp, t, reduction=_REDUCTIONS[reduction], ignore_index=ignore_index)


_reduction_params = {"reduction": (1, 0, 2)}

TARGETS = [
    Target("softmax", softmax, softmax_ref, [Tensor("x", BMN)], DIMS, params=_softmax_params),
    Target("log_softmax", log_softmax, log_softmax_ref, [Tensor("x", BMN)], DIMS, params=_softmax_params),
    # Prefix sums lose precision with length; allow for one output rounding
    # plus float32 accumulation.
    Target(
        "cumsum",
        cumsum,
        cumsum_ref,
        [Tensor("x", BMN)],
        DIMS,
        params=_cumsum_params,
        tolerances={torch.float32: (1e-4, 1e-4), torch.float16: (3e-2, 1e-2), torch.bfloat16: (2e-1, 2e-2)},
    ),
    Target(
        "rms_norm",
        rms_norm,
        rms_norm_ref,
        [Tensor("x", BMN), Tensor("weight", ("M", "N"))],
        DIMS,
        params=_rms_params,
    ),
    *[_unary_target(op) for op in UNARY_REFS],
    *[_binary_target(op) for op in BINARY_REFS],
    *[_reduce_target(op) for op in REDUCE_REFS],
    *[_scan_target(op) for op in ("cumprod", "cummax", "cummin")],
    Target(
        "layer_norm",
        layer_norm,
        layer_norm_ref,
        [Tensor("x", BMN), Tensor("weight", ("N",)), Tensor("bias", ("N",))],
        DIMS,
        params=Params(eps=(1e-5, 1e-6), affine=(True, False)),
        values=("normal", "small", "large", "mixed_scale", "peaked"),
    ),
    Target(
        "group_norm",
        group_norm,
        group_norm_ref,
        [Tensor("x", BMN), Tensor("weight", ("M",)), Tensor("bias", ("M",))],
        SMALL,
        params=Params(groups=(1, 2, 4, 8), eps=(1e-5, 1e-6)),
        values=("normal", "small", "large", "mixed_scale", "peaked"),
    ),
    Target(
        "batch_norm",
        batch_norm,
        batch_norm_ref,
        [Tensor("x", BMN), Tensor("weight", ("M",)), Tensor("bias", ("M",))],
        SMALL,
        params=Params(eps=(1e-5, 1e-6)),
        values=("normal", "small", "large", "mixed_scale", "peaked"),
    ),
    Target("glu", glu, glu_ref, [Tensor("x", BMN)], DIMS, params=Params(dim=(-1, 1, 0))),
    Target(
        "softmax_backward",
        softmax_backward,
        softmax_backward_ref,
        [Tensor("grad", BMN), Tensor("x", BMN)],
        DIMS,
        params=Params(dim=(-1, 1, 0)),
    ),
    Target(
        "log_softmax_backward",
        log_softmax_backward,
        log_softmax_backward_ref,
        [Tensor("grad", BMN), Tensor("x", BMN)],
        DIMS,
        params=Params(dim=(-1, 1, 0)),
    ),
    *[
        Target(
            op,
            activation_backward,
            activation_backward_ref,
            [Tensor("grad", ("M", "N")), Tensor("x", ("M", "N"))],
            {"M": ROWS, "N": COLS},
            params=Params(op=(op,)),
        )
        for op in ACT_BACKWARD
    ],
    Target(
        "mm", mm, mm_ref, [Tensor("a", ("M", "K")), Tensor("b", ("K", "N"))], MM_DIMS,
        values=MM_VALUES, atol_scale=mm_scale,
    ),
    Target(
        "bmm", bmm, bmm_ref, [Tensor("a", ("B", "M", "K")), Tensor("b", ("B", "K", "N"))], MM_DIMS,
        values=MM_VALUES, atol_scale=bmm_scale,
    ),
    Target(
        "addmm",
        addmm,
        addmm_ref,
        [Tensor("bias", ("M", "N")), Tensor("a", ("M", "K")), Tensor("b", ("K", "N"))],
        MM_DIMS,
        params=Params(beta=(1.0, 0.0, 0.5), alpha=(1.0, 2.0)),
        values=MM_VALUES,
        atol_scale=addmm_scale,
    ),
    Target(
        "mv", mv, mv_ref, [Tensor("a", ("M", "K")), Tensor("v", ("K", "ONE"))], MM_DIMS,
        values=MM_VALUES, atol_scale=mv_scale,
    ),
    Target(
        "linear",
        linear,
        linear_ref,
        [Tensor("x", ("M", "K")), Tensor("w", ("N", "K")), Tensor("bias", ("ONE", "N"))],
        MM_DIMS,
        params=Params(use_bias=(True, False)),
        values=MM_VALUES,
        atol_scale=linear_scale,
    ),
    Target(
        "gather",
        gather,
        gather_ref,
        [Tensor("x", BMN), Tensor("index", BMN, dtype=torch.int64)],
        SMALL,
        params=Params(dim=(-1, 1, 0)),
    ),
    Target(
        "index_select",
        index_select,
        index_select_ref,
        [Tensor("x", BMN), Tensor("index", BMN, dtype=torch.int64)],
        SMALL,
        params=Params(dim=(-1, 1, 0)),
    ),
    Target(
        "index_add",
        index_add,
        index_add_ref,
        [Tensor("x", ("B", "N")), Tensor("index", ("ONE", "M", "ONE"), dtype=torch.int64, int_range=(0, 1 << 20)),
         Tensor("src", ("M", "N"))],
        {**SMALL, "ONE": Dim(min=1, max=1)},
        params=Params(alpha=(1, 2)),
        # Duplicate indices sum in any order.
        tolerances={torch.float32: (1e-5, 1e-4), torch.float16: (1e-2, 1e-2), torch.bfloat16: (5e-2, 2e-2)},
    ),
    Target(
        "embedding",
        embedding,
        embedding_ref,
        [Tensor("weight", ("B", "N")), Tensor("index", ("M", "ONE"), dtype=torch.int64, int_range=(0, 1 << 20))],
        {**SMALL, "ONE": Dim(min=1, max=4, hints=(1, 4))},
        params=Params(padding_idx=(-1,)),
    ),
    Target(
        "topk",
        topk,
        topk_ref,
        [Tensor("x", ("M", "N"))],
        {"M": SMALL["M"], "N": SMALL["N"]},
        params=Params(k=(1, 2, 7, 64, 1024), largest=(True, False)),
        values=NO_TIES,
    ),
    Target(
        "sort",
        sort,
        sort_ref,
        [Tensor("x", BMN)],
        SMALL,
        params=Params(descending=(False, True), dim=(-1, 1)),
        values=NO_TIES,
    ),
    Target("flip", flip, flip_ref, [Tensor("x", BMN)], DIMS, params=Params(dims=((-1,), (0,), (1,), (0, 2), (0, 1, 2)))),
    Target(
        "cat", cat, cat_ref, [Tensor("a", BMN), Tensor("b", BMN)], SMALL, params=Params(dim=(0, 1, 2, -1)),
    ),
    Target(
        "stack", stack, stack_ref, [Tensor("a", BMN), Tensor("b", BMN)], SMALL, params=Params(dim=(0, 1, 2, 3)),
    ),
    Target(
        "repeat", repeat, repeat_ref, [Tensor("x", BMN)], SMALL,
        params=Params(sizes=((1, 1, 1), (2, 1, 1), (1, 3, 1), (1, 1, 2), (2, 2, 2), (2, 1, 1, 1))),
    ),
    Target(
        "pad", pad, pad_ref, [Tensor("x", BMN)], SMALL,
        params=Params(padding=((1, 1), (0, 3), (2, 0, 1, 1), (1, 1, 1, 1, 1, 1)), value=(0.0, -1.5)),
    ),
    Target("triu", triu, triu_ref, [Tensor("x", BMN)], SMALL, params=Params(diagonal=(0, 1, -1, 5, -5))),
    Target("tril", tril, tril_ref, [Tensor("x", BMN)], SMALL, params=Params(diagonal=(0, 1, -1, 5, -5))),
    Target(
        "masked_fill", masked_fill, masked_fill_ref, [Tensor("x", BMN), Tensor("mask", BMN)], DIMS,
        params=Params(value=(0.0, -1e4, float("-inf"))),
    ),
    Target(
        "clamp", clamp, clamp_ref, [Tensor("x", ("M", "N"))], {"M": ROWS, "N": COLS},
        params=Params(lo=(-0.5, None, 0.0), hi=(0.5, None, 1.0)),
    ),
    Target(
        "lerp", lerp, lerp_ref, [Tensor("a", ("M", "N")), Tensor("b", ("M", "N")), Tensor("w", ("M", "N"), values="unit")],
        {"M": ROWS, "N": COLS},
    ),
    Target(
        "addcmul", addcmul, addcmul_ref, [Tensor("x", ("M", "N")), Tensor("a", ("M", "N")), Tensor("b", ("M", "N"))],
        {"M": ROWS, "N": COLS}, params=Params(value=(1.0, 0.5, -2.0)),
    ),
    Target(
        "addcdiv", addcdiv, addcdiv_ref,
        [Tensor("x", ("M", "N")), Tensor("a", ("M", "N")), Tensor("b", ("M", "N"), values="positive")],
        {"M": ROWS, "N": COLS}, params=Params(value=(1.0, 0.5, -2.0)),
    ),
    Target(
        "mse_loss", mse_loss, mse_loss_ref, [Tensor("x", BMN), Tensor("y", BMN)], DIMS, params=Params(**_reduction_params),
    ),
    Target(
        "l1_loss", l1_loss, l1_loss_ref, [Tensor("x", BMN), Tensor("y", BMN)], DIMS, params=Params(**_reduction_params),
    ),
    Target(
        "smooth_l1_loss", smooth_l1_loss, smooth_l1_loss_ref, [Tensor("x", BMN), Tensor("y", BMN)], DIMS,
        params=Params(**_reduction_params, beta=(1.0, 0.5, 0.0)),
    ),
    Target(
        "nll_loss",
        nll_loss,
        nll_loss_ref,
        [Tensor("logp", ("M", "N")), Tensor("target", ("M", "ONE"), dtype=torch.int64, int_range=(0, 1 << 20))],
        {"M": ROWS, "N": Dim(min=1, max=4096), "ONE": Dim(min=1, max=1)},
        params=Params(**_reduction_params, ignore_index=(-100, 0)),
    ),
]

# Under the interpreter a case costs time per element: a 1M-element softmax
# took minutes. Cap every target at 64K elements; long rows (N up to 16384)
# still run, with fewer of them.
TARGETS = [dataclasses.replace(t, max_numel=min(t.max_numel, 1 << 16)) for t in TARGETS]
