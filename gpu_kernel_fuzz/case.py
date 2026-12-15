"""A single fuzz case: everything needed to rebuild the inputs exactly."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch

from .spec import Target

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


@dataclass
class Case:
    target: str
    dims: dict[str, int]
    dtype: str
    values: str
    layout: str  # "contiguous" or "padded"
    seed: int
    params: dict[str, Any] = field(default_factory=dict)
    # Seed that picks the config of every @triton.autotune kernel the case
    # launches (see tuning.py). None: autotune as usual.
    tune: Optional[int] = None
    # How a "padded" input sits in memory (see VIEWS). None: each row is the
    # start of a wider, zero-filled row (the original padded layout).
    view: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Case":
        return Case(**json.loads(text))

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]


def _values(shape: tuple[int, ...], dist: str, gen: torch.Generator) -> torch.Tensor:
    """Float32 values drawn from a named distribution."""
    if dist == "normal":
        return torch.randn(shape, generator=gen)
    if dist == "small":
        return torch.randn(shape, generator=gen) * 1e-3
    if dist == "large":
        # Large enough to stress exp/accumulation, small enough to stay
        # finite in float16 (max ~65504) after typical reductions.
        return torch.randn(shape, generator=gen) * 30.0
    if dist == "mixed_scale":
        base = torch.randn(shape, generator=gen)
        scale = torch.pow(10.0, torch.randint(-3, 3, shape, generator=gen).float())
        return base * scale
    if dist == "constant":
        return torch.full(shape, float(torch.randn((), generator=gen)))
    if dist == "unit":
        return torch.rand(shape, generator=gen) * 2.0 - 1.0
    if dist == "positive":
        return torch.rand(shape, generator=gen) + 0.1
    if dist == "sparse":
        vals = torch.randn(shape, generator=gen)
        keep = torch.rand(shape, generator=gen) < 0.5
        if len(shape) >= 2:
            rows = torch.rand(shape[:-1] + (1,), generator=gen) < 0.5
            keep = keep & rows
        return vals * keep
    if dist == "zeros":
        return torch.zeros(shape)
    if dist == "tiny":
        # Squares underflow in float32; float16 and bfloat16 round to zero or subnormals.
        return torch.randn(shape, generator=gen) * 1e-20
    if dist == "peaked":
        # About one element in fifty is 100 times larger: rows dominated by
        # a few entries (saturated softmax, norms set by one element).
        return torch.randn(shape, generator=gen) * (1.0 + 99.0 * (torch.rand(shape, generator=gen) < 0.02))
    if dist == "ties":
        # Small integers: many exactly equal elements (ties in max, sort and top-k).
        return torch.randint(-2, 3, shape, generator=gen).float()
    raise ValueError(f"unknown value distribution: {dist}")


# Tensor.map: name -> (function of the drawn float32 values, the same as an
# expression of `v` for reproducers).
VALUE_MAPS = {
    "log_sigmoid": (torch.nn.functional.logsigmoid, "torch.nn.functional.logsigmoid(v)"),
    "sigmoid": (torch.sigmoid, "torch.sigmoid(v)"),
    "unit_norm": (lambda v: torch.nn.functional.normalize(v, p=2.0, dim=-1), "torch.nn.functional.normalize(v, p=2.0, dim=-1)"),
}


# Ways a "padded" (not plainly contiguous) input can sit in memory. Each is a
# view of a larger buffer with the same logical values:
#   None          rows are the start of wider rows; the padding is zero
#   "poison"      the same, but the padding is NaN, so reading it shows
#   "offset"      NaN before and after each row; the view starts inside its
#                 storage (also applies to 1-D arguments)
#   "strided"     every other element of a buffer twice as wide (last-dim
#                 stride 2)
#   "transposed"  the last two dims are stored swapped (column-major)
VIEWS = (None, "poison", "offset", "strided", "transposed")


def view_plan(shape: tuple[int, ...], view: Optional[str], pad_rng: random.Random) -> Optional[tuple]:
    """How to lay out one argument: (buffer shape, fill, op) or None for contiguous.

    op is ("slice", start, stop, step) on the last dim, or ("transpose",).
    """
    if view is None:
        # The original padded layout; its draws are kept as they were, so
        # saved cases rebuild the same buffers.
        if len(shape) < 2:
            return None
        pad = pad_rng.randint(1, 17)
        return shape[:-1] + (shape[-1] + pad,), 0.0, ("slice", 0, shape[-1], 1)
    pad = pad_rng.randint(1, 17)
    lead = pad_rng.randint(1, 5)
    if not shape:
        return None
    n = shape[-1]
    if view == "poison":
        if len(shape) < 2:
            return None
        return shape[:-1] + (n + pad,), float("nan"), ("slice", 0, n, 1)
    if view == "offset":
        return shape[:-1] + (lead + n + pad,), float("nan"), ("slice", lead, lead + n, 1)
    if view == "strided":
        if len(shape) < 2:
            return None
        return shape[:-1] + (2 * n,), float("nan"), ("slice", 0, 2 * n, 2)
    if view == "transposed":
        if len(shape) < 2:
            return None
        return shape[:-2] + (n, shape[-2]), 0.0, ("transpose",)
    raise ValueError(f"unknown view: {view}")


def apply_view(buf: torch.Tensor, op: tuple) -> torch.Tensor:
    if op[0] == "transpose":
        return buf.transpose(-1, -2)
    return buf[..., op[1] : op[2] : op[3]]


def build_inputs(target: Target, case: Case, device: str) -> dict[str, torch.Tensor]:
    """Rebuild the input tensors for a case, deterministically from its seed."""
    gen = torch.Generator().manual_seed(case.seed)
    pad_rng = random.Random(case.seed)
    tensors: dict[str, torch.Tensor] = {}
    for arg in target.inputs:
        shape = tuple(case.dims[d] for d in arg.dims)
        dtype = arg.dtype or case.torch_dtype
        dist = arg.values or case.values
        if dtype.is_floating_point:
            vals = _values(shape, dist, gen)
            if arg.map is not None:
                vals = VALUE_MAPS[arg.map][0](vals)
        else:
            if arg.int_range is not None:
                lo, hi = arg.int_range
            else:
                lo, hi = 0, max(1, case.dims[arg.dims[-1]]) if arg.dims else 1
            vals = torch.randint(lo, hi, shape, generator=gen)
        plan = view_plan(shape, case.view, pad_rng) if case.layout == "padded" else None
        if plan is not None:
            # Same logical tensor inside a larger buffer, so strides and the
            # storage offset differ from a packed tensor. Catches kernels
            # that assume contiguity instead of reading strides.
            buf_shape, fill, op = plan
            if not dtype.is_floating_point:
                fill = 0
            buf = torch.full(buf_shape, fill, dtype=dtype, device=device)
            view = apply_view(buf, op)
            view.copy_(vals.to(dtype))
            tensors[arg.name] = view
        else:
            tensors[arg.name] = vals.to(dtype).to(device)
    return tensors


def numel(target: Target, dims: dict[str, int]) -> int:
    return max((math.prod(dims[d] for d in arg.dims) for arg in target.inputs), default=0)
