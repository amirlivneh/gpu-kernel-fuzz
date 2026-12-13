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
    raise ValueError(f"unknown value distribution: {dist}")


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
        else:
            if arg.int_range is not None:
                lo, hi = arg.int_range
            else:
                lo, hi = 0, max(1, case.dims[arg.dims[-1]]) if arg.dims else 1
            vals = torch.randint(lo, hi, shape, generator=gen)
        if case.layout == "padded" and len(shape) >= 2:
            # Same logical tensor, but each row lives inside a wider buffer,
            # so row stride != row length. Catches kernels that assume
            # contiguity instead of reading strides.
            pad = pad_rng.randint(1, 17)
            buf_shape = shape[:-1] + (shape[-1] + pad,)
            buf = torch.zeros(buf_shape, dtype=dtype, device=device)
            view = buf[..., : shape[-1]]
            view.copy_(vals.to(dtype))
            tensors[arg.name] = view
        else:
            tensors[arg.name] = vals.to(dtype).to(device)
    return tensors


def numel(target: Target, dims: dict[str, int]) -> int:
    return max((math.prod(dims[d] for d in arg.dims) for arg in target.inputs), default=0)
