"""Boundary-biased generation of fuzz cases."""

from __future__ import annotations

import random

from .case import Case, dtype_name, numel
from .spec import Dim, Target

SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 1021, 2039)


def sample_dim(dim: Dim, rng: random.Random) -> int:
    """Pick a size, favouring edges where tiling and masking bugs live."""
    roll = rng.random()
    if roll < 0.15:
        value = rng.choice((dim.min, dim.min + 1, 1, 2))
    elif roll < 0.55:
        hint = rng.choice(dim.hints)
        value = hint + rng.choice((-1, 0, 0, 1))
    elif roll < 0.70:
        value = rng.choice(SMALL_PRIMES)
    else:
        value = rng.randint(dim.min, dim.max)
    return max(dim.min, min(dim.max, value))


def sample_case(target: Target, rng: random.Random) -> Case:
    dims = {name: sample_dim(dim, rng) for name, dim in target.dims.items()}
    # Shrink the largest dims until the case fits the element budget.
    while numel(target, dims) > target.max_numel:
        biggest = max(dims, key=lambda k: dims[k])
        dims[biggest] = max(target.dims[biggest].min, dims[biggest] // 2)
        if all(dims[k] == target.dims[k].min for k in dims):
            break
    layouts = ["contiguous", "padded"] if target.noncontiguous else ["contiguous"]
    return Case(
        target=target.name,
        dims=dims,
        dtype=dtype_name(rng.choice(target.dtypes)),
        values=rng.choice(target.values),
        layout=rng.choice(layouts),
        seed=rng.getrandbits(31),
        params=target.params(rng) if target.params else {},
    )
