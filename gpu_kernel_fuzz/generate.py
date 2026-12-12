"""Boundary-biased generation of fuzz cases."""

from __future__ import annotations

import random

from .case import Case, dtype_name, numel
from .spec import Dim, Target

SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 1021, 2039)


def sample_dim(dim: Dim, rng: random.Random) -> int:
    """Pick a size, favouring edges where tiling and masking bugs live."""
    if dim.choices:
        return dim.snap(rng.choice(dim.choices))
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
        dims[biggest] = target.dims[biggest].snap(dims[biggest] // 2)
        if all(dims[k] == target.dims[k].lowest for k in dims):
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


def _fit(target: Target, dims: dict[str, int], keep: str | None = None) -> dict[str, int]:
    """Halve dims (the mutated one last) until the case fits the element budget."""
    while numel(target, dims) > target.max_numel:
        order = sorted(dims, key=lambda k: (k == keep, -dims[k]))
        name = next((k for k in order if dims[k] > target.dims[k].lowest), None)
        if name is None:
            break
        dims[name] = target.dims[name].snap(dims[name] // 2)
    return dims


def _mutate_dim(value: int, dim: Dim, rng: random.Random) -> int:
    """A size near `value`: one step, a doubling/halving, or a nearby block edge."""
    if dim.choices:
        ordered = sorted(dim.choices)
        i = ordered.index(value) if value in ordered else 0
        near = ordered[max(0, i - 1) : i + 2]
        return dim.snap(rng.choice(near if rng.random() < 0.8 else ordered))
    p = 1
    while p < value:
        p *= 2
    options = (
        value - 1,
        value + 1,
        value * 2,
        value // 2,
        p,
        p + 1,
        p * 2 - 1,
        max(1, p // 2) + 1,
        rng.choice(dim.hints) + rng.choice((-1, 0, 1)),
    )
    new = rng.choice(options) if rng.random() < 0.9 else sample_dim(dim, rng)
    return max(dim.min, min(dim.max, new))


def mutate_case(target: Target, base: Case, rng: random.Random) -> Case:
    """A new case derived from a corpus case by one or two small changes."""
    dims = dict(base.dims)
    dtype, values, layout = base.dtype, base.values, base.layout
    params = dict(base.params)
    mutated_dim = None
    for _ in range(rng.choice((1, 1, 2))):
        roll = rng.random()
        if roll < 0.6 and dims:
            mutated_dim = rng.choice(sorted(dims))
            dims[mutated_dim] = _mutate_dim(dims[mutated_dim], target.dims[mutated_dim], rng)
        elif roll < 0.7:
            dtype = dtype_name(rng.choice(target.dtypes))
        elif roll < 0.8 and target.noncontiguous:
            layout = "padded" if layout == "contiguous" else "contiguous"
        elif roll < 0.9:
            values = rng.choice(target.values)
        elif target.params:
            params = target.params(rng)
    return Case(
        target=target.name,
        dims=_fit(target, dims, keep=mutated_dim),
        dtype=dtype,
        values=values,
        layout=layout,
        seed=rng.getrandbits(31),
        params=params,
    )
