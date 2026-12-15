"""Boundary-biased generation of fuzz cases."""

from __future__ import annotations

import random

from .case import VIEWS, Case, dtype_name, numel
from .spec import Dim, Target, mutate_params

SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 1021, 2039)


def near_constant(sizes, dim: Dim, rng: random.Random) -> int:
    """A size at or next to a small multiple of a constant the kernels use."""
    value = rng.choice(sizes) * rng.choice((1, 1, 1, 2, 3)) + rng.choice((-1, 0, 0, 1))
    return max(dim.min, min(dim.max, value))


def sample_dim(dim: Dim, rng: random.Random, sizes=()) -> int:
    """Pick a size, favouring edges where tiling and masking bugs live.

    `sizes` is the dictionary of integers the target's kernels were seen to
    use (block, chunk and fused-size limits; see coverage.CoverageTracer).
    A fifth of the draws aim at those, the way a fuzzer's dictionary aims
    at a parser's magic values.
    """
    if dim.choices:
        return dim.snap(rng.choice(dim.choices))
    if sizes and rng.random() < 0.2:
        return near_constant(sizes, dim, rng)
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


def _sample_view(rng: random.Random):
    # The original zero-padded rows stay the most common view.
    return rng.choice((None, None) + VIEWS[1:])


def sample_case(target: Target, rng: random.Random, sizes=()) -> Case:
    dims = {name: sample_dim(dim, rng, sizes) for name, dim in target.dims.items()}
    # Shrink the largest dims until the case fits the element budget.
    while numel(target, dims) > target.max_numel:
        biggest = max(dims, key=lambda k: dims[k])
        dims[biggest] = target.dims[biggest].snap(dims[biggest] // 2)
        if all(dims[k] == target.dims[k].lowest for k in dims):
            break
    layouts = ["contiguous", "padded"] if target.noncontiguous else ["contiguous"]
    layout = rng.choice(layouts)
    return Case(
        target=target.name,
        dims=dims,
        dtype=dtype_name(rng.choice(target.dtypes)),
        values=rng.choice(target.values),
        layout=layout,
        seed=rng.getrandbits(31),
        params=target.params(rng) if target.params else {},
        tune=rng.getrandbits(31),
        view=_sample_view(rng) if layout == "padded" else None,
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


def _mutate_dim(value: int, dim: Dim, rng: random.Random, sizes=()) -> int:
    """A size near `value`: one step, a doubling/halving, or a nearby block edge."""
    if dim.choices:
        ordered = sorted(dim.choices)
        i = ordered.index(value) if value in ordered else 0
        near = ordered[max(0, i - 1) : i + 2]
        return dim.snap(rng.choice(near if rng.random() < 0.8 else ordered))
    if sizes and rng.random() < 0.25:
        return near_constant(sizes, dim, rng)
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


def mutate_case(target: Target, base: Case, rng: random.Random, sizes=(), other: Case | None = None) -> Case:
    """A new case derived from a corpus case by one or two small changes.

    Sizes, dtype, layout and value distribution are the tensor side; settings
    (one parameter at a time for a Params space) and the autotune config seed
    are the rest. Targets with settings spend a quarter of their mutations on
    them. With `other` (a second corpus case), one mutation in ten is a
    splice instead: the sizes of one case with the settings, dtype and
    layout of the other, which joins coverage the two reached separately.
    """
    dims = dict(base.dims)
    dtype, values, layout, view = base.dtype, base.values, base.layout, base.view
    params = dict(base.params)
    tune = base.tune
    mutated_dim = None
    if other is not None and rng.random() < 0.1:
        dims = {k: other.dims.get(k, v) for k, v in dims.items()}
        return Case(
            target=target.name,
            dims=_fit(target, dims),
            dtype=dtype,
            values=values,
            layout=layout,
            seed=rng.getrandbits(31),
            params=params,
            tune=tune if tune is not None else rng.getrandbits(31),
            view=view,
        )
    settings_share = 0.25 if target.params else 0.0
    for _ in range(rng.choice((1, 1, 2))):
        roll = rng.random()
        if roll < settings_share:
            params = mutate_params(target.params, params, rng)
        elif roll < settings_share + 0.08:
            tune = rng.getrandbits(31)
        else:
            roll = (roll - settings_share - 0.08) / (1.0 - settings_share - 0.08)
            if roll < 0.6 and dims:
                mutated_dim = rng.choice(sorted(dims))
                dims[mutated_dim] = _mutate_dim(dims[mutated_dim], target.dims[mutated_dim], rng, sizes)
            elif roll < 0.72:
                dtype = dtype_name(rng.choice(target.dtypes))
            elif roll < 0.88 and target.noncontiguous:
                # Half the time switch between contiguous and a view, else
                # change which view.
                if layout == "contiguous" or rng.random() < 0.5:
                    layout = "padded" if layout == "contiguous" else "contiguous"
                    view = _sample_view(rng) if layout == "padded" else None
                else:
                    view = rng.choice([v for v in VIEWS if v != view])
            else:
                values = rng.choice(target.values)
    return Case(
        target=target.name,
        dims=_fit(target, dims, keep=mutated_dim),
        dtype=dtype,
        values=values,
        layout=layout,
        seed=rng.getrandbits(31),
        params=params,
        tune=tune if tune is not None else rng.getrandbits(31),
        view=view if layout == "padded" else None,
    )
