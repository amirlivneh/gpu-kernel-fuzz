"""Target specifications: what a kernel accepts and how to check it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

import torch

# Default (atol, rtol) when comparing a kernel against a float64 reference.
DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-10, 1e-10),
    torch.float32: (1e-5, 1e-4),
    torch.float16: (1e-3, 1e-2),
    torch.bfloat16: (1e-2, 2e-2),
}

# Default (atol, rtol) for gradients. Backward passes chain more rounding
# steps and reduce over rows (weight grads), so they get looser bounds, and
# atol is scaled by the largest magnitude of the upstream and expected
# gradients (see oracle._check_backward), because summed terms cancel.
DEFAULT_GRAD_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-9, 1e-9),
    torch.float32: (1e-5, 1e-4),
    torch.float16: (2e-3, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
}

# Value distributions the generator knows how to produce.
VALUE_DISTRIBUTIONS = ("normal", "small", "large", "mixed_scale", "constant", "zeros", "tiny", "peaked", "ties")
# Extra distributions a target or argument can opt into: "positive" (scales,
# variances), "unit" (uniform in [-1, 1], e.g. RoPE cos/sin tables) and "sparse" (half the rows all zero, half the other elements
# zero), which gives quantization kernels all-zero blocks, as padding tokens
# and ReLU outputs do.
EXTRA_VALUE_DISTRIBUTIONS = ("positive", "unit", "sparse")


@dataclass(frozen=True)
class Dim:
    """A symbolic dimension shared by one or more tensor arguments.

    `hints` are block sizes the generator aims at and around (hint - 1, hint,
    hint + 1), because tail-masking and tiling bugs live at those edges.
    """

    min: int = 1
    max: int = 2048
    hints: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    # If set, the only sizes this dim may take (for example group sizes, or
    # a K that must be a multiple of the quantization group). Sampling,
    # mutation, budget fitting and shrinking all stay on these values.
    choices: Optional[tuple[int, ...]] = None

    def snap(self, value: int) -> int:
        """Clamp to [min, max]; with choices, the largest choice <= value (else the smallest)."""
        value = max(self.min, min(self.max, value))
        if self.choices:
            below = [c for c in self.choices if c <= value]
            return max(below) if below else min(self.choices)
        return value

    @property
    def lowest(self) -> int:
        return min(self.choices) if self.choices else self.min


@dataclass(frozen=True)
class Tensor:
    """A tensor argument, described by the symbolic dims of its shape."""

    name: str
    dims: tuple[str, ...]
    # If set, this argument always uses this dtype instead of the case dtype
    # (for example int64 indices or a float32 weight).
    dtype: Optional[torch.dtype] = None
    # Value distribution override for this argument ("positive" is allowed
    # here for arguments such as variances or scales, "unit" for values in
    # [-1, 1] such as RoPE cos/sin tables).
    values: Optional[str] = None
    # For integer dtypes: values are drawn uniformly from [lo, hi). Default
    # [0, size of the last dim), which suits indices. Quantized weights use
    # e.g. (0, 16) for 4-bit codes or (-128, 128) for int8.
    int_range: Optional[tuple[int, int]] = None
    # Named function applied to the drawn values before they are rounded to
    # the dtype (see case.VALUE_MAPS), for arguments with a restricted
    # domain: "log_sigmoid" (log-space decay gates, <= 0), "sigmoid" (rates
    # in [0, 1]), "unit_norm" (rows of L2 norm 1, e.g. delta-rule keys). The
    # kernel and the reference then see the same rounded values, which a
    # map inside the target's wrappers could not give them.
    map: Optional[str] = None


@dataclass(frozen=True)
class Seed:
    """A parameter that is a random seed (for example one that picks sequence
    lengths or label positions). It has no simpler value, so shrinking leaves
    it alone, and it is not counted in settings coverage."""

    bits: int = 31


class Params:
    """The settings a kernel takes besides its tensors: flags, modes, scalar
    options, block sizes, seeds.

    Each keyword names a parameter and lists the values to try; a value
    listed twice is drawn twice as often. The first value listed is the
    simplest (usually the library's default): shrinking tries it, so a
    reproducer only keeps the settings the failure needs. ``Seed()`` marks a
    random seed.

        params=Params(eps=(1e-6, 1e-5), in_place=(False, True), layout_seed=Seed(16))

    A Params is called like the plain ``params(rng) -> dict`` functions it
    replaces. Unlike them, it lets the fuzzer change one setting of a corpus
    case at a time, simplify settings while shrinking, count which values ran
    (settings coverage in the report), and treat each value as a coverage
    feature, so the corpus keeps at least one case per value to mutate from.
    """

    def __init__(self, **space: Any) -> None:
        for name, values in space.items():
            if not isinstance(values, Seed) and not (isinstance(values, tuple) and values):
                raise ValueError(f"param {name!r}: give a non-empty tuple of values or Seed()")
        self.space: dict[str, Any] = space

    def __call__(self, rng: Any) -> dict[str, Any]:
        return {name: self._draw(name, rng) for name in self.space}

    def _draw(self, name: str, rng: Any) -> Any:
        values = self.space[name]
        return rng.getrandbits(values.bits) if isinstance(values, Seed) else rng.choice(values)

    def choices(self, name: str) -> tuple:
        """Distinct values of a non-seed parameter, in the order listed."""
        values = self.space[name]
        return () if isinstance(values, Seed) else tuple(dict.fromkeys(values))

    def settings(self) -> list[str]:
        return [n for n, v in self.space.items() if not isinstance(v, Seed)]

    def mutate(self, params: dict[str, Any], rng: Any) -> dict[str, Any]:
        """Change one parameter to another of its values (a seed to new bits)."""
        out = dict(params)
        names = [n for n in self.space if isinstance(self.space[n], Seed) or len(self.choices(n)) > 1]
        if not names:
            return out
        name = rng.choice(names)
        if isinstance(self.space[name], Seed):
            out[name] = self._draw(name, rng)
        else:
            others = [v for v in self.choices(name) if v != params.get(name)]
            out[name] = rng.choice(others) if others else params.get(name)
        return out


def mutate_params(params_spec: Any, params: dict[str, Any], rng: Any) -> dict[str, Any]:
    """One setting changed (Params), or a fresh draw (plain function)."""
    if isinstance(params_spec, Params):
        return params_spec.mutate(params, rng)
    return params_spec(rng)


@dataclass
class Target:
    """One kernel under test.

    kernel(**tensors, **params) runs the implementation under test.
    reference(**tensors, **params) is called with float64 CPU copies of the
    exact same (already dtype-rounded) inputs and is treated as ground truth.
    Both may return a tensor or a tuple of tensors.
    """

    name: str
    kernel: Callable[..., Any]
    reference: Callable[..., Any]
    inputs: list[Tensor]
    dims: dict[str, Dim]
    dtypes: list[torch.dtype] = field(default_factory=lambda: [torch.float32, torch.float16, torch.bfloat16])
    tolerances: dict[torch.dtype, tuple[float, float]] = field(default_factory=dict)
    # Settings passed to kernel and reference besides the tensors: a Params
    # space (preferred, see Params), or a function params(rng) -> dict.
    params: Optional[Callable[[Any], dict[str, Any]]] = None
    values: tuple[str, ...] = VALUE_DISTRIBUTIONS
    # Exercise non-contiguous (row-padded) inputs as well as contiguous ones.
    noncontiguous: bool = True
    # Require two runs on the same input to be bitwise identical.
    check_determinism: bool = True
    # Set when the kernel is documented to write into its inputs.
    mutates_inputs: bool = False
    # Upper bound on elements per input tensor, to keep cases cheap.
    max_numel: int = 1 << 20
    # Set for kernels that cannot run under Triton's CPU interpreter; they
    # are skipped (not failed) on CPU runners.
    requires_gpu: bool = False
    description: str = ""
    # Also fuzz the backward pass: load_project adds a "<name>-backward"
    # target that runs autograd through the kernel with a random upstream
    # gradient and compares the input gradients against float64 autograd
    # through `reference`.
    backward: bool = False
    # Inputs to differentiate (default: every floating-point input).
    grad_inputs: Optional[tuple[str, ...]] = None
    # Per-dtype (atol, rtol) for gradients; see DEFAULT_GRAD_TOLERANCES.
    grad_tolerances: dict[torch.dtype, tuple[float, float]] = field(default_factory=dict)
    # Set when the backward is documented to overwrite the upstream gradient
    # buffer (some kernels reuse it to save memory).
    mutates_grad_output: bool = False
    # "forward", or "backward" for targets made by backward_target().
    mode: str = "forward"
    # Optional atol multiplier, atol_scale(**float64 inputs, **params) -> a
    # float or a tensor broadcastable to the output. Matmul-like kernels
    # round their products and partial sums, so their error grows with
    # sum_k |a_ik| * |b_kj| rather than with |out|: return that, and set
    # atol to the per-unit rounding the kernel is allowed (for example the
    # compute dtype's epsilon when weights are dequantized into it).
    # The string "output" scales atol by the largest finite magnitude of
    # each expected output instead: for kernels whose elements are sums that
    # cancel (attention and recurrent state updates), an element near zero
    # is only as accurate as the largest elements around it.
    atol_scale: Any = None
    # Optional underflow_slack(**float64 inputs, **params) -> float: extra
    # absolute error a forward output may have because the kernel's float32
    # intermediates fall below float32's smallest normal number and flush to
    # zero (or overflow the reciprocal that would scale them). For example,
    # attention whose sink logit exceeds every score by more than about 88
    # gives each key a weight below that number, so a correct kernel may
    # return 0 for an output of up to T * max|v| times it (issue 113).
    underflow_slack: Any = None
    # Regular expressions for errors that state a documented limit of the
    # kernel (for example "requires even K and V"). A case that raises one is
    # invalid, not a finding; any other exception still is.
    unsupported: tuple[str, ...] = ()
    # Upstream API named in issue titles and reproducers, when the wrapper
    # does not call it through a module-level import (default: detected).
    api: str = ""
    # Top-level package of that API, for the versions section of issues.
    api_package: str = ""

    def tolerance(self, dtype: torch.dtype) -> tuple[float, float]:
        if self.mode == "backward":
            if dtype in self.grad_tolerances:
                return self.grad_tolerances[dtype]
            return DEFAULT_GRAD_TOLERANCES.get(dtype, (1e-5, 1e-4))
        if dtype in self.tolerances:
            return self.tolerances[dtype]
        return DEFAULT_TOLERANCES.get(dtype, (1e-5, 1e-4))

    def differentiable_inputs(self) -> list[str]:
        if self.grad_inputs is not None:
            return list(self.grad_inputs)
        return [t.name for t in self.inputs if t.dtype is None or t.dtype.is_floating_point]


def backward_target(target: Target) -> Target:
    """The backward-pass target derived from a forward target."""
    return replace(
        target,
        name=f"{target.name}-backward",
        mode="backward",
        backward=False,
        description=(target.description + " (backward)").strip(),
    )


def with_backward_targets(targets: list[Target]) -> list[Target]:
    """Each target, followed by its backward target when it declares one."""
    out: list[Target] = []
    for t in targets:
        out.append(t)
        if t.backward and t.mode == "forward":
            out.append(backward_target(t))
    return out
