"""Target specifications: what a kernel accepts and how to check it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

# Default (atol, rtol) when comparing a kernel against a float64 reference.
DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-10, 1e-10),
    torch.float32: (1e-5, 1e-4),
    torch.float16: (1e-3, 1e-2),
    torch.bfloat16: (1e-2, 2e-2),
}

# Value distributions the generator knows how to produce.
VALUE_DISTRIBUTIONS = ("normal", "small", "large", "mixed_scale", "constant")


@dataclass(frozen=True)
class Dim:
    """A symbolic dimension shared by one or more tensor arguments.

    `hints` are block sizes the generator aims at and around (hint - 1, hint,
    hint + 1), because tail-masking and tiling bugs live at those edges.
    """

    min: int = 1
    max: int = 2048
    hints: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


@dataclass(frozen=True)
class Tensor:
    """A tensor argument, described by the symbolic dims of its shape."""

    name: str
    dims: tuple[str, ...]
    # If set, this argument always uses this dtype instead of the case dtype
    # (for example int64 indices or a float32 weight).
    dtype: Optional[torch.dtype] = None
    # Value distribution override for this argument ("positive" is allowed
    # here for arguments such as variances or scales).
    values: Optional[str] = None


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
    # Optional scalar parameters, drawn per case: params(rng) -> dict.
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

    def tolerance(self, dtype: torch.dtype) -> tuple[float, float]:
        if dtype in self.tolerances:
            return self.tolerances[dtype]
        return DEFAULT_TOLERANCES.get(dtype, (1e-5, 1e-4))
