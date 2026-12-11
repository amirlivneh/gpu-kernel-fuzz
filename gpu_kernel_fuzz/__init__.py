"""gpu-kernel-fuzz: continuous fuzzing of open-source GPU kernels."""

from .spec import DEFAULT_TOLERANCES, Dim, Target, Tensor

__all__ = ["DEFAULT_TOLERANCES", "Dim", "Target", "Tensor"]
__version__ = "0.1.0"
