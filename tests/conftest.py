import os

# Must be set before Triton is imported so kernels run on CPU without a GPU.
os.environ.setdefault("TRITON_INTERPRET", "1")

from gpu_kernel_fuzz.interpreter_compat import install  # noqa: E402

install()
