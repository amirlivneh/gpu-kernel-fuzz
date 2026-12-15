"""GemLite (https://github.com/dropbox/gemlite) low-bit Triton GEMM/GEMV kernels.

Each target packs a weight-only quantized linear layer (1, 2, 4 or 8-bit codes,
groupwise scales and zero points, fp16 or bf16 activations) with GemLite's own
packer and runs one of its five kernel families. The codes, scales and zero
points are fuzzed inputs, so the float64 reference dequantizes them exactly:
W[n, k] = (q[n, k] - zero[n, g]) * scale[n, g], out = x @ W^T.

GemLite folds the zero point into an offset (-zero * scale) and dequantizes in
the activation dtype, so each product may carry a few units of roundoff
relative to |q * scale| + |zero * scale|, accumulated over K. atol is scaled
by sum_k |x| * (|q * scale| + |zero * scale|) (Target.atol_scale), and the
output rounding goes in rtol.
"""

import types

import torch

from gpu_kernel_fuzz import Dim, Params, Target, Tensor


def load_gemlite():
    """Import GemLite, on a CPU-only machine too (Triton interpreter).

    GemLite reads the compute capability and SM count at import time and keeps
    per-GPU lookup tables indexed by device index. Without a GPU, A100 values
    are reported (selecting GemLite's a100 tuning configs) and the GEMV table
    is made indexable by a CPU tensor's device index (None). Kept as one
    function so standalone reproducers carry it along.
    """
    if not torch.cuda.is_available():
        props = types.SimpleNamespace(name="NVIDIA A100-SXM4-80GB", multi_processor_count=108, major=8, minor=0)
        torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
        torch.cuda.get_device_properties = lambda *a, **k: props
    import gemlite
    import gemlite.triton_kernels.gemv_kernels as gemv_kernels

    if not torch.cuda.is_available() and not getattr(gemv_kernels, "_cpu_table", False):

        class CpuIndexed(list):
            def __getitem__(self, i):
                return list.__getitem__(self, 0 if i is None else i)

        fp4 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
        gemv_kernels.fp4_mapping = CpuIndexed([torch.tensor(fp4, dtype=torch.int8)])
        gemv_kernels._cpu_table = True
    return gemlite


load_gemlite()

ROWS = Dim(min=1, max=128, hints=(1, 2, 8, 16, 17, 32, 33, 64, 128))
ONE_ROW = Dim(min=1, max=1, hints=(1,))
# in_features must be a multiple of 32 and of the group size.
K = Dim(min=128, max=4096, choices=(128, 256, 384, 512, 640, 1024, 2048, 4096))
N = Dim(min=1, max=2048, hints=(16, 32, 64, 128, 256, 512, 1024, 2048))


_params = Params(
    nbits=(1, 2, 4, 8),
    group_size=(32, 64, 128),
    # fma_mode=True stores -zero * scale (GemLite's default); False
    # stores the zero point and computes (q - zero) * scale.
    fma_mode=(True, True, True, False),
)


def _codes(q, nbits):
    return q & ((1 << nbits) - 1)


def _groups(t, group_size):
    return t[:, ::group_size]


def _dequant_terms(q, scales, zeros, nbits, group_size):
    s = _groups(scales, group_size).double().repeat_interleave(group_size, 1)
    z = _groups(zeros, group_size).double().repeat_interleave(group_size, 1)
    return _codes(q, nbits).double() * s, z * s


def gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, dtype):
    """A GemLiteLinearTriton layer packed from 0..2^nbits-1 codes, scales and zeros."""
    gemlite = load_gemlite()
    n, k = q.shape
    dt = {torch.float16: gemlite.DType.FP16, torch.bfloat16: gemlite.DType.BF16}[dtype]
    layer = gemlite.GemLiteLinearTriton(nbits, group_size, k, n, input_dtype=dt, output_dtype=dt)
    return layer.pack(
        (q & ((1 << nbits) - 1)).to(torch.uint8).contiguous(),
        scales[:, ::group_size].contiguous(),
        zeros[:, ::group_size].contiguous(),
        fma_mode=fma_mode,
    )


def gemm(x, q, scales, zeros, nbits, group_size, fma_mode):
    return gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, x.dtype).forward_manual(x, "GEMM")


def gemm_splitk(x, q, scales, zeros, nbits, group_size, fma_mode):
    return gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, x.dtype).forward_manual(x, "GEMM_SPLITK")


def gemv(x, q, scales, zeros, nbits, group_size, fma_mode):
    return gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, x.dtype).forward_manual(x, "GEMV")


def gemv_splitk(x, q, scales, zeros, nbits, group_size, fma_mode):
    return gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, x.dtype).forward_manual(x, "GEMV_SPLITK")


def gemv_revsplitk(x, q, scales, zeros, nbits, group_size, fma_mode):
    return gemlite_linear(q, scales, zeros, nbits, group_size, fma_mode, x.dtype).forward_manual(x, "GEMV_REVSPLITK")


def reference(x, q, scales, zeros, nbits, group_size, fma_mode):
    qs, zs = _dequant_terms(q, scales, zeros, nbits, group_size)
    return x @ (qs - zs).to(x.dtype).T


def error_scale(x, q, scales, zeros, nbits, group_size, fma_mode):
    qs, zs = _dequant_terms(q, scales, zeros, nbits, group_size)
    return x.abs() @ (qs.abs() + zs.abs()).T


TOLERANCES = {torch.float16: (3e-3, 1e-3), torch.bfloat16: (2.5e-2, 8e-3)}

INPUTS = [
    Tensor("x", ("M", "K")),
    Tensor("q", ("N", "K"), dtype=torch.uint8, int_range=(0, 256)),
    Tensor("scales", ("N", "K"), values="positive"),
    Tensor("zeros", ("N", "K"), values="positive"),
]


def _target(kernel, matmul_type, rows, description):
    return Target(
        kernel.__name__,
        kernel,
        reference,
        INPUTS,
        {"M": rows, "K": K, "N": N},
        dtypes=[torch.float16, torch.bfloat16],
        tolerances=TOLERANCES,
        params=_params,
        atol_scale=error_scale,
        description=description,
        api=f"GemLiteLinearTriton.forward_manual(x, '{matmul_type}')",
        api_package="gemlite",
    )


TARGETS = [
    _target(gemm, "GEMM", ROWS, "A16Wn GEMM (1/2/4/8-bit weights, groupwise scale and zero)"),
    _target(gemm_splitk, "GEMM_SPLITK", ROWS, "A16Wn split-K GEMM"),
    # GemLite only dispatches its GEMV kernels for a single row.
    _target(gemv, "GEMV", ONE_ROW, "A16Wn GEMV (one activation row)"),
    _target(gemv_splitk, "GEMV_SPLITK", ONE_ROW, "A16Wn split-K GEMV"),
    _target(gemv_revsplitk, "GEMV_REVSPLITK", ONE_ROW, "A16Wn reverse split-K GEMV"),
]
