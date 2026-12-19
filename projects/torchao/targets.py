"""torchao (https://github.com/pytorch/ao) low-bit Triton kernels.

Quantization makes the answer inexact on purpose, so the oracles separate the
error the format allows from the error a bug adds:

- Matmuls with quantized weights take the integer codes, scales and zero
  points as fuzzed inputs. The float64 reference dequantizes them exactly, so
  the only allowed error is the kernel's own rounding: weights dequantized
  into the compute dtype and fp32 accumulation. That error grows with
  sum_k |a_ik * w_kj|, which is what atol is scaled by (Target.atol_scale).
- Quantizers return what their output means: the dequantized tensor
  (codes * scale), compared with the input, and the largest |code| in each
  block, which must be the float8 maximum (448) for any non-zero block. The
  dequantized tensor may be off by half a float8 step: relative 2^-4 for
  normal codes, and 2^-10 * scale absolute for subnormal ones.
"""

import torch

from gpu_kernel_fuzz import Dim, Params, Target, Tensor

from torchao.prototype.blockwise_fp8_inference.kernels import fp8_blockwise_act_quant
from torchao.prototype.blockwise_fp8_training import kernels as fp8_training
from torchao.prototype.hqq import pack_2xint4, triton_mixed_mm
from torchao.prototype.quantized_training import int8_mm as int8_mm_module
from torchao.quantization.quantize_.workflows.float8.kernels import _blockwise_fp8_gemm


def _import_mx_kernels():
    # mx_formats defines its Triton kernels only on a CUDA >= 12.8 (or ROCm)
    # build of PyTorch, and runs them only on SM100+ / MI350. The kernels are
    # plain Triton: define them on any build, and without a GPU take the
    # ROCm code path (IS_ROCM: an exact bit-manipulation RCEIL instead of the
    # cvt.rp.ue8m0x2 PTX), which the interpreter can run.
    import triton.language as tl
    import torchao.utils as utils

    build_check = utils._is_cuda_build_at_least
    utils._is_cuda_build_at_least = lambda *args: True
    try:
        from torchao.prototype.mx_formats import kernels
    finally:
        utils._is_cuda_build_at_least = build_check
    if not torch.cuda.is_available():
        kernels.IS_ROCM = tl.constexpr(True)
        kernels._triton_kernels_available_on_device = lambda: True
    return kernels


mx_kernels = _import_mx_kernels()
from torchao.float8.float8_training_tensor import LinearMMConfig  # noqa: E402
from torchao.prototype.float8nocompile.kernels import fp8_dynamic_tensorwise as fp8nc  # noqa: E402
from torchao.prototype.mx_formats.config import ScaleCalculationMode  # noqa: E402
from torchao.prototype.mx_formats.mx_tensor import to_mx  # noqa: E402
from torchao.prototype.mx_formats.utils import to_blocked  # noqa: E402

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448
EPS = fp8_training.EPS  # amax floor in the training quantizers

ROWS = Dim(min=1, max=128, hints=(1, 2, 8, 16, 17, 32, 64, 128))
COLS = Dim(min=1, max=1024, hints=(16, 32, 64, 128, 256, 512, 1024))
# Sizes that must be multiples of the quantization block or group (128).
K_BLOCKS = Dim(min=128, max=4096, choices=(128, 256, 384, 512, 640, 1024, 1152, 2048, 4096))
N_BLOCKS = Dim(min=128, max=1024, choices=(128, 256, 384, 512, 1024))

QUANT_VALUES = ("normal", "small", "large", "mixed_scale", "constant", "sparse")


def _abs_mm(a, b):
    return a.abs() @ b.abs()


# --- HQQ int4 x fp16/bf16 GEMM (W ~ (q - zero) * scale per K group) ----------
_hqq_group_params = Params(group_size=(32, 64, 128), signed=(False, True))


def _hqq_codes(q, signed):
    # q holds 4-bit codes 0..15. The kernel unpacks int8 nibbles with
    # arithmetic shifts, so signed int4 (-8..7) packed into int8 also works.
    return (q.to(torch.int16) - 8).to(torch.int8) if signed else q.to(torch.uint8)


def _hqq_groups(t, group_size):
    # Scales and zeros are drawn per K row; keep the first row of each group.
    g = t[::group_size]
    return g.contiguous() if t.is_contiguous() else g


def _hqq_dequant(q, scales, zeros, group_size, signed):
    codes = q.double() - 8 if signed else q.double()
    s = scales[::group_size].double().repeat_interleave(group_size, 0)
    z = zeros[::group_size].double().repeat_interleave(group_size, 0)
    return (codes - z) * s


def hqq_int4_mm(a, q, scales, zeros, group_size, signed):
    b = pack_2xint4(_hqq_codes(q, signed))
    return triton_mixed_mm(a, b, _hqq_groups(scales, group_size), _hqq_groups(zeros, group_size), group_size)


def hqq_int4_mm_ref(a, q, scales, zeros, group_size, signed):
    return a @ _hqq_dequant(q, scales, zeros, group_size, signed).to(a.dtype)


def hqq_int4_mm_scale(a, q, scales, zeros, group_size, signed):
    return _abs_mm(a, _hqq_dequant(q, scales, zeros, group_size, signed))


def hqq_int4_mm_t(a, q, scales, zeros, group_size, signed):
    b = pack_2xint4(_hqq_codes(q, signed))
    return triton_mixed_mm(
        a, b, _hqq_groups(scales, group_size), _hqq_groups(zeros, group_size), group_size, transposed=True
    )


def hqq_int4_mm_t_ref(a, q, scales, zeros, group_size, signed):
    return a @ _hqq_dequant(q, scales, zeros, group_size, signed).to(a.dtype).T


def hqq_int4_mm_t_scale(a, q, scales, zeros, group_size, signed):
    return _abs_mm(a, _hqq_dequant(q, scales, zeros, group_size, signed).T)


# Weights are dequantized in the compute dtype: (q - z) and * s each round,
# so about two units of roundoff per product; output rounding goes in rtol.
HQQ_TOL = {torch.float16: (2.5e-3, 1e-3), torch.bfloat16: (2e-2, 8e-3)}
HQQ_INPUTS = [
    Tensor("q", ("K", "N"), dtype=torch.uint8, int_range=(0, 16)),
    Tensor("scales", ("K", "N"), values="positive"),
    Tensor("zeros", ("K", "N")),
]


# --- int8 x int8 GEMM with row and column scales -------------------------------
def int8_mm(A, B, row_scale, col_scale, scalar_col_scale):
    col = col_scale[:1].contiguous() if scalar_col_scale else col_scale.contiguous()
    row = row_scale.contiguous()
    if A.is_cuda:
        return int8_mm_module.scaled_int8_mm(A, B, row, col)
    # The custom op only has a CUDA registration; call that implementation
    # (it only launches the Triton kernel) directly on CPU.
    return int8_mm_module.scaled_int8_mm_cuda(A, B, row, col)


def int8_mm_ref(A, B, row_scale, col_scale, scalar_col_scale):
    col = col_scale[:1] if scalar_col_scale else col_scale
    return (A.double() @ B.double()) * row_scale[:, None] * col[None, :]


# --- float8 blockwise quantizers ------------------------------------------------
_block_params = Params(block_size=(64, 128, 256))


def _rows_of_blocks(t, block_size):
    return t.reshape(t.shape[0], t.shape[1] // block_size, block_size)


def _quant_outputs_1d(y, s, block_size):
    """(dequantized, largest |code| per block) for 1 x block_size groups."""
    codes = _rows_of_blocks(y.double(), block_size)
    deq = (codes * s.double()[..., None]).reshape(y.shape)
    return deq, codes.abs().amax(-1)


def _quant_ref_1d(x, block_size, eps):
    blocks = _rows_of_blocks(x, block_size)
    amax = blocks.abs().amax(-1)
    util = torch.where(amax > 0, torch.full_like(amax, FP8_MAX), torch.zeros_like(amax))
    return x, util


def _quant_scale_1d(x, block_size, eps):
    amax = _rows_of_blocks(x, block_size).abs().amax(-1).clamp_min(eps)
    scale = (amax / FP8_MAX)[..., None].expand(-1, -1, block_size).reshape(x.shape)
    return scale, 1.0


def fp8_act_quant(x, block_size):
    y, s = fp8_blockwise_act_quant(x, block_size)
    return _quant_outputs_1d(y, s, block_size)


def fp8_act_quant_ref(x, block_size):
    return _quant_ref_1d(x, block_size, 0.0)


def fp8_act_quant_scale(x, block_size):
    return _quant_scale_1d(x, block_size, 0.0)


def fp8_act_quant_lhs(x, block_size):
    y, s = fp8_training.triton_fp8_blockwise_act_quant_lhs(x, block_size)
    return _quant_outputs_1d(y, s, block_size)


def fp8_act_quant_lhs_ref(x, block_size):
    return _quant_ref_1d(x, block_size, EPS)


def fp8_act_quant_lhs_scale(x, block_size):
    return _quant_scale_1d(x, block_size, EPS)


def _tiles(t, b):
    m, n = t.shape
    return t.reshape(m // b, b, n // b, b)


def fp8_weight_quant_rhs(w):
    y, s = fp8_training.triton_fp8_blockwise_weight_quant_rhs(w, 128)
    codes = _tiles(y.double(), 128)
    deq = (codes * s.double()[:, None, :, None]).reshape(w.shape)
    return deq, codes.abs().amax(dim=(1, 3))


def fp8_weight_quant_rhs_ref(w):
    amax = _tiles(w, 128).abs().amax(dim=(1, 3))
    return w, torch.where(amax > 0, torch.full_like(amax, FP8_MAX), torch.zeros_like(amax))


def fp8_weight_quant_rhs_scale(w):
    amax = _tiles(w, 128).abs().amax(dim=(1, 3)).clamp_min(EPS) / FP8_MAX
    scale = amax.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return scale, 1.0


# Half a float8 e4m3 step: 2^-4 relative for normal codes; 2^-10 (half the
# smallest subnormal, 2^-9) absolute, times the block scale, for the rest.
QUANT_TOL = {dt: (2.0**-10, 2.0**-4) for dt in (torch.float32, torch.float16, torch.bfloat16)}


# --- float8 blockwise GEMMs (DeepSeek-V3 style) ----------------------------------
def _fp8(t):
    return t.to(FP8)


def _every(t, step0, step1):
    return t[::step0, ::step1].contiguous()


def fp8_blockwise_gemm(a, b, a_scale, b_scale):
    # a: (M, K) activations with one scale per 1 x 128 block; b: (N, K)
    # weights with one scale per 128 x 128 block. K and N need not be
    # multiples of 128: the last block is partial.
    return _blockwise_fp8_gemm(
        _fp8(a).contiguous(), _every(a_scale, 1, 128), _fp8(b).contiguous(), _every(b_scale, 128, 128)
    )


def _fp8_gemm_operands(a, b, a_scale, b_scale):
    k = a.shape[1]
    a_s = a_scale[:, ::128].repeat_interleave(128, 1)[:, :k]
    b_s = b_scale[::128, ::128].repeat_interleave(128, 0).repeat_interleave(128, 1)[: b.shape[0], :k]
    return _fp8(a).double() * a_s, _fp8(b).double() * b_s


def fp8_blockwise_gemm_ref(a, b, a_scale, b_scale):
    ea, eb = _fp8_gemm_operands(a, b, a_scale, b_scale)
    return ea @ eb.T


def fp8_blockwise_gemm_scale(a, b, a_scale, b_scale):
    ea, eb = _fp8_gemm_operands(a, b, a_scale, b_scale)
    return _abs_mm(ea, eb.T)


def _col_major(t):
    # t.t().contiguous().t() keeps odd strides on size-1 dims (torch counts
    # them as contiguous), which torchao's layout asserts reject.
    out = torch.empty_strided(t.shape, (1, t.shape[0]), dtype=t.dtype, device=t.device)
    return out.copy_(t)


def fp8_gemm_1x128_128x128(a, b, a_scale, b_scale):
    # The training GEMM: a row-major (M, K), b column-major (K, N), and
    # column-major scale tensors, as torchao's quantizers produce them.
    a8 = _fp8(a).contiguous()
    b8 = _col_major(_fp8(b))
    a_s = _col_major(a_scale[:, ::128])
    b_s = _col_major(b_scale[::128, ::128])
    return fp8_training.triton_fp8_gemm_1x128_128x128(a8, b8, a_s, b_s, 128, torch.float32)


def _fp8_gemm_1x128_operands(a, b, a_scale, b_scale):
    a_s = a_scale[:, ::128].repeat_interleave(128, 1)
    b_s = b_scale[::128, ::128].repeat_interleave(128, 0).repeat_interleave(128, 1)
    return _fp8(a).double() * a_s, _fp8(b).double() * b_s


def fp8_gemm_1x128_128x128_ref(a, b, a_scale, b_scale):
    ea, eb = _fp8_gemm_1x128_operands(a, b, a_scale, b_scale)
    return ea @ eb


def fp8_gemm_1x128_128x128_scale(a, b, a_scale, b_scale):
    ea, eb = _fp8_gemm_1x128_operands(a, b, a_scale, b_scale)
    return _abs_mm(ea, eb)


# fp32 accumulation of exact fp8 products; bf16 (inference) or fp32
# (training) output rounding goes in rtol.
FP8_GEMM_TOL = {dt: (1e-5, 8e-3) for dt in (torch.float32, torch.bfloat16)}
FP8_GEMM_F32_TOL = {dt: (1e-5, 1e-5) for dt in (torch.float32, torch.bfloat16)}


# --- MX (OCP microscaling) float8: e4m3 codes with one e8m0 scale per 32 -------
# The kernels are compared with torchao's own PyTorch quantizer (to_mx), which
# defines the format: the same e4m3 codes and the same scale bytes. Outputs are
# the codes as numbers and the scale bytes as integers.
def _mx_cols(x, block):
    n = x.shape[-1] // block * block
    if n == 0:
        raise ValueError(f"columns must be divisible by inner block size ({block})")
    return x[:, :n].to(torch.bfloat16).contiguous()


def mxfp8_quantize_dim0(x, block, mode):
    y, s = mx_kernels.triton_to_mxfp8_dim0(_mx_cols(x, block), block, mode)
    return y.float(), s.view(torch.uint8).float()


def mxfp8_quantize_dim0_ref(x, block, mode):
    s, y = to_mx(_mx_cols(x, block), FP8, block, scaling_mode=ScaleCalculationMode[mode.upper()])
    return y.float(), s.view(torch.uint8).float().reshape(y.shape[0], -1)


def _mx_tiles(x):
    # The dim1 kernel takes only whole 128 x 128 tiles (documented).
    r, c = x.shape[0] // 128 * 128, x.shape[1] // 128 * 128
    if r == 0 or c == 0:
        raise ValueError("unsupported: rows and columns must be multiples of 128")
    return x[:r, :c].to(torch.bfloat16).contiguous()


def mxfp8_quantize_dim1(x, mode):
    y, s = mx_kernels.triton_to_mxfp8_dim1(_mx_tiles(x), 32, mode)
    return y.float(), s.view(torch.uint8).float().reshape(y.shape[1], -1)


def mxfp8_quantize_dim1_ref(x, mode):
    y, s = mx_kernels.triton_to_mxfp8_dim1_reference(_mx_tiles(x), 32, ScaleCalculationMode[mode.upper()])
    return y.float(), s.view(torch.uint8).float().reshape(y.shape[1], -1)


def mxfp8_dequantize_dim0(x, out_dtype):
    s, y = to_mx(_mx_cols(x, 32), FP8, 32)
    # Callers pass the scale bytes as uint8 (mxfp8_grouped_mm views them so):
    # the op's .to(torch.uint8) would convert e8m0 values, not reinterpret them.
    scale = s.view(torch.uint8).reshape(y.shape[0], -1)
    return mx_kernels.triton_mxfp8_dequant_dim0(y, scale, getattr(torch, out_dtype), 32)


def mxfp8_dequantize_dim0_ref(x, out_dtype):
    s, y = to_mx(_mx_cols(x, 32), FP8, 32)
    # e8m0 byte b is 2^(b - 127); 255 is NaN.
    b = s.view(torch.uint8).reshape(y.shape[0], -1).double()
    scale = torch.where(b == 255, float("nan"), torch.exp2(b - 127)).repeat_interleave(32, dim=1)
    return (y.double() * scale).to(getattr(torch, out_dtype))


def mx_scale_swizzle(scales):
    # Scale bytes from the fuzzed values' bit patterns.
    s = scales.float().view(torch.int32).remainder(256).to(torch.uint8)
    return mx_kernels.triton_mx_block_rearrange(s.view(torch.float8_e8m0fnu)).view(torch.uint8).flatten().float()


def mx_scale_swizzle_ref(scales):
    s = scales.float().view(torch.int32).remainder(256).to(torch.uint8)
    return to_blocked(s).float()


MX_DIMS = {"M": ROWS, "N": Dim(min=1, max=1024, hints=(32, 64, 96, 128, 256, 1024))}
MX_TILE_DIMS = {
    "M": Dim(min=128, max=512, choices=(128, 256, 384, 512)),
    "N": Dim(min=128, max=512, choices=(128, 256, 512)),
}
SWIZZLE_DIMS = {"M": Dim(min=1, max=512, hints=(1, 127, 128, 129, 256, 512)), "N": Dim(min=1, max=64, hints=(1, 3, 4, 5, 8, 64))}
# Codes and scale bytes match exactly; only the dequantized output rounds.
EXACT_TOL = {dt: (0.0, 0.0) for dt in (torch.float32, torch.float16, torch.bfloat16)}


# --- float8nocompile: tensorwise dynamic float8 casts for training ----------------
# One scale for the whole tensor (fp8 max / amax, found with an atomic max or
# a two-pass reduction), and the codes written row-major, column-major,
# transposed, or two layouts at once. Outputs are the codes in the logical
# order the variant names (the transposed variants hold x.T) and the scale.
FP8NC_VARIANTS = {
    "row_major": (False,),
    "row_major_t": (True,),
    "col_major": (False,),
    "col_major_t": (True,),
    "row_and_col_major": (False, False),
    "row_major_t_and_non_t": (False, True),
    "col_major_t_and_non_t": (False, True),
}


def fp8_tensorwise_cast(x, variant, fp8_dtype, algo):
    fn = getattr(fp8nc, f"hp_to_fp8_{variant}")
    out = fn(x.contiguous(), getattr(torch, fp8_dtype), LinearMMConfig(), algo=fp8nc.KernelAlgorithm(algo))
    outs = out if isinstance(out, tuple) else (out,)
    return tuple(o._data.float() for o in outs) + (outs[0]._scale.reshape(1),)


def fp8_tensorwise_cast_ref(x, variant, fp8_dtype, algo):
    dt = getattr(torch, fp8_dtype)
    fmax = torch.finfo(dt).max
    xf = x.float()
    scale = (fmax / xf.abs().max().clamp(min=fp8nc.EPS)).float() if x.numel() else torch.tensor(fmax / fp8nc.EPS)
    y = (xf * scale).clamp(-fmax, fmax).to(dt).float()
    return tuple(y.T if t else y for t in FP8NC_VARIANTS[variant]) + (scale.reshape(1),)

TARGETS = [
    Target(
        "hqq_int4_mm",
        hqq_int4_mm,
        hqq_int4_mm_ref,
        [Tensor("a", ("M", "K"))] + HQQ_INPUTS,
        {"M": ROWS, "K": K_BLOCKS, "N": COLS},
        dtypes=[torch.float16, torch.bfloat16],
        tolerances=HQQ_TOL,
        params=_hqq_group_params,
        atol_scale=hqq_int4_mm_scale,
        description="int4 weight (packed 2 per byte, groupwise scale and zero) x fp16/bf16 activation GEMM",
        api="triton_mixed_mm",
    ),
    Target(
        "hqq_int4_mm_transposed",
        hqq_int4_mm_t,
        hqq_int4_mm_t_ref,
        [Tensor("a", ("M", "N"))] + HQQ_INPUTS,
        {"M": ROWS, "K": K_BLOCKS, "N": COLS},
        dtypes=[torch.float16, torch.bfloat16],
        tolerances=HQQ_TOL,
        params=_hqq_group_params,
        atol_scale=hqq_int4_mm_t_scale,
        description="hqq_int4_mm with transposed=True: (M x N) @ dequant(W)^T",
        api="triton_mixed_mm(transposed=True)",
    ),
    Target(
        "int8_mm",
        int8_mm,
        int8_mm_ref,
        [
            Tensor("A", ("M", "K"), dtype=torch.int8, int_range=(-128, 128)),
            Tensor("B", ("K", "N"), dtype=torch.int8, int_range=(-128, 128)),
            Tensor("row_scale", ("M",), values="positive"),
            Tensor("col_scale", ("N",), values="positive"),
        ],
        {"M": ROWS, "K": Dim(min=1, max=4096), "N": COLS},
        # The int32 accumulation is exact; only the two scale multiplies and
        # the output cast round.
        tolerances={torch.float32: (1e-30, 1e-6), torch.float16: (1e-30, 1.5e-3), torch.bfloat16: (1e-30, 1.2e-2)},
        params=Params(scalar_col_scale=(False, False, False, True)),
        description="int8 x int8 -> int32 GEMM, scaled by per-row and per-column (or scalar) scales",
        api="scaled_int8_mm",
    ),
    Target(
        "fp8_act_quant",
        fp8_act_quant,
        fp8_act_quant_ref,
        [Tensor("x", ("M", "K"))],
        {"M": ROWS, "K": Dim(min=256, max=4096, choices=(256, 512, 768, 1024, 2048, 4096))},
        tolerances=QUANT_TOL,
        values=QUANT_VALUES,
        params=_block_params,
        atol_scale=fp8_act_quant_scale,
        description="float8 e4m3 activation quantization, one scale per 1 x block_size group (inference)",
    ),
    Target(
        "fp8_act_quant_lhs",
        fp8_act_quant_lhs,
        fp8_act_quant_lhs_ref,
        [Tensor("x", ("M", "K"))],
        {"M": ROWS, "K": Dim(min=256, max=4096, choices=(256, 512, 768, 1024, 2048, 4096))},
        tolerances=QUANT_TOL,
        values=QUANT_VALUES,
        params=_block_params,
        atol_scale=fp8_act_quant_lhs_scale,
        description="float8 e4m3 activation quantization for training, 1 x block_size groups",
        api="triton_fp8_blockwise_act_quant_lhs",
    ),
    Target(
        "fp8_weight_quant_rhs",
        fp8_weight_quant_rhs,
        fp8_weight_quant_rhs_ref,
        [Tensor("w", ("K", "N"))],
        {"K": N_BLOCKS, "N": N_BLOCKS},
        tolerances=QUANT_TOL,
        values=QUANT_VALUES,
        atol_scale=fp8_weight_quant_rhs_scale,
        description="float8 e4m3 weight quantization for training, 128 x 128 blocks",
        api="triton_fp8_blockwise_weight_quant_rhs",
    ),
    Target(
        "fp8_blockwise_gemm",
        fp8_blockwise_gemm,
        fp8_blockwise_gemm_ref,
        [
            Tensor("a", ("M", "K")),
            Tensor("b", ("N", "K")),
            Tensor("a_scale", ("M", "K"), values="positive"),
            Tensor("b_scale", ("N", "K"), values="positive"),
        ],
        {"M": ROWS, "K": Dim(min=1, max=2048, hints=(64, 127, 128, 129, 256, 384, 1024)), "N": COLS},
        dtypes=[torch.float32, torch.bfloat16],
        tolerances=FP8_GEMM_TOL,
        atol_scale=fp8_blockwise_gemm_scale,
        description="float8 x float8 GEMM with 1x128 activation and 128x128 weight scales, bf16 output (inference)",
        api="blockwise_fp8_gemm",
    ),
    Target(
        "fp8_gemm_1x128_128x128",
        fp8_gemm_1x128_128x128,
        fp8_gemm_1x128_128x128_ref,
        [
            Tensor("a", ("M", "K")),
            Tensor("b", ("K", "N")),
            Tensor("a_scale", ("M", "K"), values="positive"),
            Tensor("b_scale", ("K", "N"), values="positive"),
        ],
        {"M": ROWS, "K": K_BLOCKS, "N": N_BLOCKS},
        dtypes=[torch.float32, torch.bfloat16],
        tolerances=FP8_GEMM_F32_TOL,
        atol_scale=fp8_gemm_1x128_128x128_scale,
        description="float8 x float8 GEMM with 1x128 / 128x128 scales, fp32 output (training)",
        api="triton_fp8_gemm_1x128_128x128",
    ),
    Target(
        "mxfp8_quantize_dim0",
        mxfp8_quantize_dim0,
        mxfp8_quantize_dim0_ref,
        [Tensor("x", ("M", "N"))],
        MX_DIMS,
        dtypes=[torch.bfloat16],
        tolerances=EXACT_TOL,
        params=Params(block=(32, 16), mode=("rceil", "floor")),
        noncontiguous=False,
        unsupported=(r"divisible by inner block size",),
        description="bf16 -> MX float8 (e4m3 codes, e8m0 scale per 32 along rows)",
        api="triton_to_mxfp8_dim0",
    ),
    Target(
        "mxfp8_quantize_dim1",
        mxfp8_quantize_dim1,
        mxfp8_quantize_dim1_ref,
        [Tensor("x", ("M", "N"))],
        MX_TILE_DIMS,
        dtypes=[torch.bfloat16],
        tolerances=EXACT_TOL,
        params=Params(mode=("rceil", "floor")),
        noncontiguous=False,
        description="bf16 -> MX float8 along columns, written column-major",
        api="triton_to_mxfp8_dim1",
    ),
    Target(
        "mxfp8_dequantize_dim0",
        mxfp8_dequantize_dim0,
        mxfp8_dequantize_dim0_ref,
        [Tensor("x", ("M", "N"))],
        MX_DIMS,
        dtypes=[torch.bfloat16],
        params=Params(out_dtype=("bfloat16", "float32")),
        noncontiguous=False,
        unsupported=(r"divisible by inner block size",),
        api="triton_mxfp8_dequant_dim0",
    ),
    Target(
        "mx_scale_swizzle",
        mx_scale_swizzle,
        mx_scale_swizzle_ref,
        [Tensor("scales", ("M", "N"), dtype=torch.float32)],
        SWIZZLE_DIMS,
        dtypes=[torch.float32],
        tolerances=EXACT_TOL,
        noncontiguous=False,
        description="MX scale bytes rearranged into the cuBLAS block-scaling layout",
        api="triton_mx_block_rearrange",
    ),
    Target(
        "fp8_tensorwise_cast",
        fp8_tensorwise_cast,
        fp8_tensorwise_cast_ref,
        [Tensor("x", ("M", "N"))],
        {"M": ROWS, "N": COLS},
        tolerances=EXACT_TOL,
        params=Params(
            variant=tuple(FP8NC_VARIANTS),
            fp8_dtype=("float8_e4m3fn", "float8_e5m2"),
            algo=("atomic_max", "reduction"),
        ),
        noncontiguous=False,
        description="float8nocompile tensorwise dynamic cast, 7 output layouts",
        api="hp_to_fp8_row_major",
    ),
]
