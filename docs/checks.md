# Checks and oracles

The README lists every check. This page covers the oracles that need more than a float64 comparison with fixed tolerances.

## Backward passes

A target declared with `backward=True` gets a second target,
`<name>-backward`. Each case runs the kernel with autograd on its
floating-point inputs (or `grad_inputs`), feeds a random upstream gradient
drawn from the case's seed and value distribution (rounded to the output
dtype), and compares every input gradient, weights included, against
float64 autograd through the target's `reference` on the same values. It
also checks the NaN/inf pattern, that neither the inputs nor the upstream
gradient were overwritten (`mutates_grad_output=True` allows the latter),
and that two runs give bitwise-identical gradients.

Gradients get their own tolerances (`grad_tolerances`, default
`DEFAULT_GRAD_TOLERANCES`) with atol scaled by the largest upstream or
expected gradient magnitude, because gradient elements are sums that cancel.
A gradient that misses those bounds still passes if its error is at most 2x
that of PyTorch's own autograd through the reference in the case dtype:
backward kernels inherit the rounding of the low-precision activations they
save, and that is not a bug. Shrinking, the corpus and interpreter coverage
treat backward targets like any other target, so their backward kernels show
up in coverage and drop off the "never launched" list.

## Quantized kernels

Low-bit kernels are inexact by design, so their oracles separate the error the
format allows from the error a bug adds (see `projects/torchao/targets.py`
and `projects/gemlite/targets.py`):

- **Quantized-weight matmuls** take the integer codes (`Tensor(...,
  dtype=torch.uint8, int_range=(0, 16))`), scales and zero points as fuzzed
  inputs, so the float64 reference dequantizes them exactly. What remains is
  the kernel's own rounding (weights dequantized into fp16/bf16, fp32
  accumulation), which grows with `sum_k |a_ik * w_kj|`, not with `|out|`.
  `Target.atol_scale` returns that per output element and atol becomes a
  per-unit roundoff budget.
- **Quantizers** return what their output means: the dequantized tensor
  (codes x scale), compared with the input to within half a float8 step
  (2^-4 relative, or 2^-10 x the block scale for subnormal codes), and the
  largest |code| per block, which must be the float8 maximum for any
  non-zero block.
- `values="sparse"` makes half the rows all zero (padding tokens, ReLU
  outputs), which is where scale = amax / 448 divides by zero.
- `Dim(choices=...)` keeps sizes that must be multiples of the group or block
  size on legal values through sampling, mutation and shrinking.

A result within tolerance of the dtype's overflow threshold may round to the
largest finite value or to inf; either is accepted.
