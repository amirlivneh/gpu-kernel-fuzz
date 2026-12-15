# Checks and oracles

The README lists every check. This page covers the oracles that need more than a float64 comparison with fixed tolerances.

## Memory and race checks

Under the CPU interpreter every `tl.load`, `tl.store` and atomic operation
of a launch is checked (`gpu_kernel_fuzz/memcheck.py`). The values can be
correct while the access is not, so these checks need no reference.

- **`out_of_bounds`**: an unmasked or wrongly masked lane touches memory
  outside every tensor the launch was given. The bound is the view the caller
  passed, not its storage: a kernel that reads the padding of a strided input
  is reported. On a GPU such a read returns a neighbour's data or faults.
  The bad lanes are masked off so the case continues.
- **`data_race`**: two programs of one launch store different values to the
  same element, or one program loads an element another one stores. Atomic
  operations are exempt. The interpreter runs programs one after another, so
  a race never shows up in the values there.

The report names the kernel, the source line, the nearest tensor argument and
the program id. Reproducers for these findings import `gpu_kernel_fuzz` for
the checker.

## Input views and value classes

`layout` stays `contiguous` or `padded`. A padded case also has a `view`:
row padding (the default), `poison` (row padding filled with NaN, so a kernel
that reads the gap fails loudly), `offset` (the data starts inside its
storage), `strided` (every second column) or `transposed`. The shrinker first
retries a failure with the default view, so one stride bug keeps one
signature. A kernel that refuses such an input with an error about
contiguity, or a failed assertion, is skipped and not reported.

Value classes beyond `normal`, `small`, `large`, `mixed_scale` and
`constant`: `zeros`, `tiny` (subnormal range), `peaked` (one dominant element
per row) and `ties` (few distinct values, so maxima and sort orders tie).
A target lists the classes that are legal for it with `values=`.

## Restricted input domains and differential references

Some arguments only make sense in a range: log-space decay gates are at most
zero, mixing rates lie in [0, 1], delta-rule keys have unit norm. `Tensor(...,
map="log_sigmoid" | "sigmoid" | "unit_norm")` applies that function to the
drawn values before they are rounded to the case dtype, so every value class
still reaches the argument (a `peaked` gate is a gate that is fully open or
fully shut) and the kernel and the reference get the same rounded numbers.

A reference can be another implementation of the same op instead of a formula.
The flash-linear-attention sequence targets compare each chunked,
fused-chunk, fused-recurrent and parallel kernel with fla's own `naive_`
function for that op, over the kernel's settings: initial and final states,
state layout, reversed recurrences, in-kernel normalization and packed
variable-length batches (`cu_seqlens`, checked one sequence at a time).
Elements of such outputs are sums that cancel, so these targets set
`atol_scale="output"`: atol is relative to the largest finite element of each
expected output, never below a few steps of the output dtype's subnormal
spacing.

`Target(unsupported=(r"requires even K and V",))` lists errors that state a
documented limit of the kernel. A case that raises one is invalid, not a
finding; any other exception still is.

## Kernel inventory

The report counts the `@triton.jit` functions in the packages a project's
targets launch from and marks the ones a case ran ("23 of 104 kernels ran").
The never-run list is the to-do list for new targets. `project.yaml` can
exclude paths or add roots: `kernels: {exclude: ["_ascend"], roots: [...]}`.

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
