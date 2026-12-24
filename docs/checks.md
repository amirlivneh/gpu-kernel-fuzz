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

Under the CPU interpreter the report also gives each kernel that ran its
line coverage: how many of its statement lines any case ran, least covered
first. A kernel at 60% has branches (a constexpr flag, a tail loop, a
varlen path) that no case took, which is where a new setting or size helps.
`findings.json` keeps the lines each target ran (`kernel_line_hits`) and
the merged counts (`inventory.line_coverage`).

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
A gradient that misses those bounds still passes if its error is at most 4x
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

## Rounding noise

Before a numeric mismatch becomes a finding, the oracle asks whether a correct
kernel could have produced it. Each rule below removed a class of issues that
were rounding noise, not bugs:

- **Same-dtype reference.** Forward outputs, like gradients, pass if their
  max error is at most 4x (`SAME_DTYPE_ERROR_FACTOR`) that of the reference
  evaluated in the case dtype on CPU. A kernel that sums in another order is
  routinely a few times worse than eager PyTorch. For gradients, the
  reference's error is its worst over the case's inputs and 4 nearby inputs
  (`SAME_DTYPE_NEIGHBORS`, each floating element moved by up to one step of
  its dtype), each against the float64 reference on the same inputs. Where a
  gradient is a sum of large terms that cancel, PyTorch's error at one input
  is luck: in issue 191 the terms were about 7173, one float32 step of them
  is 4.9e-4, and PyTorch was off by 1.3e-5 at the case's inputs but by up to
  7.5e-4 one step away.
- **Input rounding.** Where the exact answer is ill-conditioned (terms that
  cancel to near zero, constant rows under a normalization), any correct
  implementation can be off by as much as the exact answer moves when the
  inputs move by one rounding step of the case dtype. The oracle re-runs the
  float64 reference on 4 random perturbations of every floating input (and
  upstream gradient) by up to one ulp, and allows 4x the largest move per
  element (`INPUT_ROUNDING_SAMPLES`, `INPUT_ROUNDING_FACTOR`). A failure
  that remains says how far the inputs' rounding moves the exact answer.
- **Flushed subnormals.** Differences below the output dtype's smallest
  normal number pass: GPUs flush subnormal results to zero. A target can
  also allow for float32 intermediates below that number
  (`Target.underflow_slack`). fla attn-parallel allows T * max|v| times it:
  with a sink logit about 89 above every score, every key weight is below
  it, and the kernel returns 0 where the exact output is 1.25e-38 (issue 113).
  fla stickbreaking-attn-parallel allows the same: with every score near -94,
  each weight is 2.2e-41, which rounds to 0 in bfloat16, and 250 of them add up
  to an exact output of 1.6e-38 (issue 121). T counts the keys one query can
  see, up to B * T in a variable-length batch.
- **Undefined answers.** Inputs are finite, so a NaN exact answer (a mean
  over zero elements, for example) is undefined, and any output passes.
- **Declared behavior.** A target narrows its value classes or tolerances
  where upstream behavior is deliberate or the comparison is meaningless:
  fla simple GLA drops `constant` and `peaked` values (its gate gradient is
  a difference of two equal sums), fla attn-parallel drops `peaked` (a
  saturated softmax), Liger jsd drops `constant` and `small` (every
  probability is within a few float32 steps of 1, so exp and log rounding
  decide the result, issue 79), Liger and Unsloth layer_norm drop them (zero variance
  multiplies one rounding step of the mean by about 1/sqrt(eps)), and vLLM/SGLang `per_token_group_quant_int8` accepts
  one step of truncation, which matches their CUDA kernels. Corpus cases
  whose values or dtype a target no longer declares are skipped on replay.

- **References that mirror the kernel's precision.** Where a kernel keeps an
  intermediate in the input dtype by design, the fp16/bf16 reference rounds
  the same intermediate, so the same-dtype rule measures what that design can
  achieve. Liger RMSNorm and modulated RMSNorm with `casting_mode="none"`
  keep the inverse RMS in the input dtype. The modulated kernel also rounds
  `m = dY * (W + offset)` and `rstd * m` to it, which doubles the dX error of
  one-column rows (issue 104). Liger's attention-residual reference rounds
  normalized keys as Liger's own test does, in the forward only, since Liger's
  backward uses the unrounded keys in float32; rounding in autograd too made
  its float16 key gradient overflow to NaN, and the same-dtype limit then
  skipped that element (issue 191). The w_query gradient uses the unrounded
  keys too: with rounded ones, blocks whose keys round to the same value
  cancel exactly, which hid the effect of the rounded scores (issue 191).
  The float64 reference stays exact.
  Its float32 reference sums the softmax backward's `alpha * g` over blocks in
  four orders and keeps the one that rounds furthest from the exact sum. When
  one block has nearly all the weight, that sum cancels against the block's
  own g, so the score gradient is a whole number of float32 steps of g, and
  the sum order picks the step. Nearby inputs do not show this, because they
  move both sides together: PyTorch stayed 0.2 steps off and Liger 1.2, over
  24 nearby inputs (issue 191).
  The float32 LayerNorm and RMSNorm references of Liger and Unsloth do the
  kernels' fused arithmetic (`gpu_kernel_fuzz/reference.py`). On near-constant
  rows (LayerNorm) or one-column rows (RMSNorm), 1 - xhat^2 is tiny, so one
  float32 step in the saved mean or rstd is a dX error of up to a few percent.
  PyTorch's autograd rounds elsewhere and is off by less in some cases and by
  more in others (issues 3 and 89).
  The fp16/bf16 fla attn-parallel reference has FlashAttention's backward,
  as the kernel does: delta = sum(o * do) from the output as stored. With
  constant v and a sink taking 0.28% of the mass, the output rounds to
  exactly v in bfloat16, so dq is 0 where the exact one is 0.26 (issue 116).
  The fp16/bf16 fla rms_norm reference with a residual adds x + residual in
  float32, takes rstd from that sum and saves the sum in the residual dtype,
  as fla does. The backward rebuilds xhat from the rounded sum, so with one
  column one float16 step of the sum moves dx by 8% (issue 56).
- **Exact references in float64.** The rules above need an exact answer. fla's
  naive functions cast their inputs to float32, so on float64 inputs they
  return float32 rounding noise, and their same-dtype error is 0 because it is
  measured against themselves. In issue 105 q and k are orthogonal, so the
  exact GDN-2 output is 0. The naive reference returned up to 1.1e-8 and the
  kernel 5.6e-9, and one element did not move at all when the inputs were
  perturbed. Every fla reference that calls a naive function now carries the
  `_exact` decorator, which runs it in float64 when the inputs are float64. A
  new reference needs it too: `tests/test_fla_exact_references.py` fails on
  any reference that rounds to float32 on the way.
