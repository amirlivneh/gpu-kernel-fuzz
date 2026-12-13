# gpu-kernel-fuzz

Continuous fuzzing for open-source GPU kernels, in the spirit of OSS-Fuzz.

**[Corpus growth dashboard](https://amirlivneh.github.io/gpu-kernel-fuzz/)**: corpus, coverage, cases and findings per target, updated after every fuzz run.

GPU kernels rarely crash when they are wrong. They return slightly wrong
numbers, usually only for shapes nobody tested. Most kernel test suites run
a few hand-picked shapes (often powers of two, always contiguous) through
`allclose`. Tail-masking bugs, ignored strides and block-size assumptions
pass those tests and fail in production.

gpu-kernel-fuzz generates shapes, dtypes, memory layouts and value
distributions aimed at the places those bugs live, checks every output
against a float64 reference, shrinks each failure to the smallest case that
still fails, and keeps a corpus that is replayed against every new upstream
commit.

## What it checks

| Check | Catches |
|---|---|
| float64 reference with per-dtype tolerances | wrong answers, precision loss |
| NaN / inf pattern | overflow, missing masking, divide-by-zero |
| row-padded (non-contiguous) inputs | kernels that assume `stride == width` |
| sizes at block edges (`2^k - 1`, `2^k + 1`, primes, 1) | tail-masking and tiling bugs |
| kernel settings: flags, modes, scalar options, optional inputs (`Params`) | bugs behind non-default options (casting modes, in-place paths, reductions, softcapping, z-loss, output dtypes, reduction dims) |
| every `@triton.autotune` config, not just the fastest | configs a test GPU never picks: a block size that does not divide the shape, split-K, deeper pipelines |
| input left unchanged | accidental in-place writes |
| two runs bitwise identical | nondeterministic reductions, races |
| backward pass vs float64 autograd (targets with `backward=True`) | wrong gradients, overflow in fused backward math, backward kernels that overwrite inputs or the upstream gradient |
| Compute Sanitizer replay (`--sanitize`, GPU only) | out-of-bounds and misaligned access, shared-memory races, uninitialized reads |

### Backward passes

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

### Quantized kernels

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

Each finding is shrunk (fewer rows, shorter rows, contiguous layout, plainer
values) until no smaller case fails the same way, and comes with a one-line
`replay` command.

## Projects

| Project | Upstream | Targets | Runs on CPU runner |
|---|---|---|---|
| `liger-kernel` | [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) `main` | rms_norm, layer_norm, swiglu, swiglu_fused_gate_up, geglu, softmax, cross_entropy (each forward and backward) | yes |
| `unsloth` | [unslothai/unsloth](https://github.com/unslothai/unsloth) `main` | rms_norm, gemma_rms_norm, layer_norm, add_rms_norm, swiglu, geglu_exact, geglu_approx, rope, rope_indexed, qk_norm_rope, cross_entropy | yes |
| `flash-linear-attention` | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) `main` | l2norm, rms_norm, logsumexp | yes |
| `flaggems` | [FlagOpen/FlagGems](https://github.com/FlagOpen/FlagGems) `master` | softmax, log_softmax, cumsum, rms_norm | GPU only |
| `vllm` | [vllm-project/vllm](https://github.com/vllm-project/vllm) `main` | unified_attention, prefill_attention, merge_attn_states, fused_moe_gemm, per_token_quant_int8, per_token_group_quant_int8, triton_scaled_mm, awq_dequantize, awq_gemm | yes |
| `sglang` | [sgl-project/sglang](https://github.com/sgl-project/sglang) `main` | decode_attention, prefill_attention, merge_state, fused_moe_gemm, moe_sum_reduce, per_token_quant_int8, per_token_group_quant_int8, per_token_group_quant_fp8 | yes |
| `torchao` | [pytorch/ao](https://github.com/pytorch/ao) `main` | hqq_int4_mm (+ transposed), int8_mm, fp8_act_quant, fp8_act_quant_lhs, fp8_weight_quant_rhs, fp8_blockwise_gemm, fp8_gemm_1x128_128x128 | yes |
| `gemlite` | [dropbox/gemlite](https://github.com/dropbox/gemlite) `master` | A16W1/2/4/8 gemm, gemm_splitk, gemv, gemv_splitk, gemv_revsplitk | yes |
| `example-softmax` | (in this repo) | a correct Triton softmax and two seeded bugs | yes |

## Continuous fuzzing

`.github/workflows/fuzz.yml` runs around the clock, to use the free
GitHub-hosted runner minutes of a public repository: each run fuzzes for
close to the 6-hour job limit, and its last job dispatches the next run, so
one starts as soon as the previous one ends. A 6-hourly schedule restarts the
chain if it ever breaks. Set the repository variable `CONTINUOUS_FUZZING` to
`false` to pause it. For each project a run:

1. Resolves the latest commit of the upstream default branch.
2. Installs the project at that commit.
3. Replays the saved corpus. A corpus case that passed before and fails now
   is reported as a **regression** in that commit.
4. Fuzzes new cases for 4 h 50 min of wall-clock time (`seconds_per_project`,
   default 17400), backward targets included, with one process per target on
   every core of the runner (`run --jobs 0`). Large projects are split over
   several jobs (`run --shard I/N`), 17 jobs in all, to stay under the Free
   plan's 20 concurrent jobs. A manual run can give a shorter
   `seconds_per_project`, or clear it and give `seconds_per_target` instead;
   it starts the chain only when `continuous` is ticked.
5. Writes the report to the job summary and uploads it as an artifact.
6. Opens an issue in this repository (label `fuzz-finding`) for each new
   finding, one per (project, target, failure kind, layout). Each issue is
   written as a bug report the upstream project could receive: it follows the
   project's own issue template (`bug_report` in `project.yaml`), states what
   goes wrong in numbers (got vs. expected, and how far off PyTorch itself is
   in the same dtype), and includes a standalone script that needs only
   PyTorch and the project, together with that script's real output from the
   run. Versions and the upstream commit follow; fuzzer details (case JSON,
   first/last seen, run links) are in a collapsed section. Findings made on CPU
   are marked as not yet confirmed on a GPU. A finding that already has an
   open issue only updates that issue's "Last seen" line (and rewrites issues
   written in an older layout), so the repeated runs do not pile up
   duplicates. Close an issue as *completed* when the bug is fixed (it is
   reopened if the bug comes back) or as *not planned* to stop tracking it.
   Issues are never filed upstream. To preview locally:
   `gpu-kernel-fuzz file-issues out/findings.json --repo OWNER/NAME --dry-run`.

   Each issue also gets a priority label, with the reason in its fuzzer details:
   - `priority-high`: silently wrong values on ordinary contiguous input, or
     compute-sanitizer memory/race errors.
   - `priority-medium`: wrong values only with non-contiguous input, in-place
     overwrites of caller tensors, nondeterminism.
   - `priority-low`: exceptions (loud failures), and errors that PyTorch shows
     too in the same dtype ("possibly not a bug").

   A small numeric error (under 1% of the expected value, or within 10x atol
   where the expected value is about 0) lowers the priority one level, and a
   regression raises it one level. A priority label set by hand is never
   changed. `gpu-kernel-fuzz prioritize-issues --repo OWNER/NAME` labels
   existing issues that have none, from their bodies.
7. Saves the grown corpus (`corpus/<project>/<target>.jsonl`) to the
   GitHub Actions cache: each shard uploads the files of the targets it
   fuzzed, and the `merge-corpus` job lays them over the previous corpus and
   saves one `corpus-all-*` entry per run, which the next run restores.
   Nothing is committed. A cache entry that goes unused for 7 days is
   evicted, which the back-to-back runs prevent. To copy a corpus locally,
   download the newest `corpus-all-*` entry from the
   repository's Actions > Caches page, or run the fuzzer locally with
   `--corpus`.

### Corpus growth dashboard

After the fuzz jobs, a `dashboard` job charts, per project and target and
run over run: corpus entries, interpreter coverage features, kernel lines
covered, cases run, findings, and kernels never launched. It downloads every
`report-<project>` artifact it has not seen yet (so the first run backfills
all runs whose artifacts have not expired, and a long manual run is picked
up when it finishes), appends one record per target to a history kept in the
Actions cache, and renders a self-contained page with
`scripts/corpus-dashboard.py`. The latest numbers, with the change since each
target's previous run, go to the job summary; the page is uploaded as the
`corpus-dashboard` artifact (open `index.html`) and published at
https://amirlivneh.github.io/gpu-kernel-fuzz/. Publishing on GitHub
Pages needs Settings > Pages > Source set to "GitHub Actions" and the repository
variable `DASHBOARD_PAGES` to `true`.

To build it locally (needs `gh` signed in):

```sh
python scripts/corpus-dashboard.py collect --repo amirlivneh/gpu-kernel-fuzz --history history.json
python scripts/corpus-dashboard.py render --history history.json --out dashboard
```

### GPU runners

GitHub's standard runners have no GPU. Without one, Triton kernels run on
CPU through Triton's interpreter (`TRITON_INTERPRET=1`). That still finds
masking, stride and indexing bugs, but not hardware-specific bugs, and the
sanitizer step is skipped.

The interpreter has gaps that make correct kernels crash or return garbage on
CPU (checked on Triton 3.2 through 3.9): `triton.language.extra.libdevice`
functions return `None`, Python float arguments are not turned into fp32
scalars, bfloat16 arithmetic, comparisons, reductions, `tl.dot`, `tl.fma`,
`tl.atomic_add` and casts from integer or fp16 types operate on the raw 16-bit
patterns, and float downcasts truncate (fp32 to bf16) or round without
carrying into the exponent (fp32 31.08 to fp8 e4m3 gave 16, not 32); float8
casts also overflow 448 into 256 and turn NaN into 384. Without a GPU,
`triton.runtime.driver.active` raises "0 active drivers", `tl.range` loop
variables are Python ints rather than int32 scalars, and `@triton.autotune`
benchmarks every config through the interpreter.
`gpu_kernel_fuzz/interpreter_compat.py` patches these in the fuzzer's process
before a project is loaded: casts go through PyTorch with the GPU's rounding
and saturation, a CPU driver answers target and device-property queries, and
autotune picks one config per tuning key from a stable hash, so different
shapes exercise different configs and a replayed case gets the same one.
libdevice functions are
computed with PyTorch, so the GPU's lower-accuracy `fast_*` variants are not
modeled.

To fuzz on real GPUs, set the repository variable `GPU_RUNNER` to the label
of a GPU runner: a GitHub GPU larger runner (Team or Enterprise Cloud plans)
or a self-hosted machine. Projects marked `requires_gpu: true` in
`project.yaml`, and targets marked `requires_gpu=True`, are skipped until
then.

## Running locally

```sh
pip install -e ".[dev]"
gpu-kernel-fuzz list projects/example-softmax
gpu-kernel-fuzz run projects/example-softmax --iterations 100 --corpus corpus
gpu-kernel-fuzz replay projects/example-softmax --case '<case JSON from the report>'
```

`--device auto` (the default) uses CUDA when available and the Triton
interpreter otherwise. On a GPU machine with the CUDA toolkit, add
`--sanitize` to replay findings and a sample of passing cases under
`compute-sanitizer` (memcheck, racecheck, initcheck).

Exit codes: `0` no findings, `1` findings, `2` harness error.

## Adding a project

Create `projects/<name>/project.yaml`:

```yaml
name: my-kernels
repo: https://github.com/me/my-kernels
branch: main
language: triton
requires_gpu: false
install:
  - pip install --no-deps "git+https://github.com/me/my-kernels@{commit}"
targets: targets.py
```

and `projects/<name>/targets.py`, which defines `TARGETS`:

```python
import torch
from gpu_kernel_fuzz import Dim, Target, Tensor
from my_kernels import fused_softmax

TARGETS = [
    Target(
        name="softmax",
        kernel=lambda x: fused_softmax(x),
        reference=lambda x: torch.softmax(x, dim=-1),  # called in float64 on CPU
        inputs=[Tensor("x", ("M", "N"))],
        dims={"M": Dim(1, 64), "N": Dim(1, 8192)},
    ),
]
```

Then add the project name to the matrix in `.github/workflows/fuzz.yml`.

### Kernels inside large packages

Some kernels live in packages too heavy to install for fuzzing: vLLM and
SGLang import CUDA extensions and their whole serving stack. Those projects
fetch only the kernel files at the commit under test and load functions from
them without importing the package:

```yaml
install:
  - >-
    gpu-kernel-fuzz fetch-sources https://github.com/org/big {commit} big
    big/ops/attention.py big/ops/quant.py
```

```python
from gpu_kernel_fuzz.upstream import Flags, load_functions, returns, source_dir

_attn = load_functions(
    source_dir("big") / "big/ops/attention.py",
    ["attention_fwd"],
    provide={"is_hip": returns(False), "envs": Flags()},
)
```

`load_functions` executes only the top-level statements the requested names
need (functions, constants, imports of torch/triton/stdlib), compiled with
the upstream file name so tracebacks and interpreter coverage point at it.
A name the code takes from the package itself must be passed in `provide`;
the error lists every such name. Sources go to `$GKF_SOURCES` (default
`~/.cache/gpu-kernel-fuzz/sources`). `gpu_kernel_fuzz.reference` has the
float64 references and batch-metadata helpers (varlen splits, paged KV
tables, MoE routing and block alignment, quantization step units) the vLLM
and SGLang targets share.

Useful `Target` options: `dtypes`, `tolerances` (per dtype `(atol, rtol)`),
`params` (the kernel's settings, see below), `noncontiguous`,
`check_determinism`, `mutates_inputs`, `max_numel`, `values`, `atol_scale`,
and for backward
passes `backward`, `grad_inputs`, `grad_tolerances`, `mutates_grad_output`.

### Settings and autotune configs

A kernel is more than its tensors. Flags, modes, scalar options and
optional inputs pick different code paths, and production users set them in
combinations a test suite rarely tries. Declare every option of the API under
test as a setting:

```python
from gpu_kernel_fuzz import Params, Seed

params=Params(
    eps=(1e-6, 1e-5),
    casting_mode=("llama", "gemma", "none"),  # first value: the default
    in_place=(False, True),
    softcap=(None, 30.0, 30.0),               # listed twice: drawn twice as often
    label_seed=Seed(),                         # a random seed, not a setting
)
```

Kernel and reference both receive the drawn values as keyword arguments.
Settings are part of the case and the corpus, like sizes and dtypes:

- mutation changes one setting at a time (a quarter of all mutations on
  targets with settings), so the fuzzer explores combinations near cases
  that reached new code;
- every setting value counts as a coverage feature, so the corpus keeps a case
  for each value to mutate from (on GPU runners, so corpus replay covers each
  value);
- shrinking puts each setting back to its first listed value when the failure
  does not need it, so a report names only the settings that matter;
- the report has a settings-coverage table: values run per setting, and any
  declared value that never ran.

An optional tensor (bias, residual, class weights) is a `Tensor` input plus a
boolean setting that decides whether the kernel gets it. Dtypes and other
non-JSON values are named by strings and mapped in the wrapper. An output
stored in a lower precision than the case dtype (an `output_dtype` setting)
is compared at that dtype's tolerance. The old form, `params=lambda rng:
{...}`, still works, but is only ever redrawn whole.

Each case also carries `tune`, a seed for autotune configs
(`gpu_kernel_fuzz/tuning.py`). While the case runs, every `@triton.autotune`
kernel it launches takes the config picked by a stable hash of (tune, kernel,
config) instead of the fastest one, on GPUs as well as under the
interpreter. The pick does not depend on the shape, so a shrunk case keeps
its config, and mutating `tune` alone changes the config at the same shape.
On a GPU, a config too large for the device (shared memory, registers) is
skipped, as real autotuning does. Configs run per kernel are coverage
features and appear in the settings-coverage table ("configs run / listed");
a reproducer pins each autotuned kernel to the config the failing case ran
with `pin_autotune_config(...)`.

## Coverage feedback under the CPU interpreter

With `TRITON_INTERPRET=1`, kernel bodies run as ordinary Python, so the
fuzzer traces them (`gpu_kernel_fuzz/coverage.py`). Each case yields
features:

- line-to-line transitions in `@triton.jit` kernels and in the project's host
  code (the wrapper that picks block sizes and which kernel to launch), with
  AFL-style hit-count buckets so loop trip counts 1, 2, 3, 4-7, ... differ;
- for each `tl.load` / `tl.store` site, whether its mask was full, partial or
  empty. Masks are array operations under the interpreter, not branches, so
  line coverage alone cannot tell a full tile from a ragged tail tile.

A passing case is kept in the corpus only if it adds a feature (dtype,
layout, each setting value and each autotune config count as features).
Half of the new cases are mutations of corpus cases (a dim moved by one,
doubled, halved or snapped to a power-of-two edge; dtype, layout, values,
one setting or the autotune config changed). The report lists coverage per target and any `@triton.jit`
function, defined next to a kernel that ran, that never ran. That is how we
found that Liger's multi-block softmax (rows over 65,536) and its fused
gate-up SwiGLU (a separate API, used by the Megatron integration) were never
exercised.

`--feedback` picks the mode: `auto` (default: `interpreter` on CPU,
`input-class` elsewhere), `interpreter` or `input-class`. To compare the two:
`python scripts/compare-feedback.py example-softmax:softmax_tail_bug liger-kernel:softmax`.

## Status and roadmap

This is an MVP. Not yet done:

- Device-side coverage feedback on real GPUs (for example via NVBit, as in
  NVIDIA's [cuFuzz](https://github.com/NVlabs/cuFuzz)). On GPU runners,
  "coverage" still means dtype x layout x size-class buckets; on CPU the
  interpreter coverage below is used.
- Per-case timeouts for hanging kernels.
- Metamorphic checks for ops without a simple reference.
- A hardware matrix (Ampere, Hopper, Blackwell).

## License

MIT
