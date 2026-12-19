# Running on the Triton CPU interpreter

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
casts also overflow 448 into 256 and turn NaN into 384, and bf16 subnormals
widen to the wrong fp32 value (6.06e-39 became 3.67e-40). Without a GPU,
`triton.runtime.driver.active` raises "0 active drivers", `tl.range` and
`range` loop variables are Python ints rather than int32 scalars (so
`i.to(tl.int64)` fails), a comparison is typed like its left operand rather
than int1 (so `mask=m & (i < T)` with an int64 scalar fails with "mask has
unsupported dtype"), builtins a module binds to a name of its own (fla's
`gather = tl.gather`) raise "Did you forget to add @triton.jit ?", and
`@triton.autotune` benchmarks every config through the interpreter.
`gpu_kernel_fuzz/interpreter_compat.py` patches these in the fuzzer's process
before a project is loaded: casts go through PyTorch with the GPU's rounding
and saturation, a CPU driver answers target and device-property queries, and
autotune picks one config per tuning key from a stable hash, so different
shapes exercise different configs and a replayed case gets the same one.
libdevice functions are
computed with PyTorch, so the GPU's lower-accuracy `fast_*` variants are not
modeled.

Two more gaps change results silently. Python's `and`/`or` on tensors
(`mask = row_mask and col_mask`) keeps only one operand in the interpreter,
while the compiler makes them elementwise; the shim rewrites them as the
compiler does. libdevice classification functions (`isnan`, `isinf`,
`signbit`) return int32, as on the GPU.

FlagGems needs more: its launcher (`LibEntry`), tuner (`LibTuner`) and
code generator (`pointwise_dynamic`) expect real `JITFunction` objects and
cache compiled binaries. Under the interpreter, FlagGems' `@triton.jit`
functions become `JITFunction` objects that launch through the interpreter,
the launcher and tuner pass each launch straight through, `StridedBuffer`
arguments are mapped to their storage, and FlagGems' `torch.cuda` SM-count
queries get the stand-in driver's A100 numbers. FlagGems runs as its CPU
("arm") vendor; targets call `flag_gems.ops` directly, so the generic ops
run, with the arm tuning configs.

## Coverage feedback

With `TRITON_INTERPRET=1`, kernel bodies run as ordinary Python, so the
fuzzer traces them (`gpu_kernel_fuzz/coverage.py`). Each case yields
features:

- line-to-line transitions in `@triton.jit` kernels and in the project's host
  code (the wrapper that picks block sizes and which kernel to launch), with
  AFL-style hit-count buckets so loop trip counts 1, 2, 3, 4-7, ... differ;
- for each `tl.load` / `tl.store` site, whether its mask was full, partial or
  empty. Masks are array operations under the interpreter, not branches, so
  line coverage alone cannot tell a full tile from a ragged tail tile;
- for each `tl.where`, whether it took one side, the other or both.

Tracing uses `sys.monitoring` on Python 3.12 and later (about no overhead),
and `sys.settrace` before that (`GKF_SETTRACE=1` forces it).

A passing case is kept in the corpus only if it adds a feature (dtype,
layout, each setting value and each autotune config count as features).
Half of the new cases are mutations of corpus cases (a dim moved by one,
doubled, halved or snapped to a power-of-two edge; dtype, layout, values,
one setting, the view or the autotune config changed, or the dims of a
second corpus case spliced in). Parents are picked by energy: cases that hold
rare features and run fast get more mutations (after Entropic). One draw in
five takes a size from a dictionary of the integer constants the kernels
were launched with and the literals in their source, at that size and one
either side. The report lists coverage per target and any `@triton.jit`
function, defined next to a kernel that ran, that never ran. That is how we
found that Liger's multi-block softmax (rows over 65,536) and its fused
gate-up SwiGLU (a separate API, used by the Megatron integration) were never
exercised.

`--feedback` picks the mode: `auto` (default: `interpreter` on CPU,
`input-class` elsewhere), `interpreter` or `input-class`. To compare the two:
`python scripts/compare-feedback.py example-softmax:softmax_tail_bug liger-kernel:softmax`.
