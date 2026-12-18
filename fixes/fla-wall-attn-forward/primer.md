# Primer: the fla `parallel_wall_attn` forward fix

This folder holds a fix for a silent wrong-answer bug in the forward pass of
Wall attention in [fla](https://github.com/fla-org/flash-linear-attention).
The bug was the best unreported finding of the 2026-12-17 review, and an
H100 run confirmed it (22 of 42 cases wrong).

| File | What it is |
|---|---|
| `fix.patch` | The change to `fla/ops/wall_attn/parallel.py`. It applies to fla main `b35672a` with `git apply`. |
| `check-fix.py` | A CPU check against fla's own `naive_wall_attn`. |
| `primer.md` | This page. |

Nothing is filed or sent upstream yet.

## What Wall attention computes

Wall is softmax attention with a decay per key channel. Each token `t` has
a gate `g[t, n] <= 0` for every channel `n` (in practice
`logsigmoid(g_proj(x))`). Let `P` be the running sum of `g`, in log2 units.
The score between query `i` and an earlier key `j` is

```
s[i, j] = scale * sum_n  q[i, n] * k[j, n] * 2^(P[i, n] - P[j, n])
```

Because `g <= 0`, `P` only goes down, so for `i >= j` each factor
`2^(P[i,n] - P[j,n])` is between 0 and 1. A strongly decaying channel
forgets distant keys fast, but between neighbouring tokens it still counts
almost fully.

## How the kernel computes it

A matrix multiply is fast on tensor cores, but the decay factor depends on
both `i` and `j`. The kernel splits it with a reference value `R` per
channel:

```
2^(P[i] - P[j])  =  2^(P[i] - R)  *  2^(R - P[j])
                    (goes into q)    (goes into k)
```

Then `s = dot(q_til, k_til)` is one matrix multiply. The split is exact in
math for any `R`. In fp32 it is exact only while both factors fit in the
range of fp32, about `2^-126` to `2^127`.

- **Off-diagonal blocks** (keys before the query tile). `R` is `P` at the
  start of the query tile, between the keys and the queries. Both factors
  are at most 1, so nothing overflows. Here the old code is correct.
- **Diagonal block** (keys inside the query tile). The kernel walks the
  keys in sub-blocks of `BS` (32 or 64) and sets `R` to `P` at the first key
  of the sub-block. Now `k_til` grows up to `2^(span)` and `q_til` shrinks
  down to `2^(-span)`, where `span` is how far `P` falls across the
  sub-block.

## The bug

The old code clamped the `k` exponent at 110 to avoid overflow:

```python
b_exp_k = tl.where(b_exp_k > 110.0, 110.0, b_exp_k)   # old, parallel.py:225
```

When a channel's decay across one sub-block is more than 110 doublings,
the clamp changes the answer. The `q` factor of a later query is also so
small that it flushes to zero. Their product should be close to 1 for two
neighbouring tokens, but comes out near 0. So the scores between nearby
tokens are wrong. Nothing becomes NaN, so the output looks plausible.

Where the limit falls:

| Decay per token `g` (natural log) | Doublings per token | Span over BS=32 | Span over BS=64 |
|---|---|---|---|
| -1.0 | 1.44 | 45 (ok) | 91 (ok) |
| -1.5 | 2.16 | 67 (ok) | 136 (wrong) |
| -4.0 | 5.77 | 179 (wrong) | 364 (wrong) |

One channel is enough: the H100 run had only 4 of 64 channels at `g = -3`
and still an error of 0.13 on outputs of about 3.7. With random gates
`logsigmoid(2*randn - 1)` in bf16, the autotuned kernel had an error of
0.445. A learned gate can reach these values, so this affects real
training and prefill.

## The fix

For each diagonal sub-block, the kernel now measures the span first:

1. **Span at most 100 doublings** (the usual case): the same fast path as
   before, one tensor-core `dot`, without the clamp. Both factors fit in
   fp32, so the result is exact. A `q` factor that still underflows belongs
   to a pair whose true weight is below about `2^-26`, which does not matter.
2. **Span over 100 doublings**: a slow but exact path. For each key `j` of
   the sub-block it computes the column `s[:, j]` directly, with
   `2^(min(P[i] - P[j], 0))`. That exponent is never positive, so nothing
   can overflow. It uses no tensor cores, but only sub-blocks with very
   strong decay take this path.

Only the forward kernel changes. The off-diagonal loop, the online softmax,
windows, varlen batches, sink bias and scalar gates are unchanged.

## How it was checked

All checks ran on CPU under Triton 3.9's interpreter, against fla main
`b35672a`:

- `check-fix.py`: 3 configs (BT/BS of 64/32, 64/64, 128/64), fp32 and bf16,
  7 gate patterns from `g = -0.5` to `g = -20`. Before the fix 33 of 42
  cases are wrong (errors up to 1.18 on outputs of 2.5). After it, all 42
  pass, with fp32 errors below `1e-6`.
- The fuzzer's `wall-attn-parallel` target, 150 cases with the same seed:
  1 finding before the fix, 0 after. It covers windows, varlen, sink bias,
  scalar gates and grouped heads.
- fla's own `tests/ops/test_wall_attn.py`: all 70 tests pass.

To repeat:

```sh
cd flash-linear-attention && git apply /path/to/fix.patch && pip install -e .
TRITON_INTERPRET=1 python check-fix.py
```

## Not done yet

- **No GPU run.** The fix is checked only on the CPU interpreter. The next
  step is the H100 repro in `wall-attn-gpu/wall_forward_repro.py` (project
  files), plus a speed check: the fast path is the same as before, and the
  slow path only runs on sub-blocks with very strong decay.
- **The backward kernels have the same clamp** (`parallel.py`, the `dq` and
  `dkv` kernels). That likely explains the open gradient issues #154 and #155. They
  need the same treatment in a separate change.
