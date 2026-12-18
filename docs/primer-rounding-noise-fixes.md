# Primer: the 2026-12-17 rounding-noise fixes

This page explains the five commits on `main` from 2026-12-17 that stop the
fuzzer from filing rounding noise as bugs. It covers the problem they share,
what each one changes, how to check them, and what is still open.

| Commit | Target | Issues |
|---|---|---|
| `194379b` | Liger `rms_norm`, `casting_mode="none"` | 102 |
| `8df21b3` | Liger `modulated_rms_norm`, `casting_mode="none"` | 104 |
| `d70d398` | Liger and Unsloth `layer_norm` | 2, 3, 20, 21 |
| `6159577` | Liger `jsd` | 79 |
| `be4e655` | fla `simple_gla` and `attn-parallel` | 114, 116 |

## The shared problem

The oracle compares each kernel output with an exact float64 reference.
A low-precision kernel can never match that exactly, so the oracle must
decide how much error a correct kernel is allowed. It already had three
general rules (see [checks.md](checks.md#rounding-noise)):

1. **Same-dtype reference.** The kernel passes if its error is at most 4x
   the error of the reference run in the case dtype (fp16, bf16 or fp32).
2. **Input rounding.** The oracle nudges each input by up to one rounding
   step and allows 4x as much as the exact answer moves.
3. **Flushed subnormals and undefined answers** always pass.

These rules fail in two situations, and each fix handles one of them.

- **The same-dtype reference does different arithmetic from the kernel.**
  Rule 1 then measures the wrong thing. The fix makes the reference do the
  kernel's documented arithmetic in the case dtype. The exact float64
  reference does not change.
- **The input makes the exact answer ill-conditioned in a way rule 2 cannot
  see.** Examples are zero variance, every element rounding the same way,
  or a fully saturated softmax. Every implementation, PyTorch included, is
  far off there, so a mismatch says nothing about the kernel. The fix
  removes that value class from the target with `values=`.

Either way, the fuzzer still checks the kernel strictly on every other
input. Corpus cases with a value class that a target no longer declares are
skipped on replay, so old cases do not refile the issue.

## Fix 1: a reference that matches the kernel's casting mode

Commits `194379b` (RMSNorm) and `8df21b3` (modulated RMSNorm), in
`projects/liger-kernel/targets.py`.

With `casting_mode="none"`, Liger computes the inverse RMS (`rstd`) in fp16
or bf16 and saves it in that dtype for the backward pass. The backward
forms `rstd * m * (1 - rstd^2 * x^2 / n)`. On short rows (one column, as in
issue 102) the bracket cancels, and what is left is one rounding step of
the saved `rstd`. This is a choice the mode makes by design.

PyTorch's own autograd keeps more precision there, so rule 1 compared
Liger with an implementation that does better on purpose. The commit adds
`_NoneModeRMSNorm`, an autograd function that does Liger's arithmetic:

```python
mean_square = X.float().pow(2).mean(-1, keepdim=True).to(dt)
rstd = torch.rsqrt(mean_square + eps)     # kept in the input dtype
ctx.save_for_backward(X, W, rstd)
```

`rms_norm_ref` and `modulated_rms_norm_ref` use it only when
`casting_mode == "none"` and the dtype is fp16 or bf16. In float64 it is
not used, and the `llama` and `gemma` modes keep the strict check.

## Fix 2: dropping value classes that make the answer meaningless

### layer_norm on constant rows (`d70d398`)

A constant row has zero variance, so `rstd = 1/sqrt(var + eps)` is about
`1/sqrt(eps)`, near 1000. The mean of the row is exact in float64 but one
float32 step off in any real kernel, and the normalization multiplies that
step by about 1000. Every implementation shows this error. The Liger and
Unsloth `layer_norm` targets now use
`LAYER_NORM_VALUES`, which is every value class except `constant`.

### jsd on constant rows (`6159577`)

On a constant row, every element of the vocabulary computes the same
`log(M)` and rounds it the same way. The error then adds up over all
elements instead of averaging out. The `jsd` target drops `constant`.

### fla simple GLA and attention on peaked values (`be4e655`)

`peaked` puts one element per row at 100x the others.

- Simple GLA computes the gate gradient as the difference of two sums,
  `q.dq` and `k.dk`. Peaked `k` makes those sums near 2e4, so rounding `dk`
  to fp16 alone leaves several units of error where the exact gradient is
  0. `SGLA_VALUES` now drops `peaked`, as it already dropped `constant`.
- In `attn-parallel`, peaked `q` and `k` give scores near 1e4 or more. The
  softmax is fully saturated, and fp16 cannot follow it. The target drops
  `peaked`. All other fla targets keep it.

## How to check a fix

Replay the case from the closed issue. It should now pass:

```sh
gpu-kernel-fuzz replay projects/liger-kernel --case '<case JSON from the issue>'
```

Then confirm that a real bug is still caught. `pytest -q` runs the seeded
bugs in `projects/example-softmax`, and they must still fail. For the
reference change, a quick test is to run `rms_norm` with
`casting_mode="llama"`: it must still use the strict float64 check.

## Still open after these fixes

Two of the issues came back on runs that already had the fixes. They are
different failures from the ones fixed above, so read them as new leads,
not as failed fixes.

- **Issue 104** reopened on 2026-12-17 in a run of `8df21b3`. The new case
  is `modulated_rms_norm` in bf16, shape 4x17x1, `casting_mode="none"`,
  `use_weight=False`, `use_shift=True`. The gradient of `X` has an error of
  0.237, against 0.051 for PyTorch in bf16. That is more than 4x, so the
  oracle files it. It is worth checking whether the reference with
  `use_weight=False` (it passes `ones_like(W)` and offset 0) matches what
  Liger does in that case.
- **Issue 79** reopened on 2026-12-18 in a run of `be4e655`. The new case is
  `jsd` in float32 on `small` values, not constant ones, with one row of
  32765. The error is 2.0e-5, against 4.4e-6 for PyTorch in float32, which
  is also more than 4x. This one may be a real accuracy gap in Liger's
  reduction over a long vocabulary.
