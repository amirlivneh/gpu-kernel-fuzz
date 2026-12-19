# gpu-kernel-fuzz

Continuous fuzzing for open-source GPU kernels, in the spirit of OSS-Fuzz.
**[Corpus growth dashboard](https://amirlivneh.github.io/gpu-kernel-fuzz/)**

GPU kernels rarely crash when they are wrong. They return slightly wrong
numbers for shapes nobody tested. gpu-kernel-fuzz generates shapes, dtypes,
layouts, settings and values aimed at tail-masking, stride and block-size
bugs, checks every output against a float64 reference, shrinks each failure
to a minimal case with a one-line `replay` command, and replays its corpus
against every new upstream commit.

## What it checks

- Values against a float64 reference, with per-dtype tolerances, and the NaN/inf pattern
- Sizes at block edges (`2^k ± 1`, primes, 1, and the block sizes each kernel is launched with)
- Non-contiguous inputs: row-padded, offset, strided and transposed views, with NaN in the gaps
- Out-of-bounds loads and stores, and data races between programs of one launch (CPU interpreter)
- Value classes that hit edge paths: all zeros, subnormals, one dominant element, exact ties
- Every kernel setting (`Params`) and every `@triton.autotune` config, not just the fastest
- Inputs left unchanged, and two runs bitwise identical
- Each implementation of an op against the project's own reference for it (fla's chunked, fused and recurrent kernels against its `naive_` functions)
- Backward passes against float64 autograd (`backward=True`)
- Compute Sanitizer replay on GPUs (`--sanitize`)

Memory checks, restricted input domains, backward and quantized-kernel oracles: [docs/checks.md](docs/checks.md).

Each report also has a kernel inventory: how many of the upstream project's
`@triton.jit` kernels a case ran, which ones no target reaches yet, and the
share of each kernel's lines that ran (CPU runs).

## Projects

| Project | Upstream | Runs on CPU |
|---|---|---|
| `liger-kernel` | [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) | yes |
| `unsloth` | [unslothai/unsloth](https://github.com/unslothai/unsloth) | yes |
| `flash-linear-attention` | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | yes |
| `flaggems` | [FlagOpen/FlagGems](https://github.com/FlagOpen/FlagGems) | yes |
| `vllm` | [vllm-project/vllm](https://github.com/vllm-project/vllm) | yes |
| `sglang` | [sgl-project/sglang](https://github.com/sgl-project/sglang) | yes |
| `torchao` | [pytorch/ao](https://github.com/pytorch/ao) | yes |
| `gemlite` | [dropbox/gemlite](https://github.com/dropbox/gemlite) | yes |
| `example-softmax` | in this repo, with seeded bugs | yes |

Each project tracks its upstream default branch. Targets are listed in
`projects/<name>/targets.py`, or with `gpu-kernel-fuzz list projects/<name>`.

## Continuous fuzzing

`.github/workflows/fuzz.yml` runs back to back on the free runners: each run
replays the corpus (reporting regressions), fuzzes for about 5 hours on every
core, files one deduplicated, prioritized issue per new finding in this
repository (never upstream), and saves the grown corpus to the Actions cache.
Set the repository variable `CONTINUOUS_FUZZING` to `false` to pause it, and
`GPU_RUNNER` to a runner label to fuzz on real GPUs.

Details, issue priorities and the dashboard: [docs/continuous-fuzzing.md](docs/continuous-fuzzing.md).
When an issue is reopened, a scheduled Claude Code task investigates why and fixes
the fuzzer if the finding was noise: [docs/reopen-triage.md](docs/reopen-triage.md).
Without a GPU, kernels run under the Triton CPU interpreter, with a shim for
its gaps and coverage feedback: [docs/interpreter.md](docs/interpreter.md).

## Running locally

```sh
pip install -e ".[dev]"
gpu-kernel-fuzz list projects/example-softmax
gpu-kernel-fuzz run projects/example-softmax --iterations 100 --corpus corpus
gpu-kernel-fuzz replay projects/example-softmax --case '<case JSON from the report>'
```

`--device auto` uses CUDA when available and the interpreter otherwise.
Exit codes: `0` no findings, `1` findings, `2` harness error.

## Adding a project

Add `projects/<name>/project.yaml` and a `targets.py` that defines `TARGETS`,
then add the name to the matrix in `fuzz.yml`. See
[docs/writing-targets.md](docs/writing-targets.md), which also covers
settings, autotune configs and loading kernels from large packages without
installing them.

## Roadmap

- Device-side coverage feedback on real GPUs (for example via NVIDIA's
  [cuFuzz](https://github.com/NVlabs/cuFuzz))
- Per-case timeouts for hanging kernels
- Metamorphic checks for ops without a simple reference
- A hardware matrix (Ampere, Hopper, Blackwell)

## License

MIT
