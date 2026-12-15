# Writing targets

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

## Kernels inside large packages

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
`unsupported`, and for backward
passes `backward`, `grad_inputs`, `grad_tolerances`, `mutates_grad_output`.
A `Tensor` takes `dtype`, `values`, `int_range` and `map` (a restricted
domain such as log-space gates; see [checks.md](checks.md)).

## Settings and autotune configs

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

