"""Settings (Params) and autotune configs are fuzzed like tensors."""

import random

import torch
import triton
import triton.language as tl

from gpu_kernel_fuzz import Dim, Params, Seed, Target, Tensor
from gpu_kernel_fuzz.case import Case
from gpu_kernel_fuzz.generate import mutate_case, sample_case
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.repro import make_script
from gpu_kernel_fuzz.runner import fuzz_target

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIMS = {"M": Dim(min=1, max=16, hints=(1, 4, 16)), "N": Dim(min=1, max=300)}


def test_params_draw_and_mutate_one_setting():
    space = Params(a=(0, 1, 2), b=("x", "y"), s=Seed(8))
    rng = random.Random(0)
    p = space(rng)
    assert set(p) == {"a", "b", "s"} and 0 <= p["s"] < 256
    for _ in range(50):
        q = space.mutate(p, rng)
        assert sum(q[k] != p[k] for k in p) <= 1
    assert space.settings() == ["a", "b"]
    assert space.choices("a") == (0, 1, 2)


# --- a kernel that is wrong only for one combination of settings ------------------
@triton.jit
def _scale_kernel(out_ptr, x_ptr, n, factor, BLOCK: tl.constexpr, BUG: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    x = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0)
    y = x * factor
    if BUG:
        y = tl.where(cols == 0, y + 1.0, y)
    tl.store(out_ptr + row * n + cols, y, mask=mask)


def scale(x, factor, fast, mode, flag_seed):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.shape[1]
    _scale_kernel[(x.shape[0],)](out, x, n, factor, BLOCK=triton.next_power_of_2(n), BUG=bool(fast and mode == "b"))
    return out


def scale_ref(x, factor, fast, mode, flag_seed):
    return x * factor


SETTINGS_BUG = Target(
    "settings_bug",
    scale,
    scale_ref,
    [Tensor("x", ("M", "N"))],
    DIMS,
    dtypes=[torch.float32],
    params=Params(factor=(1.0, 2.0, 0.5), fast=(False, True), mode=("a", "b", "c"), flag_seed=Seed()),
)


def test_settings_bug_is_found_and_settings_are_shrunk():
    result = fuzz_target(SETTINGS_BUG, DEVICE, iterations=80, seed=2, log=lambda *_: None)
    assert result.findings, "bug behind fast=True, mode='b' not found"
    p = result.findings[0].case.params
    assert p["fast"] is True and p["mode"] == "b"
    assert p["factor"] == 1.0, "irrelevant setting not put back to its default"
    cov = result.settings_coverage()["params"]
    assert set(cov) == {"factor", "fast", "mode"}  # seeds are not settings


# --- an autotuned kernel that is wrong for one config ------------------------------
@triton.autotune(
    configs=[triton.Config({"BLOCK": b, "BUG": b == 32}) for b in (16, 32, 64, 128)] + [triton.Config({"BLOCK": 256, "BUG": False})],
    key=["n"],
)
@triton.jit
def _tuned_copy_kernel(out_ptr, x_ptr, n, BLOCK: tl.constexpr, BUG: tl.constexpr):
    row = tl.program_id(0)
    for start in range(0, n, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n
        x = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0)
        if BUG:
            x = tl.where(cols == n - 1, 0.0, x)
        tl.store(out_ptr + row * n + cols, x, mask=mask)


def tuned_copy(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    _tuned_copy_kernel[(x.shape[0],)](out, x, x.shape[1])
    return out


CONFIG_BUG = Target(
    "config_bug", tuned_copy, lambda x: x.clone(), [Tensor("x", ("M", "N"))], DIMS, dtypes=[torch.float32], values=("normal",)
)


def _case(n, tune):
    return Case("config_bug", {"M": 2, "N": n}, "float32", "normal", "contiguous", seed=1, tune=tune)


def test_autotune_config_follows_tune_not_shape():
    picks = {check(CONFIG_BUG, _case(n, 7), DEVICE).configs[f"{__name__}._tuned_copy_kernel"][0] for n in (5, 50, 99, 200)}
    assert len(picks) == 1, "the pick should not depend on the shape"
    by_tune = {check(CONFIG_BUG, _case(50, t), DEVICE).configs[f"{__name__}._tuned_copy_kernel"][0] for t in range(40)}
    assert len(by_tune) == 5, f"every config should be reachable: {by_tune}"


def test_config_bug_is_found_and_reproducer_pins_config():
    result = fuzz_target(CONFIG_BUG, DEVICE, iterations=60, seed=0, log=lambda *_: None)
    assert result.findings, "bug in the BLOCK=32 config not found"
    case = result.findings[0].case
    configs = check(CONFIG_BUG, case, DEVICE).configs
    assert "BLOCK=32" in configs[f"{__name__}._tuned_copy_kernel"][0]
    script = make_script(CONFIG_BUG, case, result.findings[0].kind).script
    assert "pin_autotune_config(" in script and "BLOCK=32" in script
    auto = result.settings_coverage()["autotune"][f"{__name__}._tuned_copy_kernel"]
    assert auto["configs_listed"] == 5 and auto["configs_run"] >= 3


def test_mutation_changes_settings_and_tune():
    rng = random.Random(1)
    base = sample_case(SETTINGS_BUG, rng)
    changed_params = changed_tune = 0
    for _ in range(200):
        m = mutate_case(SETTINGS_BUG, base, rng)
        changed_params += {k: v for k, v in m.params.items() if k != "flag_seed"} != {
            k: v for k, v in base.params.items() if k != "flag_seed"
        }
        changed_tune += m.tune != base.tune
    assert changed_params > 20 and changed_tune > 5
