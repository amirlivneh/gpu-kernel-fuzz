"""Standalone reproducers: each seeded bug's script must reproduce it, and a
correct kernel's script must pass."""

from pathlib import Path

import pytest
import torch

from gpu_kernel_fuzz.case import Case
from gpu_kernel_fuzz.project import load_project
from gpu_kernel_fuzz.repro import make_script, run_script
from gpu_kernel_fuzz.runner import fuzz_target

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def example():
    project = load_project(ROOT / "projects" / "example-softmax")
    return {t.name: t for t in project.targets}


def _repro(target, case, kind):
    res = make_script(target, case, kind)
    assert "gpu_kernel_fuzz" not in res.script, "the script must not depend on the fuzzer"
    return run_script(res, kind, *target.tolerance(case.torch_dtype))


@pytest.mark.parametrize("name", ["softmax_tail_bug", "softmax_stride_bug", "softmax_grad_tail_bug-backward"])
def test_seeded_bug_reproducer_fails(example, name):
    result = fuzz_target(example[name], DEVICE, iterations=60, seed=1, log=lambda *_: None)
    f = result.findings[0]
    res = _repro(example[name], f.case, f.kind)
    assert res.reproduced, res.output
    assert "AssertionError" in res.output
    assert res.stats and res.stats["kind"] == "numeric", res.stats
    assert res.stats["max_abs_err"] > 10 * res.stats["eager_max_abs_err"]


def test_padded_input_is_rebuilt_with_its_stride(example):
    case = Case("softmax_stride_bug", {"M": 2, "N": 2}, "float32", "normal", "padded", seed=3)
    script = make_script(example["softmax_stride_bug"], case, "numeric").script
    assert "not contiguous" in script and "[..., :2]" in script


@pytest.mark.parametrize("name", ["softmax", "softmax-backward"])
def test_correct_kernel_reproducer_passes(example, name):
    case = Case(name, {"M": 3, "N": 37}, "float16", "normal", "padded", seed=5)
    res = _repro(example[name], case, "numeric")
    assert res.returncode == 0, res.output
    assert not res.reproduced
