"""Memory and race checks, input views, the size dictionary and scheduling."""

import random
from pathlib import Path

import pytest
import torch

from gpu_kernel_fuzz import coverage as cov
from gpu_kernel_fuzz import repro
from gpu_kernel_fuzz.case import VIEWS, Case, build_inputs
from gpu_kernel_fuzz.generate import mutate_case, sample_case, sample_dim
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.project import load_project
from gpu_kernel_fuzz.runner import fuzz_target
from gpu_kernel_fuzz.schedule import Scheduler
from gpu_kernel_fuzz.spec import Dim

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
interpreter_only = pytest.mark.skipif(DEVICE != "cpu", reason="checks run under the CPU interpreter")


@pytest.fixture(scope="module")
def example():
    project = load_project(ROOT / "projects" / "example-softmax")
    return {t.name: t for t in project.targets}


@interpreter_only
def test_unmasked_load_is_reported_although_the_output_is_correct(example):
    result = fuzz_target(example["softmax_oob_bug"], DEVICE, iterations=40, seed=1, log=lambda *_: None)
    assert [f.kind for f in result.findings] == ["out_of_bounds"]
    f = result.findings[0]
    assert "past the end of 'in_ptr'" in f.detail
    n = f.case.dims["N"]
    assert n & (n - 1) != 0, "a power-of-two row fills the block, so nothing is read past it"


@interpreter_only
def test_shared_scratch_element_is_a_data_race(example):
    result = fuzz_target(example["softmax_race_bug"], DEVICE, iterations=40, seed=1, log=lambda *_: None)
    assert [f.kind for f in result.findings] == ["data_race"]
    assert result.findings[0].case.dims["M"] == 2, "one program cannot race"
    assert "scratch_ptr" in result.findings[0].detail


@interpreter_only
def test_correct_kernels_have_no_memory_findings(example):
    for seed in range(3):
        case = Case("softmax", {"M": 5, "N": 37}, "float32", "normal", "padded", seed=seed, view="offset")
        assert check(example["softmax"], case, DEVICE).ok
        assert check(example["softmax-backward"], case, DEVICE).ok


@interpreter_only
@pytest.mark.parametrize("name,kind", [("softmax_oob_bug", "out_of_bounds"), ("softmax_race_bug", "data_race")])
def test_memory_reproducer_reports_the_violation(example, name, kind):
    case = Case(name, {"M": 2, "N": 3}, "float32", "normal", "contiguous", seed=3)
    assert check(example[name], case, DEVICE).kind == kind
    res = repro.run_script(repro.make_script(example[name], case, kind), kind)
    assert res.reproduced, res.output
    assert kind in res.output


@pytest.mark.parametrize("view", VIEWS)
def test_views_hold_the_same_values_in_different_memory(example, view):
    target = example["softmax"]
    plain = build_inputs(target, Case("softmax", {"M": 3, "N": 5}, "float32", "normal", "contiguous", seed=7), "cpu")["x"]
    case = Case("softmax", {"M": 3, "N": 5}, "float32", "normal", "padded", seed=7, view=view)
    a = build_inputs(target, case, "cpu")["x"]
    assert torch.equal(a, plain) and not a.is_contiguous()
    assert a.stride() == build_inputs(target, case, "cpu")["x"].stride()
    expected = {"offset": lambda t: t.storage_offset() > 0, "strided": lambda t: t.stride(-1) == 2,
                "transposed": lambda t: t.stride() == (1, 3)}.get(view)
    assert expected is None or expected(a)
    assert check(target, case, DEVICE).ok


def test_view_reproducer_rebuilds_the_same_tensor(example):
    target = example["softmax_stride_bug"]
    for view in VIEWS:
        case = Case(target.name, {"M": 3, "N": 40}, "float16", "peaked", "padded", seed=11, view=view)
        script = repro.make_script(target, case, "numeric").script
        body = script[script.index("def make_inputs():") :].split("\n\n\n")[0]
        scope = {"torch": torch, "device": "cpu"}
        exec(body, scope)  # noqa: S102 - our own generated code
        (x,) = scope["make_inputs"]()
        want = build_inputs(target, case, "cpu")["x"]
        assert torch.equal(x, want) and x.stride() == want.stride() and x.storage_offset() == want.storage_offset()


def test_new_value_classes():
    from gpu_kernel_fuzz.case import _values

    gen = torch.Generator().manual_seed(0)
    assert not _values((4, 8), "zeros", gen).any()
    assert _values((4, 8), "tiny", gen).abs().max() < 1e-18
    ties = _values((64,), "ties", gen)
    assert ties.unique().numel() <= 5 and torch.equal(ties, ties.round())
    peaked = _values((4000,), "peaked", gen).abs()
    assert peaked.max() > 20 * peaked.median()


def test_sizes_are_aimed_at_kernel_constants():
    rng = random.Random(0)
    dim = Dim(min=1, max=100000)
    draws = [sample_dim(dim, rng, sizes=(48000,)) for _ in range(400)]
    near = [d for d in draws if abs(d - 48000) <= 1 or abs(d - 96000) <= 1]
    assert len(near) > 20
    assert not [d for d in (sample_dim(dim, rng) for _ in range(400)) if abs(d - 48000) <= 1]


@interpreter_only
def test_tracer_collects_launch_constants_and_select_patterns(example):
    target = example["softmax_oob_bug"]
    tracer = cov.CoverageTracer()
    case = Case(target.name, {"M": 2, "N": 64}, "float32", "normal", "contiguous", seed=1)
    verdict = check(target, case, DEVICE, tracer)
    assert 64 in tracer.sizes(), "BLOCK is a constexpr launch argument"
    assert any(f[0] == "select" and f[-1] == "full" for f in verdict.features)
    ragged = check(target, Case(target.name, {"M": 2, "N": 63}, "float32", "normal", "contiguous", seed=1), DEVICE, tracer)
    assert any(f[0] == "select" and f[-1] == "partial" for f in ragged.features)


@interpreter_only
def test_both_tracing_backends_see_the_same_coverage(example, monkeypatch):
    target = example["softmax"]
    case = Case("softmax", {"M": 3, "N": 33}, "float32", "normal", "contiguous", seed=5)
    fast = check(target, case, DEVICE, cov.CoverageTracer()).features
    monkeypatch.setattr(cov, "_monitoring_tool", lambda: None)
    slow = check(target, case, DEVICE, cov.CoverageTracer()).features
    assert fast == slow and any(f[0] == "arc" and f[1] == "kernel" for f in fast)


def test_scheduler_prefers_rare_features_and_cheap_cases():
    def case(n):
        return Case("t", {"N": n}, "float32", "normal", "contiguous", seed=n)

    s = Scheduler()
    for _ in range(200):
        s.observe({"common"})
    s.observe({"common", "rare"})
    s.add(case(1), {"common"}, 0.01)
    s.add(case(2), {"common", "rare"}, 0.01)
    s.add(case(3), {"common", "rare"}, 1.0)
    rng = random.Random(0)
    picks = [s.pick(rng).dims["N"] for _ in range(600)]
    assert picks.count(2) > 5 * picks.count(1)
    assert picks.count(2) > 3 * picks.count(3)


def test_mutation_reaches_every_view_and_splices(example):
    target = example["softmax"]
    rng = random.Random(0)
    base = sample_case(target, rng)
    other = Case("softmax", {"M": 41, "N": 777}, "float16", "ties", "padded", seed=1, view="strided")
    seen_views, spliced = set(), 0
    for _ in range(600):
        c = mutate_case(target, base, rng, (), other)
        seen_views.add(c.view if c.layout == "padded" else "contiguous")
        spliced += c.dims == other.dims
        assert c.layout == "padded" or c.view is None
    assert seen_views == set(VIEWS) | {"contiguous"}
    assert spliced > 20


def test_inventory_counts_triton_kernels_only(tmp_path):
    from gpu_kernel_fuzz import inventory

    pkg = tmp_path / "pkg"
    (pkg / "backends" / "_ascend").mkdir(parents=True)
    (pkg / "ops.py").write_text(
        "import triton\nfrom triton import jit\nimport cute\n\n"
        "@triton.jit\ndef a(x): pass\n\n"
        "@triton.jit(do_not_specialize=['n'])\ndef b(x, n): pass\n\n"
        "@jit\ndef c(x): pass\n\n"
        "@cute.jit\ndef not_triton(x): pass\n\n"
        "def plain(x): pass\n"
    )
    (pkg / "backends" / "_ascend" / "ops.py").write_text("import triton\n\n@triton.jit\ndef d(x): pass\n")
    found = inventory.scan([str(pkg)], exclude=["_ascend"])
    assert sorted(k.rsplit(":", 1)[1] for k in found) == ["a", "b", "c"]
    assert len(inventory.scan([str(pkg)])) == 4



def test_kernel_line_coverage_counts_statement_lines(tmp_path):
    from gpu_kernel_fuzz import inventory

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    src = (
        "import triton\n\n"
        "@triton.jit\n"
        "def k(x, FLAG: tl.constexpr):\n"  # line 4
        '    """Doc."""\n'
        "    y = x + 1\n"  # 6
        "    if FLAG:\n"  # 7
        "        y = y * 2\n"  # 8
        "    return y\n"  # 9
    )
    (pkg / "ops.py").write_text(src)
    path = str(pkg / "ops.py")
    hits = inventory.kernel_line_hits({path: {6, 7, 9, 42}}, [str(pkg)])
    assert hits == {"pkg/ops.py:k": [6, 7, 9]}
    inv = inventory.summarize([str(pkg)], ["pkg/ops.py:k"], line_hits=hits)
    assert inv["line_coverage"] == {"pkg/ops.py:k": [3, 4]}

def test_loud_layout_rejection_is_not_a_finding():
    from gpu_kernel_fuzz.oracle import _rejects_layout

    padded = Case(target="t", dims={"N": 4}, dtype="float32", layout="padded", seed=1, values="normal")
    plain = Case(target="t", dims={"N": 4}, dtype="float32", layout="contiguous", seed=1, values="normal")
    assert _rejects_layout(padded, AssertionError())
    assert _rejects_layout(padded, RuntimeError("input must be contiguous"))
    assert not _rejects_layout(padded, RuntimeError("index out of range"))
    assert not _rejects_layout(plain, AssertionError())


def test_program_ids_accept_wrapped_grid_values():
    import numpy as np
    import triton.language as tl

    from gpu_kernel_fuzz.memcheck import _as_int

    assert _as_int(3) == 3
    assert _as_int(np.int32(4)) == 4
    assert _as_int(tl.constexpr(5)) == 5
    assert _as_int(object(), 1) == 1


@interpreter_only
def test_same_value_stores_are_benign_with_mixed_dtypes():
    # Two programs store the same value into one fp16 element (as fla's
    # gated-norm backward does for rows its tiles share) while each writes
    # its own fp32 element: no race. A different value still is one.
    import triton
    import triton.language as tl

    from gpu_kernel_fuzz import memcheck

    @triton.jit
    def shared_store(half_ptr, single_ptr, val_ptr):
        pid = tl.program_id(0)
        tl.store(half_ptr, tl.load(val_ptr + pid).to(tl.float16))
        tl.store(single_ptr + pid, pid.to(tl.float32))

    memcheck.install()
    for vals, races in (([1.5, 1.5], 0), ([1.5, 2.5], 1)):
        half, single = torch.zeros(1, dtype=torch.float16), torch.zeros(2)
        with memcheck.watch() as violations:
            shared_store[(2,)](half, single, torch.tensor(vals))
        assert [v.kind for v in violations] == ["data_race"] * races


def test_hung_target_is_killed_and_reported(tmp_path, monkeypatch, capsys):
    import json

    from gpu_kernel_fuzz import cli

    proj = tmp_path / "hang"
    proj.mkdir()
    (proj / "project.yaml").write_text(
        "name: hang\nrepo: ''\nlanguage: triton\nrequires_gpu: false\ninstall: []\ntargets: targets.py\n"
    )
    (proj / "targets.py").write_text(
        "import time\n"
        "import torch\n"
        "from gpu_kernel_fuzz import Dim, Target, Tensor\n"
        "def hang(x):\n"
        "    time.sleep(3600)\n"
        "def ok(x):\n"
        "    return x * 2\n"
        "def ref(x):\n"
        "    return x * 2\n"
        "TARGETS = [\n"
        "    Target('hang', hang, ref, [Tensor('x', ('N',))], {'N': Dim(min=1, max=8)}),\n"
        "    Target('ok', ok, ref, [Tensor('x', ('N',))], {'N': Dim(min=1, max=8)}),\n"
        "]\n"
    )
    monkeypatch.setenv("GKF_HANG_GRACE_SECONDS", "3")
    out = tmp_path / "out"
    code = cli.main([
        "run", str(proj), "--device", "cpu", "--total-seconds", "4", "--jobs", "2",
        "--iterations", "1000000", "--out", str(out), "--no-repro-run",
    ])
    assert code == 2  # a target that could not finish counts as a setup error
    assert "hang: did not finish" in capsys.readouterr().out
    report = json.loads((out / "findings.json").read_text())
    errors = {t["target"]: t.get("error") for t in report["targets"]}
    assert errors["hang"] and not errors["ok"]
