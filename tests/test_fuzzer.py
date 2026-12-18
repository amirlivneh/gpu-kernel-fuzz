from pathlib import Path

import pytest
import torch

from gpu_kernel_fuzz.case import Case, build_inputs
from gpu_kernel_fuzz.corpus import Corpus
from gpu_kernel_fuzz.oracle import check, compare
from gpu_kernel_fuzz.project import load_project
from gpu_kernel_fuzz.runner import fuzz_target

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def example():
    project = load_project(ROOT / "projects" / "example-softmax")
    return {t.name: t for t in project.targets}


def test_correct_kernel_has_no_findings(example):
    result = fuzz_target(example["softmax"], DEVICE, iterations=40, seed=1, log=lambda *_: None)
    assert result.findings == []
    assert result.cases == 40


def test_tail_mask_bug_is_found_and_minimized(example):
    result = fuzz_target(example["softmax_tail_bug"], DEVICE, iterations=60, seed=1, log=lambda *_: None)
    assert result.findings, "tail-mask bug not found"
    f = result.findings[0]
    assert f.kind == "numeric"
    n = f.case.dims["N"]
    assert n & (n - 1) != 0, "bug only shows when N is not a power of two"
    assert f.case.dims["M"] == 1 and n <= 3, f"not minimized: {f.case.dims}"
    assert f.case.layout == "contiguous"


def test_stride_bug_is_found_only_with_padded_rows(example):
    result = fuzz_target(example["softmax_stride_bug"], DEVICE, iterations=60, seed=1, log=lambda *_: None)
    assert result.findings, "stride bug not found"
    assert all(f.case.layout == "padded" for f in result.findings)
    assert all(f.kind == "numeric" for f in result.findings)
    assert result.findings[0].case.dims["M"] == 2


def test_padded_inputs_are_rebuilt_identically(example):
    target = example["softmax"]
    case = Case("softmax", {"M": 3, "N": 5}, "float32", "normal", "padded", seed=7)
    a = build_inputs(target, case, "cpu")["x"]
    b = build_inputs(target, case, "cpu")["x"]
    assert not a.is_contiguous()
    assert torch.equal(a, b) and a.stride() == b.stride()
    assert check(target, case, DEVICE).ok


def test_compare_flags_nan_and_numeric_mismatches():
    ref = torch.tensor([1.0, 2.0, float("nan")], dtype=torch.float64)
    assert compare(ref.clone(), ref, 1e-6, 1e-6) is None
    assert compare(torch.tensor([1.0, 2.1, float("nan")]), ref, 1e-6, 1e-6).kind == "numeric"
    # Inputs are finite, so a NaN exact answer is undefined: any output passes.
    assert compare(torch.tensor([1.0, 2.0, 3.0]), ref, 1e-6, 1e-6) is None
    assert compare(torch.tensor([1.0, float("nan"), 3.0]), ref, 1e-6, 1e-6).kind == "nan_mismatch"
    assert compare(torch.tensor([1.0, 2.0]), ref, 1e-6, 1e-6).kind == "shape"


def test_compare_slack_and_flushed_subnormals():
    ref = torch.tensor([1.0, 0.0], dtype=torch.float64)
    out = torch.tensor([1.0, 1e-3])
    assert compare(out, ref, 1e-6, 1e-6).kind == "numeric"
    assert compare(out, ref, 1e-6, 1e-6, slack=torch.tensor([0.0, 2e-3], dtype=torch.float64)) is None
    # A subnormal exact answer returned as zero (flushed, as on a GPU) passes.
    tiny = torch.tensor([3e-39], dtype=torch.float64)
    assert compare(torch.zeros(1), tiny, 0.0, 0.0) is None


def test_cancelling_output_is_judged_against_input_rounding():
    """x - y for nearly equal x, y: the exact answer is tiny next to the
    inputs, so an error of one input rounding step is not a finding; the
    same error on a well-conditioned answer still is."""
    from gpu_kernel_fuzz.oracle import forward_rounding_spread
    from gpu_kernel_fuzz.spec import Target, Tensor

    target = Target("sub", lambda x, y: x - y, lambda x, y: x - y, [Tensor("x", ("N",)), Tensor("y", ("N",))], {})
    case = Case(target="sub", dims={"N": 1}, dtype="float32", values="normal", layout="contiguous", seed=1)

    def judged(x, y, got):
        ref_inputs = {"x": torch.tensor([x], dtype=torch.float64), "y": torch.tensor([y], dtype=torch.float64)}
        exact = ref_inputs["x"] - ref_inputs["y"]
        (spread,) = forward_rounding_spread(target, case, ref_inputs, (exact,))
        return compare(torch.tensor([got]), exact, 0.0, 1e-4, slack=spread)

    # The exact answer is 2**-22; returning 0 is one input rounding step off.
    assert judged(1.0, 1.0 - 2**-22, 0.0) is None
    assert judged(1.0, 0.5, 0.5 + 1e-3).kind == "numeric"


def test_corpus_is_saved_and_replayed(example, tmp_path):
    target = example["softmax"]
    first = fuzz_target(target, DEVICE, iterations=20, seed=2, corpus=Corpus(tmp_path, "ex", "softmax"), log=lambda *_: None)
    saved = (tmp_path / "ex" / "softmax.jsonl").read_text().splitlines()
    assert first.corpus_added == len(saved) > 0
    second = fuzz_target(target, DEVICE, iterations=5, seed=3, corpus=Corpus(tmp_path, "ex", "softmax"), log=lambda *_: None)
    assert second.corpus_replayed == len(saved)


def test_corpus_case_that_starts_failing_is_a_regression(example, tmp_path):
    # Grow a corpus against the correct kernel, then replay it against the
    # buggy one, as if upstream had introduced the bug in a new commit.
    fuzz_target(example["softmax"], DEVICE, iterations=40, seed=4, corpus=Corpus(tmp_path, "ex", "softmax"), log=lambda *_: None)
    buggy = example["softmax_tail_bug"]
    buggy.name = "softmax"  # same target name, new implementation
    try:
        result = fuzz_target(buggy, DEVICE, iterations=0, corpus=Corpus(tmp_path, "ex", "softmax"), log=lambda *_: None)
    finally:
        buggy.name = "softmax_tail_bug"
    assert result.findings and all(f.regression for f in result.findings)


@pytest.mark.skipif(DEVICE != "cpu", reason="interpreter coverage needs TRITON_INTERPRET=1")
def test_interpreter_coverage_sees_mask_patterns_and_kernel_lines(example):
    from gpu_kernel_fuzz.coverage import CoverageTracer

    target = example["softmax"]
    tracer = CoverageTracer()
    full = check(target, Case("softmax", {"M": 2, "N": 64}, "float32", "normal", "contiguous", seed=1), DEVICE, tracer)
    ragged = check(target, Case("softmax", {"M": 2, "N": 63}, "float32", "normal", "contiguous", seed=1), DEVICE, tracer)
    masks = lambda v: {(f[1], f[4]) for f in v.features if f[0] == "mask"}  # noqa: E731
    assert masks(full) == {("load", "full"), ("store", "full")}
    assert masks(ragged) == {("load", "partial"), ("store", "partial")}
    assert any(f[0] == "arc" and f[1] == "kernel" for f in full.features)
    # Only project code is traced: no Triton, torch or numpy frames.
    assert all("site-packages/triton" not in f[2] and "site-packages/torch" not in f[2] for f in full.features)


@pytest.mark.skipif(DEVICE != "cpu", reason="interpreter coverage needs TRITON_INTERPRET=1")
def test_interpreter_feedback_keeps_a_small_corpus_with_the_same_coverage(example, tmp_path):
    target = example["softmax"]
    runs = {}
    for mode in ("input-class", "interpreter"):
        runs[mode] = fuzz_target(
            target, DEVICE, iterations=40, seed=5, corpus=Corpus(tmp_path / mode, "ex", "softmax"), feedback=mode, log=lambda *_: None
        )
    assert runs["interpreter"].corpus_added < runs["input-class"].corpus_added
    assert runs["interpreter"].interpreter_coverage["mask_patterns"] == 4
    assert runs["interpreter"].coverage["mutated"] > 0
    # Replaying the saved corpus rebuilds the coverage, so nothing is re-added.
    again = fuzz_target(target, DEVICE, iterations=0, corpus=Corpus(tmp_path / "interpreter", "ex", "softmax"), feedback="interpreter", log=lambda *_: None)
    assert again.corpus_replayed == runs["interpreter"].corpus_added
    assert again.interpreter_coverage == runs["interpreter"].interpreter_coverage


def test_mutate_case_stays_in_bounds(example):
    import random

    from gpu_kernel_fuzz.case import numel
    from gpu_kernel_fuzz.generate import mutate_case

    target = example["softmax"]
    rng = random.Random(0)
    base = Case("softmax", {"M": 48, "N": 2048}, "float32", "normal", "contiguous", seed=1)
    for _ in range(300):
        c = mutate_case(target, base, rng)
        assert all(target.dims[k].min <= v <= target.dims[k].max for k, v in c.dims.items())
        assert numel(target, c.dims) <= target.max_numel
        base = c


def test_overflow_to_inf_in_output_dtype_is_not_a_mismatch():
    ref = torch.tensor([70000.0, 1.0], dtype=torch.float64)
    out = torch.tensor([float("inf"), 1.0], dtype=torch.float16)
    assert compare(out, ref, 1e-3, 1e-3) is None


# --- Backward passes ---------------------------------------------------------
def test_backward_targets_are_derived_from_declared_ones(example):
    assert "softmax-backward" in example and "softmax_grad_tail_bug-backward" in example
    assert "softmax_tail_bug-backward" not in example
    assert example["softmax-backward"].mode == "backward"


def test_correct_backward_has_no_findings(example):
    result = fuzz_target(example["softmax-backward"], DEVICE, iterations=30, seed=1, log=lambda *_: None)
    assert result.findings == [] and result.error is None
    # The backward kernel ran, so it is not reported as never launched.
    assert not any("_softmax_backward_kernel" in k for k in result.unlaunched_kernels)


def test_backward_only_bug_is_found_and_minimized(example):
    forward = fuzz_target(example["softmax_grad_tail_bug"], DEVICE, iterations=30, seed=1, log=lambda *_: None)
    assert forward.findings == [], "the forward is correct"
    result = fuzz_target(example["softmax_grad_tail_bug-backward"], DEVICE, iterations=60, seed=1, log=lambda *_: None)
    assert result.findings, "backward tail bug not found"
    f = result.findings[0]
    assert f.kind == "numeric" and "grad of 'x'" in f.detail
    n = f.case.dims["N"]
    assert n & (n - 1) != 0 and f.case.dims["M"] == 1 and n <= 3, f"not minimized: {f.case.dims}"


def _torch_target(name, fn, **kw):
    from gpu_kernel_fuzz import Dim, Target, Tensor, backward_target

    t = Target(name, fn, lambda x, w: x * w, [Tensor("x", ("M", "N")), Tensor("w", ("N",))], {"M": Dim(1, 8), "N": Dim(1, 16)}, **kw)
    return backward_target(t)


class _ScaleInPlace(torch.autograd.Function):
    """x * w whose backward overwrites its saved inputs and the upstream grad."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x * w

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dw = (dy * x).sum(0)
        x.copy_(dy * w)  # gradient written into the input's storage
        return x, dw


class _ScaleGradInPlace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x * w

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dw = (dy * x).sum(0)
        return dy.mul_(w), dw  # gradient written into the upstream grad


def test_backward_checks_grads_mutation_and_weight_grads():
    case = Case("t-backward", {"M": 3, "N": 5}, "float32", "normal", "padded", seed=11)
    ok = _torch_target("t", lambda x, w: x * w)
    assert check(ok, case, "cpu").ok
    wrong = _torch_target("t", lambda x, w: x * w.detach() + w.sum() * 0)  # no grad for w
    v = check(wrong, case, "cpu")
    assert v.kind == "numeric" and "grad of 'w'" in v.detail
    assert check(_torch_target("t", _ScaleInPlace.apply), case, "cpu").kind == "input_mutated"
    assert check(_torch_target("t", _ScaleGradInPlace.apply), case, "cpu").kind == "grad_output_mutated"
    assert check(_torch_target("t", _ScaleGradInPlace.apply, mutates_grad_output=True), case, "cpu").ok


def _quant_target(**kw):
    from gpu_kernel_fuzz import Dim, Target, Tensor

    def kernel(x, q):
        return x * q

    return Target(
        "quant",
        kernel,
        kernel,
        [Tensor("x", ("M", "K")), Tensor("q", ("M", "K"), dtype=torch.uint8, int_range=(0, 16))],
        {"M": Dim(min=1, max=64), "K": Dim(min=128, max=4096, choices=(128, 384, 1024, 4096))},
        values=("normal", "sparse"),
        max_numel=1 << 14,
        **kw,
    )


def test_dim_choices_are_respected_by_sampling_mutation_and_shrinking():
    import random

    from gpu_kernel_fuzz.generate import mutate_case, sample_case
    from gpu_kernel_fuzz.oracle import Verdict
    from gpu_kernel_fuzz.shrink import shrink

    t = _quant_target()
    rng = random.Random(0)
    allowed = set(t.dims["K"].choices)
    for _ in range(200):
        c = sample_case(t, rng)
        assert c.dims["K"] in allowed
        assert c.dims["M"] * c.dims["K"] <= t.max_numel or c.dims["K"] == 128
        assert mutate_case(t, c, rng).dims["K"] in allowed
        q = build_inputs(t, c, "cpu")["q"]
        assert q.dtype == torch.uint8 and int(q.max()) < 16
    big = Case("quant", {"M": 4, "K": 4096}, "float32", "normal", "contiguous", 1)
    small, _ = shrink(t, big, Verdict(False, "numeric"), lambda tt, cc: Verdict(False, "numeric"))
    assert small.dims["K"] == 128


def test_sparse_values_include_all_zero_rows():
    t = _quant_target()
    zero_rows = 0
    for seed in range(10):
        x = build_inputs(t, Case("quant", {"M": 8, "K": 128}, "float32", "sparse", "contiguous", seed), "cpu")["x"]
        zero_rows += int((x == 0).all(dim=1).sum())
        assert (x == 0).float().mean() > 0.5
    assert zero_rows > 0


def test_atol_scale_tensor_and_overflow_edge():
    ref = torch.tensor([1000.0, 1.0], dtype=torch.float64)
    out = torch.tensor([1001.0, 1.0])
    # Error 1 on the first element: allowed only where atol is scaled up.
    assert compare(out, ref, 1e-3, 0.0, atol_scale=torch.tensor([2000.0, 1.0])) is None
    assert compare(out, ref, 1e-3, 0.0, atol_scale=torch.tensor([1.0, 2000.0])) is not None
    # 65519 rounds to 65504 in fp16, 65521 to inf; within tolerance either is fine.
    for exact in (65519.0, 65521.0):
        r = torch.tensor([exact], dtype=torch.float64)
        assert compare(torch.tensor([65504.0]).half(), r, 0.0, 1e-3) is None
        assert compare(torch.tensor([float("inf")]).half(), r, 0.0, 1e-3) is None
    assert compare(torch.tensor([float("inf")]).half(), torch.tensor([40000.0], dtype=torch.float64), 0.0, 1e-3) is not None


def test_repro_inputs_match_for_sparse_values_and_int_ranges():
    from gpu_kernel_fuzz.repro import _inputs_code

    t = _quant_target()
    case = Case("quant", {"M": 64, "K": 128}, "float32", "sparse", "contiguous", 3)
    body = "\n".join(_inputs_code(t, case))
    ns = {"torch": torch, "device": "cpu"}
    exec("def make_inputs():\n" + "\n".join("    " + line for line in body.splitlines()), ns)
    got = ns["make_inputs"]()
    want = build_inputs(t, case, "cpu")
    assert torch.equal(got[0], want["x"]) and torch.equal(got[1], want["q"])


def test_project_deadline_stops_replay_and_fuzzing(example, tmp_path):
    """A target started after the project's wall-clock budget ran out
    replays no corpus and fuzzes nothing, but keeps its corpus."""
    import time

    corpus = Corpus(tmp_path, "example-softmax", "softmax")
    fuzz_target(example["softmax"], DEVICE, iterations=10, seed=1, corpus=corpus, log=lambda *_: None)
    saved = len(corpus.entries)
    assert saved > 0
    corpus = Corpus(tmp_path, "example-softmax", "softmax")
    result = fuzz_target(
        example["softmax"], DEVICE, iterations=10, seed=2, corpus=corpus, deadline=time.time() - 1,
        log=lambda *_: None,
    )
    assert result.cases == 0 and result.corpus_replayed == 0
    assert result.replay_skipped == saved
    assert len(Corpus(tmp_path, "example-softmax", "softmax").entries) == saved


def test_shrink_stops_at_its_deadline():
    import time

    from gpu_kernel_fuzz.oracle import Verdict
    from gpu_kernel_fuzz.shrink import shrink

    t = _quant_target()
    big = Case("quant", {"M": 4, "K": 4096}, "float32", "normal", "contiguous", 1)
    calls = []

    def run(tt, cc):
        calls.append(cc)
        return Verdict(False, "numeric")

    small, _ = shrink(t, big, Verdict(False, "numeric"), run, deadline=time.time() - 1)
    assert small == big and calls == []
