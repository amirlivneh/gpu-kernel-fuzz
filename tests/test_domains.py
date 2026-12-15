"""Inputs with a restricted domain, output-scaled tolerances and documented limits."""

import torch

from gpu_kernel_fuzz import Dim, Target, Tensor
from gpu_kernel_fuzz.case import Case, build_inputs
from gpu_kernel_fuzz.oracle import check
from gpu_kernel_fuzz.repro import make_script, run_script

DIMS = {"M": Dim(1, 8), "N": Dim(1, 64)}


def decay(x, g):
    return x * g.exp()


def decay_ref(x, g):
    return x * g.exp()


def _target(**options):
    inputs = [Tensor("x", ("M", "N")), Tensor("g", ("M", "N"), map="log_sigmoid")]
    return Target("decay", decay, decay_ref, inputs, DIMS, **options)


def _case(**fields):
    base = dict(target="decay", dims={"M": 3, "N": 40}, dtype="float16", values="large", layout="contiguous", seed=5)
    return Case(**{**base, **fields})


def test_mapped_values_are_in_the_domain_and_rounded_once():
    inputs = build_inputs(_target(), _case(), "cpu")
    g = inputs["g"]
    assert g.dtype == torch.float16 and bool((g <= 0).all())
    # The same draw without the map: the map was applied before rounding.
    raw = build_inputs(Target("decay", decay, decay_ref, [Tensor("x", ("M", "N")), Tensor("g", ("M", "N"))], DIMS), _case(), "cpu")
    assert torch.equal(inputs["x"], raw["x"])
    assert not torch.equal(g, raw["g"])
    unit = Target("u", decay, decay_ref, [Tensor("x", ("M", "N"), map="unit_norm"), Tensor("g", ("M", "N"), map="sigmoid")], DIMS)
    inputs = build_inputs(unit, _case(dtype="float32"), "cpu")
    torch.testing.assert_close(inputs["x"].norm(dim=-1), torch.ones(3))
    assert bool(((inputs["g"] >= 0) & (inputs["g"] <= 1)).all())


def test_reproducer_rebuilds_mapped_inputs():
    target = _target()
    case = _case()
    script = make_script(target, case, "numeric").script
    assert "torch.nn.functional.logsigmoid(" in script
    scope: dict = {"__name__": "repro"}
    exec(compile(script.split("x, g = make_inputs()")[0], "repro", "exec"), scope)
    x, g = scope["make_inputs"]()
    want = build_inputs(target, case, "cpu")
    assert torch.equal(x, want["x"]) and torch.equal(g, want["g"])


def cancel(x):
    # float32 sums that cancel: elements near zero carry the rounding of the large ones.
    return (x.float() * 1000.0 + x.float().flip(-1)) - x.float() * 1000.0


def cancel_ref(x):
    return x.flip(-1)


def test_output_scaled_tolerance_accepts_cancellation_but_not_bugs():
    inputs = [Tensor("x", ("M", "N"))]
    case = Case("cancel", {"M": 2, "N": 33}, "float32", "peaked", "contiguous", seed=3)
    strict = Target("cancel", cancel, cancel_ref, inputs, DIMS)
    assert check(strict, case, "cpu").kind == "numeric"
    scaled = Target("cancel", cancel, cancel_ref, inputs, DIMS, atol_scale="output", tolerances={torch.float32: (1e-3, 1e-3)})
    assert check(scaled, case, "cpu").ok
    wrong = Target("cancel", lambda x: cancel(x) * 1.1, cancel_ref, inputs, DIMS, atol_scale="output", tolerances={torch.float32: (1e-3, 1e-3)})
    assert check(wrong, case, "cpu").kind == "numeric"


def test_output_scaled_reproducer_uses_the_same_scale():
    inputs = [Tensor("x", ("M", "N"))]
    case = Case("cancel", {"M": 2, "N": 33}, "float32", "peaked", "contiguous", seed=3)
    scaled = Target("cancel", cancel, cancel_ref, inputs, DIMS, atol_scale="output", tolerances={torch.float32: (1e-3, 1e-3)})
    result = run_script(make_script(scaled, case, "numeric"), "numeric", 1e-3, 1e-3)
    assert result.returncode == 0, result.output


def picky(x):
    if x.shape[-1] % 2:
        raise AssertionError(f"picky requires even N, got N={x.shape[-1]}")
    if x.shape[-1] == 4:
        raise RuntimeError("boom")
    return x * 2


def test_documented_limit_is_invalid_and_other_errors_are_findings():
    target = Target("picky", picky, lambda x: x * 2, [Tensor("x", ("M", "N"))], DIMS, unsupported=(r"requires even N",))
    odd = Case("picky", {"M": 1, "N": 5}, "float32", "normal", "contiguous", seed=1)
    verdict = check(target, odd, "cpu")
    assert verdict.ok and verdict.kind == "invalid"
    assert check(target, Case("picky", {"M": 1, "N": 4}, "float32", "normal", "contiguous", seed=1), "cpu").kind == "exception"
    assert check(target, Case("picky", {"M": 1, "N": 6}, "float32", "normal", "contiguous", seed=1), "cpu").kind == "pass"
