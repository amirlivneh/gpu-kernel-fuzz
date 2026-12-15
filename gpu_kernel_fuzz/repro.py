"""Standalone reproduction scripts for findings.

``make_script`` turns a minimized case into a short Python script that a
project's maintainers can copy, paste and run with only PyTorch and their own
package installed: it imports the public API the target calls, rebuilds the
exact inputs, runs the one check that failed, prints what it got and what it
expected, and exits 1 when the bug shows (0 when it does not).

The kernel wrapper and reference are copied from the project's targets.py
(with the module-level helpers and imports they use), so the script calls the
same code the fuzzer did.

``run_script`` executes it in a fresh interpreter, so each report carries the
script's real output, not a paraphrase of the fuzzer's.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import random
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Optional

import torch

from .case import VALUE_MAPS, Case, build_inputs, dtype_name, view_plan
from .oracle import _GRAD_SEED_OFFSET
from .spec import Target

# Tensors with at most this many elements are written out as literals; larger
# ones are regenerated from the case seed with the same calls the fuzzer used.
LITERAL_MAX_NUMEL = 32

# Modules whose names are not "the API under test".
_GENERIC_MODULES = ("torch", "numpy", "math", "random", "functools", "typing", "einops", "triton")

# Expression (in terms of `shape` and `gen`) for each value distribution; the
# same calls, in the same order, as case._values.
_DIST_EXPR = {
    "normal": "torch.randn(shape, generator=gen)",
    "small": "torch.randn(shape, generator=gen) * 1e-3",
    "large": "torch.randn(shape, generator=gen) * 30.0",
    "mixed_scale": "torch.randn(shape, generator=gen) * torch.pow(10.0, torch.randint(-3, 3, shape, generator=gen).float())",
    "constant": "torch.full(shape, float(torch.randn((), generator=gen)))",
    "positive": "torch.rand(shape, generator=gen) + 0.1",
    "unit": "torch.rand(shape, generator=gen) * 2.0 - 1.0",
    "sparse": (
        "(lambda v, keep: v * (keep & (torch.rand(shape[:-1] + (1,), generator=gen) < 0.5) if len(shape) >= 2 else keep))"
        "(torch.randn(shape, generator=gen), torch.rand(shape, generator=gen) < 0.5)"
    ),
    "zeros": "torch.zeros(shape)",
    "tiny": "torch.randn(shape, generator=gen) * 1e-20",
    "peaked": "torch.randn(shape, generator=gen) * (1.0 + 99.0 * (torch.rand(shape, generator=gen) < 0.02))",
    "ties": "torch.randint(-2, 3, shape, generator=gen).float()",
}

_VIEW_NOTE = {
    None: "a slice of a wider buffer (row stride {stride})",
    "poison": "a slice of a wider buffer whose padding is NaN",
    "offset": "a slice that starts inside a wider buffer whose padding is NaN",
    "strided": "every other element of a buffer twice as wide",
    "transposed": "a transposed view (the last two dims are stored swapped)",
}


MEMORY_KINDS = ("out_of_bounds", "data_race")

# Reproducers for memory and race findings run the call under the checker
# that found them; nothing on a GPU reports these without Compute Sanitizer.
_MEMCHECK_HEAD = [
    "# Bounds and race checks for Triton's CPU interpreter, from gpu-kernel-fuzz",
    "# (https://github.com/amirlivneh/gpu-kernel-fuzz). Run with TRITON_INTERPRET=1.",
    "from gpu_kernel_fuzz import memcheck",
    "",
    "memcheck.install()",
]
_MEMCHECK_TAIL = [
    "for v in violations:",
    '    print(f"{v.kind}: {v.detail}")',
    'assert not violations, "the kernel touches memory it should not"',
]


def _indent(lines: list[str]) -> list[str]:
    return ["    " + line if line else line for line in lines]



@dataclass
class ReproResult:
    script: str
    api: str  # the upstream function or class the target calls
    returncode: Optional[int] = None  # None: not run
    output: str = ""
    stats: Optional[dict] = None

    @property
    def reproduced(self) -> bool:
        return bool(self.returncode) and self.stats is not None


# --- Source extraction -------------------------------------------------------
def _names_used(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _module_parts(module) -> tuple[dict, dict, list]:
    """(imports, defs, order) of a module's top level.

    imports: bound name -> (import statement for that name alone, module)
    defs: name -> (source segment, ast node) for functions and assignments
    """
    src = inspect.getsource(module)
    tree = ast.parse(src)
    src_lines = src.splitlines()

    def segment(node) -> str:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return "\n".join(src_lines[start - 1 : node.end_lineno])

    imports: dict[str, tuple[str, str]] = {}
    defs: dict[str, tuple[str, ast.AST]] = {}
    order: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                bound = a.asname or a.name.split(".")[0]
                stmt = f"import {a.name}" + (f" as {a.asname}" if a.asname else "")
                imports[bound] = (stmt, a.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                bound = a.asname or a.name
                stmt = f"from {node.module} import {a.name}" + (f" as {a.asname}" if a.asname else "")
                imports[bound] = (stmt, node.module)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = (segment(node), node)
            order.append(node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name not in ("TARGETS",):
                defs[name] = (segment(node), node)
                order.append(name)
    return imports, defs, order


def _closure(roots: list[str], imports: dict, defs: dict) -> tuple[list[str], list[str]]:
    """Definitions and imports reachable from the root functions."""
    need_defs: set[str] = set()
    need_imports: set[str] = set()
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name in need_defs or name not in defs:
            continue
        need_defs.add(name)
        for used in _names_used(defs[name][1]):
            if used in defs:
                todo.append(used)
            elif used in imports:
                need_imports.add(used)
    return sorted(need_defs), sorted(need_imports)


def _api_name(fn_name: str, imports: dict, defs: dict) -> str:
    """The upstream function or class the kernel wrapper calls."""
    _, used_imports = _closure([fn_name], imports, defs)
    for name in used_imports:
        root = imports[name][1].split(".")[0]
        if root not in _GENERIC_MODULES and root not in sys.stdlib_module_names and root != "gpu_kernel_fuzz":
            return name
    return fn_name


# --- Script assembly ---------------------------------------------------------
def _literal(t: torch.Tensor) -> str:
    vals = t.detach().cpu().to(torch.float64 if t.dtype.is_floating_point else torch.int64).tolist()
    return repr(vals).replace("inf", "float('inf')").replace("nan", "float('nan')")


def _inputs_code(target: Target, case: Case) -> list[str]:
    """Body of make_inputs(): rebuild the case's tensors exactly."""
    tensors = build_inputs(target, case, "cpu")
    lines: list[str] = []
    generated = any(t.numel() > LITERAL_MAX_NUMEL for t in tensors.values())
    if generated:
        lines.append(f"gen = torch.Generator().manual_seed({case.seed})")
    pad_rng = random.Random(case.seed)
    for arg in target.inputs:
        shape = tuple(case.dims[d] for d in arg.dims)
        dtype = arg.dtype or case.torch_dtype
        dist = arg.values or case.values
        if generated:
            # Every tensor draws from the generator in order, even small ones.
            if dtype.is_floating_point and dist == "sparse":
                # Half the elements zero, and (2D and up) half the rows all zero.
                expr = f"torch.randn({shape!r}, generator=gen) * (torch.rand({shape!r}, generator=gen) < 0.5)"
                if len(shape) >= 2:
                    expr += f" * (torch.rand({shape[:-1] + (1,)!r}, generator=gen) < 0.5)"
                expr = f"({expr})"
            elif dtype.is_floating_point:
                expr = _DIST_EXPR[dist].replace("shape", repr(shape))
                if " * " in expr or " + " in expr:
                    expr = f"({expr})"
            else:
                if arg.int_range is not None:
                    lo, hi = arg.int_range
                else:
                    lo, hi = 0, max(1, case.dims[arg.dims[-1]]) if arg.dims else 1
                expr = f"torch.randint({lo}, {hi}, {shape!r}, generator=gen)"
        else:
            expr = f"torch.tensor({_literal(tensors[arg.name])})"
        if generated and dtype.is_floating_point and arg.map is not None:
            expr = VALUE_MAPS[arg.map][1].replace("(v", f"({expr}", 1)
        tdtype = f"torch.{dtype_name(dtype)}"
        plan = view_plan(shape, case.view, pad_rng) if case.layout == "padded" else None
        if plan is not None:
            buf, fill, op = plan
            note = _VIEW_NOTE[case.view].format(stride=buf[-1])
            if op[0] == "transpose":
                index = ".transpose(-1, -2)"
            elif op[3] != 1:
                index = f"[..., ::{op[3]}]"
            elif op[1]:
                index = f"[..., {op[1]}:{op[2]}]"
            else:
                index = f"[..., :{op[2]}]"
            if fill != fill and dtype.is_floating_point:
                alloc = f"torch.full({buf!r}, float('nan'), dtype={tdtype}, device=device)"
            else:
                alloc = f"torch.zeros({buf!r}, dtype={tdtype}, device=device)"
            lines += [
                f"# {arg.name} has shape {shape} but is not contiguous: {note}",
                f"{arg.name} = {alloc}{index}",
                f"{arg.name}.copy_({expr})",
            ]
        else:
            lines.append(f"{arg.name} = {expr}.to({tdtype}).to(device)")
    names = [a.name for a in target.inputs]
    lines.append("return " + ", ".join(names) + ("," if len(names) == 1 else ""))
    return lines


def _call(fn: str, args: list[str], params: dict) -> str:
    return f"{fn}(" + ", ".join(list(args) + [f"{k}={v!r}" for k, v in params.items()]) + ")"


def _ref_shape(target: Target, case: Case) -> tuple[bool, int]:
    """(reference returns a tuple, number of tensor outputs)."""
    inputs = build_inputs(target, case, "cpu")
    inputs = {k: v.double() if v.is_floating_point() else v for k, v in inputs.items()}
    try:
        out = target.reference(**inputs, **case.params)
    except Exception:  # noqa: BLE001
        return False, 1
    if isinstance(out, torch.Tensor):
        return False, 1
    return True, sum(isinstance(o, torch.Tensor) for o in out)


def _forward_code(target: Target, kind: str, case: Case, kfn: str, rfn: str, api: str) -> list[str]:
    atol, rtol = target.tolerance(case.torch_dtype)
    names = [a.name for a in target.inputs]
    p = case.params
    unpack = ", ".join(names) + ("," if len(names) == 1 else "")
    if kind == "input_mutated":
        return [
            f"{unpack} = make_inputs()",
            f"{_call(kfn, names, p)}",
            "",
            "pristine = make_inputs()",
            f"changed = [name for name, a, b in zip({names!r}, ({unpack}), pristine) if not torch.equal(a, b)]",
            'print("inputs modified in place:", changed)',
            'assert not changed, "the call should not modify its inputs"',
        ]
    if kind == "nondeterministic":
        return [
            f"first = {_call(kfn, ['*make_inputs()'], p)}",
            f"second = {_call(kfn, ['*make_inputs()'], p)}",
            'assert torch.equal(first, second), "two calls on identical inputs differ"'
            if not _ref_shape(target, case)[0]
            else 'assert all(torch.equal(a, b) for a, b in zip(first, second)), "two calls on identical inputs differ"',
        ]
    if kind in MEMORY_KINDS:
        return [
            *_MEMCHECK_HEAD,
            f"{unpack} = make_inputs()",
            "with memcheck.watch() as violations:",
            f"    out = {_call(kfn, names, p)}",
            *_MEMCHECK_TAIL,
        ]
    if kind == "exception" or kind.startswith("sanitizer"):
        return [
            f"{unpack} = make_inputs()",
            f"out = {_call(kfn, names, p)}",
            "if device == 'cuda':",
            "    torch.cuda.synchronize()",
            'print("no error")',
        ]
    is_tuple, n = _ref_shape(target, case)
    exact = (f"{rfn}(" + ", ".join([f"exact({a})" for a in names] + [f"{k}={v!r}" for k, v in p.items()]) + ")")
    lines = [
        "def exact(t):",
        '    """float64 CPU copy: the reference runs on it to get the exact answer."""',
        "    return t.detach().cpu().double() if t.is_floating_point() else t.cpu()",
        "",
        "",
        f"{unpack} = make_inputs()",
        f"out = {_call(kfn, names, p)}",
        f"expected = {exact}",
        f"pytorch = {_call(rfn, ['*make_inputs()'], p)}  # the same reference in {case.dtype}, for scale",
        "",
    ]
    if target.atol_scale is not None:
        if target.atol_scale == "output":
            # Elements are sums that cancel, so one near zero is only as
            # accurate as the largest elements of the output.
            largest = "float({e}.abs()[{e}.isfinite()].max()) if {e}.isfinite().any() else 0.0"
            if is_tuple:
                scale_call = "tuple(" + largest.format(e="e") + " for e in expected)"
            else:
                scale_call = largest.format(e="expected")
            scale_note = "atol is relative to the largest expected magnitude"
        else:
            # The kernel's allowed rounding grows with the size of the terms it
            # sums (e.g. sum_k |a * w| for a matmul), not with |out|.
            sname = target.atol_scale.__name__
            scale_call = f"{sname}(" + ", ".join([f"exact({a})" for a in names] + [f"{k}={v!r}" for k, v in p.items()]) + ")"
            scale_note = "per-element atol multiplier"
        check = (
            "    allowed = {atol!r} * s + {rtol!r} * e.abs()\n"
            "    err = (o.cpu().double() - e).abs()\n"
            "    assert bool((err <= allowed).all()), "
            "f\"{{int((~(err <= allowed)).sum())}} of {{err.numel()}} elements outside the allowed error\""
        ).format(atol=atol, rtol=rtol)
        lines += [f"scale = {scale_call}  # {scale_note}"]
        if is_tuple:
            lines += [
                "scales = scale if isinstance(scale, tuple) else (scale,) * len(out)",
                "for i, (o, e, t, s) in enumerate(zip(out, expected, pytorch, scales)):",
                f'    print(f"output {{i}}: max abs error {api} {{(o.cpu().double() - e).abs().max().item():.3g}}, '
                f'PyTorch {case.dtype} {{(t.cpu().double() - e).abs().max().item():.3g}}")',
                check,
            ]
        else:
            lines += [
                f'print(f"max abs error: {api} {{(out.cpu().double() - expected).abs().max().item():.3g}}, '
                f'PyTorch {case.dtype} {{(pytorch.cpu().double() - expected).abs().max().item():.3g}}")',
                "o, e, s = out, expected, scale",
                check.replace("\n    ", "\n").removeprefix("    "),
            ]
        return lines
    if is_tuple:
        lines += [
            "for i, (o, e, t) in enumerate(zip(out, expected, pytorch)):",
            f'    print(f"output {{i}}: max abs error {api} {{(o.cpu().double() - e).abs().max().item():.3g}}, '
            f'PyTorch {case.dtype} {{(t.cpu().double() - e).abs().max().item():.3g}}")',
            f"    torch.testing.assert_close(o.cpu(), e.to(o.dtype), atol={atol!r}, rtol={rtol!r})",
        ]
    else:
        lines += [
            f'print(f"max abs error: {api} {{(out.cpu().double() - expected).abs().max().item():.3g}}, '
            f'PyTorch {case.dtype} {{(pytorch.cpu().double() - expected).abs().max().item():.3g}}")',
            f"torch.testing.assert_close(out.cpu(), expected.to(out.dtype), atol={atol!r}, rtol={rtol!r})",
        ]
    return lines


def _backward_code(target: Target, kind: str, case: Case, kfn: str, rfn: str, api: str) -> list[str]:
    atol, rtol = target.tolerance(case.torch_dtype)
    names = [a.name for a in target.inputs]
    grads = target.differentiable_inputs()
    p = case.params
    unpack = ", ".join(names) + ("," if len(names) == 1 else "")
    is_tuple, _ = _ref_shape(target, case)
    expr = _DIST_EXPR[case.values].replace("shape", "o.shape")
    if " * " in expr or " + " in expr:
        expr = f"({expr})"

    def leaves(prefix_expr: str, suffix: str) -> list[str]:
        # e.g. X, W = (t.detach().requires_grad_() for t in make_inputs())
        out = [f"{', '.join(n + suffix for n in names)}{',' if len(names) == 1 else ''} = {prefix_expr}"]
        out += [f"{n}{suffix}.requires_grad_()" for n in grads]
        return out

    grad_out = [
        f"gen = torch.Generator().manual_seed({case.seed + _GRAD_SEED_OFFSET})",
        f"grad_out = [{expr}.to(o.dtype).to(device) for o in outs]  # random upstream gradient",
    ]
    lines = [
        f"{unpack} = (t.detach() for t in make_inputs())",
        *[f"{n}.requires_grad_()" for n in grads],
        f"out = {_call(kfn, names, p)}",
        "outs = " + ("[o for o in out if o.requires_grad]" if is_tuple else "[out]"),
        *grad_out,
    ]
    if kind == "input_mutated":
        return lines + [
            "torch.autograd.backward(outs, grad_out)",
            "",
            "pristine = make_inputs()",
            f"changed = [name for name, a, b in zip({names!r}, ({unpack}), pristine) if not torch.equal(a.detach(), b)]",
            'print("inputs modified in place by forward+backward:", changed)',
            'assert not changed, "forward and backward should not modify the inputs"',
        ]
    if kind == "grad_output_mutated":
        return lines + [
            "saved = [g.clone() for g in grad_out]",
            "torch.autograd.backward(outs, grad_out)",
            'assert all(torch.equal(a, b) for a, b in zip(grad_out, saved)), "backward modified grad_output in place"',
        ]
    if kind == "nondeterministic":
        return [
            "def gradients():",
            *("    " + line for line in lines),
            "    torch.autograd.backward(outs, grad_out)",
            f"    return [{', '.join(n + '.grad' for n in grads)}]",
            "",
            "",
            "first, second = gradients(), gradients()",
            f"differ = [n for n, a, b in zip({grads!r}, first, second) if not torch.equal(a, b)]",
            'print("gradients that differ between two identical runs:", differ)',
            "assert not differ",
        ]
    if kind in MEMORY_KINDS:
        return [
            *_MEMCHECK_HEAD,
            "with memcheck.watch() as violations:",
            *_indent(lines),
            "    torch.autograd.backward(outs, grad_out)",
            *_MEMCHECK_TAIL,
        ]
    if kind == "exception" or kind.startswith("sanitizer"):
        return lines + ["torch.autograd.backward(outs, grad_out)", 'print("no error")']
    ref_outs = "[o for o in ref if o.requires_grad]" if is_tuple else "[ref]"
    return [
        *lines,
        "torch.autograd.backward(outs, grad_out)",
        "",
        "# Exact gradients: float64 autograd through the reference, same inputs and grad_out.",
        *leaves("(t.detach().cpu().double() for t in make_inputs())", "64"),
        f"ref = {_call(rfn, [n + '64' for n in names], p)}",
        f"torch.autograd.backward({ref_outs}, [g.cpu().double() for g in grad_out])",
        "",
        f"# For scale: PyTorch's own autograd through the reference in {case.dtype} (on CPU).",
        *leaves("(t.detach().cpu() for t in make_inputs())", "_pt"),
        f"ref = {_call(rfn, [n + '_pt' for n in names], p)}",
        f"torch.autograd.backward({ref_outs}, [g.cpu() for g in grad_out])",
        "",
        "",
        "",
        "def grad(t):",
        '    """The gradient of t; an input the backward does not use has a zero gradient."""',
        "    return torch.zeros_like(t) if t.grad is None else t.grad",
        "",
        "",
        "checks = [" + ", ".join(f"({n!r}, grad({n}), grad({n}64), grad({n}_pt))" for n in grads) + "]",
        "for name, got, want, pt in checks:",
        f'    print(f"grad of {{name}}: max abs error {api} {{(got.cpu().double() - want).abs().max().item():.3g}}, '
        f'PyTorch {case.dtype} {{(pt.double() - want).abs().max().item():.3g}}")',
        "for name, got, want, pt in checks:",
        "    # Gradients are sums of products, so atol scales with the largest magnitude involved.",
        "    scale = max([1.0, want.abs().max().item()] + [g.abs().max().item() for g in grad_out])",
        f"    torch.testing.assert_close(got.cpu(), want.to(got.dtype), atol={atol!r} * scale, rtol={rtol!r}, "
        'msg=lambda m: f"grad of {name}: {m}")',
    ]


def _autotune_pins(target: Target, case: Case) -> list[str]:
    """Lines pinning the autotune configs the case ran (empty if none)."""
    if case.tune is None:
        return []
    from .oracle import check
    from .tuning import pin_code

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return pin_code(check(target, case, device).configs)
    except Exception:  # noqa: BLE001 - a reproducer without pins is still useful
        return []


def make_script(target: Target, case: Case, kind: str) -> ReproResult:
    module = sys.modules[target.kernel.__module__]
    imports, defs, order = _module_parts(module)
    kfn, rfn = target.kernel.__name__, target.reference.__name__
    roots = [kfn, rfn] + ([target.atol_scale.__name__] if callable(target.atol_scale) else [])
    need_defs, need_imports = _closure(roots, imports, defs)
    api = target.api or _api_name(kfn, imports, defs)
    import_lines = ["import torch"] + [imports[n][0] for n in need_imports if n != "torch"]
    def_src = [defs[n][0] for n in order if n in need_defs]
    code = (_backward_code if target.mode == "backward" else _forward_code)(target, kind, case, kfn, rfn, api)
    pins = _autotune_pins(target, case)
    script = "\n".join(
        [
            "\n".join(import_lines),
            "",
            "",
            "\n\n\n".join(def_src),
            "",
            "",
            *(["\n".join(pins), "", ""] if pins else []),
            'device = "cuda" if torch.cuda.is_available() else "cpu"  # on CPU, run with TRITON_INTERPRET=1',
            "",
            "",
            "def make_inputs():\n" + textwrap.indent("\n".join(_inputs_code(target, case)), "    "),
            "",
            "",
            "\n".join(code),
        ]
    )
    return ReproResult(script=script.strip() + "\n", api=api)


# Runs the script in a fresh interpreter: fills Triton interpreter gaps when
# there is no GPU, executes the script in a namespace it keeps (also when the
# script fails), and writes numbers for the report from that namespace.
_RUNNER = r"""
import json, os, sys, traceback
import torch
if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"
    from gpu_kernel_fuzz.interpreter_compat import install
    install()
from gpu_kernel_fuzz.repro import collect_stats
path, stats_path, kind = sys.argv[1:4]
atol, rtol = float(sys.argv[4]), float(sys.argv[5])
g = {"__name__": "__main__", "__file__": path}
code = 0
try:
    exec(compile(open(path).read(), "repro.py", "exec"), g)
except BaseException as exc:
    if isinstance(exc, SystemExit) and not exc.code:
        pass
    else:
        traceback.print_exc()
        code = 1
try:
    stats = collect_stats(g, kind, atol, rtol) if code else None
except Exception:
    stats = None
json.dump({"stats": stats}, open(stats_path, "w"))
sys.exit(code)
"""


def _worst(got: torch.Tensor, want: torch.Tensor, atol: float, rtol: float) -> Optional[dict]:
    o = got.detach().cpu().double()
    r = want.detach().cpu().to(got.dtype).double()
    if o.shape != r.shape:
        return {"kind": "shape"}
    bad_nan = (o.isnan() != r.isnan()) | (o.isinf() != r.isinf())
    if bad_nan.any():
        idx = tuple(int(i) for i in bad_nan.nonzero()[0])
        return {"kind": "nan_mismatch", "index": idx, "got": o[idx].item(), "expected": want.detach().cpu().double()[idx].item()}
    finite = r.isfinite()
    err = torch.where(finite, (o - r).abs(), torch.zeros_like(o))
    bad = (err > atol + rtol * r.abs()) & finite
    if not bad.any():
        return None
    idx = tuple(int(i) for i in (err == err.max()).nonzero()[0])
    return {"kind": "numeric", "index": idx, "got": o[idx].item(), "expected": r[idx].item(),
            "max_abs_err": err.max().item(), "bad": int(bad.sum()), "numel": o.numel()}


def _max_err(t: torch.Tensor, want: torch.Tensor) -> float:
    e = (t.detach().cpu().double() - want.detach().cpu().double()).abs()
    e = e[e.isfinite()]
    return e.max().item() if e.numel() else 0.0


def collect_stats(g: dict, kind: str, atol: float, rtol: float) -> Optional[dict]:
    """Numbers for the report, from the namespace of a failed script run."""
    if kind == "input_mutated":
        return {"changed": g.get("changed")}
    if kind == "nondeterministic":
        return {"differ": g.get("differ")}
    if kind in ("exception", "grad_output_mutated") + MEMORY_KINDS or kind.startswith("sanitizer"):
        return {"kind": kind}
    if "checks" in g:  # backward
        rows = [(f"grad of {n}", got, want, pt, max([1.0, want.abs().max().item()] + [x.abs().max().item() for x in g["grad_out"]]))
                for n, got, want, pt in g["checks"]]
    else:
        out, exp, pt = g.get("out"), g.get("expected"), g.get("pytorch")
        if isinstance(out, torch.Tensor):
            out, exp, pt = (out,), (exp,), (pt,)
        # A plain number per output is the "output" atol scale; a tensor
        # scale (a callable atol_scale) is not applied here.
        scales = g.get("scale", 1.0)
        scales = scales if isinstance(scales, tuple) else (scales,) * len(out)
        rows = [(f"output {i}", o, e, t, s if isinstance(s, float) else 1.0) for i, (o, e, t, s) in enumerate(zip(out, exp, pt, scales))]
    for what, got, want, pt, scale in rows:
        w = _worst(got, want, atol * scale, rtol)
        if w:
            w.update(what=what, eager_max_abs_err=_max_err(pt, want))
            if w["kind"] == "nan_mismatch":
                # Does PyTorch's own low-precision result go non-finite at the same spot?
                w["eager_nonfinite_too"] = not bool(pt.detach().cpu()[tuple(w["index"])].isfinite())
            return w
    return None


def run_script(
    result: ReproResult, kind: str, atol: float = 0.0, rtol: float = 0.0, timeout: float = 300.0, max_lines: int = 40
) -> ReproResult:
    """Run the script in a fresh interpreter and record its output."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "repro.py")
        runner = os.path.join(tmp, "run_repro.py")
        stats_path = os.path.join(tmp, "stats.json")
        with open(path, "w") as fh:
            fh.write(result.script)
        with open(runner, "w") as fh:
            fh.write(_RUNNER)
        try:
            proc = subprocess.run(
                [sys.executable, "-W", "ignore", runner, path, stats_path, kind, str(atol), str(rtol)],
                cwd=tmp, capture_output=True, text=True, timeout=timeout,
            )
            out, code = (proc.stdout + proc.stderr).strip(), proc.returncode
        except subprocess.TimeoutExpired:
            out, code = f"timed out after {timeout:.0f}s", -1
        # Drop the runner's own frames from tracebacks.
        lines = [
            l for l in out.replace(tmp + os.sep, "").splitlines()
            if "run_repro.py" not in l and "exec(compile(" not in l and l.strip(" ~^")  # caret-only lines are noise
        ]
        if len(lines) > max_lines:
            lines = lines[:5] + [f"... ({len(lines) - max_lines + 5} lines omitted) ..."] + lines[-(max_lines - 6):]
        result.output = "\n".join(lines)
        result.returncode = code
        try:
            with open(stats_path) as fh:
                result.stats = json.load(fh)["stats"]
        except (OSError, ValueError, KeyError):
            result.stats = None
        # A wrong-answer reproducer shows the bug by failing its assertion;
        # any other error (an import or name error, say) means the script is
        # broken, not that the bug reproduced.
        expected = kind == "exception" or kind.startswith("sanitizer") or any("AssertionError" in l for l in lines)
        if code and not expected:
            result.stats = None
        elif code and result.stats is None:
            result.stats = {"kind": kind}
    return result


def environment(device: str, packages: list[str], env_command: str = "") -> dict:
    """Versions and hardware to quote in a bug report."""
    import platform
    from importlib import metadata

    def version(dist: str) -> str:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return ""

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "triton": version("triton") or version("pytorch-triton"),
        "os": platform.platform(),
        "packages": {p: version(p) for p in packages if version(p)},
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        env["device"] = f"{torch.cuda.get_device_name()} (CUDA {torch.version.cuda})"
    else:
        env["device"] = f"CPU ({platform.processor() or platform.machine()}), Triton interpreter (TRITON_INTERPRET=1)"
    if env_command:
        try:
            proc = subprocess.run(env_command, shell=True, capture_output=True, text=True, timeout=120)
            env["env_report"] = (proc.stdout + proc.stderr).strip()[-4000:]
        except subprocess.TimeoutExpired:
            pass
    return env


def distribution_of(module_name: str) -> list[str]:
    """Distribution names that provide a top-level module (e.g. fla -> flash-linear-attention)."""
    from importlib import metadata

    return metadata.packages_distributions().get(module_name.split(".")[0], [])


def api_package(target: Target) -> str:
    """Top-level module of the upstream API the target calls."""
    if target.api_package:
        return target.api_package
    module = sys.modules[target.kernel.__module__]
    imports, defs, _ = _module_parts(module)
    api = _api_name(target.kernel.__name__, imports, defs)
    return imports[api][1].split(".")[0] if api in imports else ""
