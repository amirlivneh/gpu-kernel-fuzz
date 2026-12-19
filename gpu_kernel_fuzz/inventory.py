"""Kernel inventory: which of a project's Triton kernels the fuzzer ran.

Interpreter coverage says how well each fuzzed kernel is exercised. It says
nothing about kernels that no target reaches. The inventory closes that
gap: it lists every ``@triton.jit`` function in the packages the project's
targets launch kernels from (found by parsing the source, nothing is
imported) and marks the ones a case actually ran, as the launch itself or
as a helper another kernel called. "23 of 107 kernels ran" is the number to
raise by adding targets; the never-run list says where to start.

project.yaml may narrow or widen the scan:

    kernels:
      exclude: ["backends/_ascend/"]   # path fragments to leave out
      roots: ["extra/package/dir"]     # more directories to scan
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Iterable

# @triton.jit, @triton.jit(...), or a bare @jit imported from triton. Other
# DSLs with a jit decorator (cute.jit, torch.jit.script) are not Triton kernels.
_JIT = re.compile(r"^(triton\.)?jit($|\()")


def _is_jit(decorator: ast.expr) -> bool:
    try:
        return bool(_JIT.search(ast.unparse(decorator)))
    except Exception:  # noqa: BLE001
        return False


def kernel_id(root: str, filename: str, name: str) -> str:
    """`package/relative/file.py:function`, the same for scans and for launches."""
    root = os.path.realpath(root).rstrip(os.sep)
    rel = os.path.relpath(os.path.realpath(filename), os.path.dirname(root))
    return f"{rel.replace(os.sep, '/')}:{name}"


def scan(roots: Iterable[str], exclude: Iterable[str] = ()) -> list[str]:
    """Every @triton.jit function under the given directories."""
    exclude = tuple(exclude)
    found: set[str] = set()
    for root in sorted({os.path.realpath(r) for r in roots}):
        for directory, _, files in os.walk(root):
            for filename in files:
                if not filename.endswith(".py"):
                    continue
                path = os.path.join(directory, filename)
                try:
                    tree = ast.parse(Path(path).read_text(encoding="utf-8", errors="replace"))
                except (OSError, SyntaxError, ValueError):
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and any(_is_jit(d) for d in node.decorator_list):
                        found.add(kernel_id(root, path, node.name))
    return sorted(k for k in found if not any(x in k for x in exclude))


def _jit_functions(path: str) -> list[ast.FunctionDef]:
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return []
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(_is_jit(d) for d in n.decorator_list)]


def _statement_lines(fn: ast.FunctionDef) -> set[int]:
    """Lines a kernel's body can run: the first line of every statement in it,
    without its docstring (a line event reports a statement's first line)."""
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    lines: set[int] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.stmt):
                lines.add(node.lineno)
    return lines


def kernel_line_hits(hits: dict[str, set[int]], roots: Iterable[str]) -> dict[str, list[int]]:
    """Per inventory id, the kernel lines that ran, from (file -> lines hit)."""
    roots = sorted({os.path.realpath(r).rstrip(os.sep) for r in roots}, key=len, reverse=True)
    out: dict[str, list[int]] = {}
    for filename, lines in hits.items():
        real = os.path.realpath(filename)
        root = next((r for r in roots if real.startswith(r + os.sep)), None)
        if root is None:
            continue
        for fn in _jit_functions(real):
            ran = _statement_lines(fn) & lines
            if ran:
                key = kernel_id(root, real, fn.name)
                out[key] = sorted(set(out.get(key, [])) | ran)
    return out


def line_coverage(roots: Iterable[str], hits: dict[str, Iterable[int]]) -> dict[str, list[int]]:
    """Per kernel id that ran: [lines run, lines in the kernel]."""
    roots = sorted({os.path.realpath(r).rstrip(os.sep) for r in roots})
    by_file: dict[str, dict[str, set[int]]] = {}
    for key, lines in hits.items():
        path, _, name = key.rpartition(":")
        by_file.setdefault(path, {})[name] = set(lines)
    out: dict[str, list[int]] = {}
    for root in roots:
        parent = os.path.dirname(root)
        for path, names in by_file.items():
            full = os.path.join(parent, path)
            if not os.path.isfile(full):
                continue
            for fn in _jit_functions(full):
                if fn.name in names:
                    total = _statement_lines(fn)
                    out[f"{path}:{fn.name}"] = [len(names[fn.name] & total), len(total)]
    return out


def launched_ids(launched: Iterable[tuple[str, str]], roots: Iterable[str]) -> list[str]:
    """Inventory ids of (file, function) pairs the tracer saw running."""
    roots = sorted({os.path.realpath(r).rstrip(os.sep) for r in roots}, key=len, reverse=True)
    out: set[str] = set()
    for filename, name in launched:
        real = os.path.realpath(filename)
        root = next((r for r in roots if real.startswith(r + os.sep)), None)
        if root is not None:
            out.add(kernel_id(root, real, name))
    return sorted(out)


def summarize(
    roots: Iterable[str], launched: Iterable[str], meta: dict | None = None, line_hits: dict | None = None
) -> dict:
    """The project's inventory: all kernels, those that ran, those that never did,
    and (given line_hits, kernel id -> lines run) each kernel's line coverage."""
    meta = meta or {}
    roots = list(roots) + [str(r) for r in meta.get("roots", []) or []]
    exclude = list(meta.get("exclude", []) or [])
    kernels = scan(roots, exclude)
    ran = sorted(set(launched) & set(kernels))
    never: dict[str, list[str]] = {}
    for k in kernels:
        if k not in set(ran):
            path, _, name = k.rpartition(":")
            never.setdefault(path, []).append(name)
    lines = {k: v for k, v in line_coverage(roots, line_hits or {}).items() if k in set(kernels)}
    return {
        "total": len(kernels),
        "ran": len(ran),
        "kernels": kernels,
        "launched": ran,
        "never_run": never,
        "line_coverage": lines,
    }
