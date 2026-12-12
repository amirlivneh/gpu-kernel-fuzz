"""Fuzz kernels from large projects without installing them.

vLLM and SGLang keep their Triton kernels inside packages whose import pulls
in CUDA extensions, model registries and dozens of dependencies. This module
lets a project fetch just the kernel source files at a given upstream commit
(``gpu-kernel-fuzz fetch-sources``) and load selected functions from them
(``load_functions``): the requested names plus every top-level function,
constant and import they refer to, transitively. Imports of the project's own
package are never executed; the target supplies stand-ins for the few names
the kernels use from it (``is_hip``, ``current_platform`` and so on).

The extracted code is compiled with the original file name and line numbers,
so Triton can read each kernel's source, tracebacks point at the upstream
file, and interpreter coverage attributes lines to it.
"""

from __future__ import annotations

import ast
import builtins
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Iterable, Optional

# Imports that are executed as written when a needed name comes from them.
# Anything else must be supplied in `provide`.
SAFE_IMPORT_ROOTS = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "itertools",
        "logging",
        "math",
        "numpy",
        "os",
        "triton",
        "torch",
        "typing",
        "warnings",
    }
)


def sources_root() -> Path:
    """Where fetched upstream sources live: $GKF_SOURCES or ~/.cache/gpu-kernel-fuzz/sources."""
    env = os.environ.get("GKF_SOURCES")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "gpu-kernel-fuzz" / "sources"


def source_dir(name: str) -> Path:
    """The checkout of upstream project `name`; raises if it was not fetched."""
    path = sources_root() / name
    if not path.is_dir():
        raise FileNotFoundError(
            f"upstream sources for {name!r} not found at {path}; run the project's install steps "
            f"(gpu-kernel-fuzz show <project> | jq -r '.install[]') or set GKF_SOURCES"
        )
    return path


def fetch(repo: str, commit: str, dest: Path, paths: Iterable[str]) -> None:
    """Check out only `paths` of `repo` at `commit` into `dest` (shallow, sparse, blobless)."""
    paths = list(paths)
    dest = Path(dest)
    if dest.exists():
        import shutil

        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(dest), *args], check=True)

    git("init", "-q")
    git("remote", "add", "origin", repo)
    git("sparse-checkout", "set", "--no-cone", *paths)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "-q", "FETCH_HEAD")
    missing = [p for p in paths if not any(dest.glob(p))]
    if missing:
        raise FileNotFoundError(f"not in {repo}@{commit}: {', '.join(missing)}")


# --- stand-ins for upstream helpers ---------------------------------------------


def returns(value: Any):
    """A function that ignores its arguments and returns `value` (for is_hip() and friends)."""

    def stub(*args: Any, **kwargs: Any) -> Any:
        return value

    return stub


class _Flag:
    def __init__(self, value: Any) -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def __bool__(self) -> bool:
        return bool(self.value)


class Flags:
    """Stand-in for an environment-variable registry such as SGLang's `envs`
    (``envs.NAME.get()``) or vLLM's (``envs.NAME``). Unknown names are False."""

    def __init__(self, **values: Any) -> None:
        self._values = values

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Flag(self._values.get(name, False))


_COMPOUND = (ast.If, ast.Try, ast.With)


def _children(node: ast.stmt) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for field in ("body", "orelse", "finalbody"):
        out += getattr(node, field, []) or []
    for h in getattr(node, "handlers", []) or []:
        out += h.body
    return out


def _unsafe_import_names(node: ast.stmt) -> set[str]:
    """Names bound by imports of non-safe modules, anywhere in a top-level statement."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return set(_bound_names(node)) if _import_root(node) not in SAFE_IMPORT_ROOTS else set()
    if isinstance(node, _COMPOUND):
        return set().union(*[_unsafe_import_names(c) for c in _children(node)]) if _children(node) else set()
    return set()


def _strip_unsafe_imports(node: ast.stmt) -> ast.stmt:
    """Copy of a compound statement with non-safe imports replaced by `pass`."""
    if isinstance(node, (ast.Import, ast.ImportFrom)) and _import_root(node) not in SAFE_IMPORT_ROOTS:
        return ast.copy_location(ast.Pass(), node)
    if not isinstance(node, _COMPOUND):
        return node
    import copy

    node = copy.copy(node)
    for field in ("body", "orelse", "finalbody"):
        if getattr(node, field, None):
            setattr(node, field, [_strip_unsafe_imports(c) for c in getattr(node, field)])
    if getattr(node, "handlers", None):
        handlers = []
        for h in node.handlers:
            h = copy.copy(h)
            h.body = [_strip_unsafe_imports(c) for c in h.body]
            handlers.append(h)
        node.handlers = handlers
    return node


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, _COMPOUND):
        names = []
        for c in _children(node):
            names += _bound_names(c)
        return names
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [(a.asname or a.name).split(".")[0] for a in node.names]
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.target is not None:
        targets = [node.target]
    names = []
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                names.append(n.id)
    return names


def _used_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _import_root(node: ast.stmt) -> Optional[str]:
    if isinstance(node, ast.ImportFrom):
        if node.level:
            return None
        return (node.module or "").split(".")[0]
    if isinstance(node, ast.Import):
        roots = {a.name.split(".")[0] for a in node.names}
        return roots.pop() if len(roots) == 1 else None
    return None


def load_functions(
    path: str | Path,
    names: Iterable[str],
    provide: Optional[dict[str, Any]] = None,
    module_name: Optional[str] = None,
) -> types.ModuleType:
    """Load `names` from the Python file `path`, with what they need from it.

    Top-level statements of the file that bind a needed name are executed in
    source order: functions, classes, assignments and imports of
    SAFE_IMPORT_ROOTS. `provide` maps names to objects that replace the
    file's own definitions (or its imports of the upstream package). A needed
    name bound only by an import that is neither safe nor provided raises
    ImportError listing every such name.

    The result is a module registered in sys.modules under `module_name`
    (default: derived from the path), with __file__ set to `path`.
    """
    path = Path(path).resolve()
    provide = dict(provide or {})
    tree = ast.parse(path.read_text(), filename=str(path))

    binders: dict[str, list[int]] = {}
    for i, node in enumerate(tree.body):
        for name in _bound_names(node):
            binders.setdefault(name, []).append(i)

    needed: set[int] = set()
    unresolved: set[str] = set()
    seen: set[str] = set()
    stack = list(names)
    for name in stack:
        if name not in binders:
            raise AttributeError(f"{path.name} does not define {name!r} at top level")
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in provide or name not in binders:
            continue  # provided, builtin, or a local/parameter name
        for i in binders[name]:
            node = tree.body[i]
            if name in _unsafe_import_names(node):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    unresolved.add(name)
                    continue
                # Bound by an upstream import in one branch of an if/try:
                # fine when another branch of the statement binds it too.
                if not any(name in _bound_names(c) for c in _children(node) if not _unsafe_import_names(c) & {name}):
                    unresolved.add(name)
                    continue
            if i not in needed:
                needed.add(i)
                stack.extend(_used_names(node) - seen)
    if unresolved:
        raise ImportError(
            f"{path.name}: needed names come from upstream-package imports; pass them in provide=: "
            + ", ".join(sorted(unresolved))
        )

    body = []
    for i in sorted(needed):
        node = tree.body[i]
        if isinstance(node, (ast.Import, ast.ImportFrom)) and _import_root(node) in SAFE_IMPORT_ROOTS:
            # Only bind the aliases that are needed (an import line can list
            # names that do not exist in the installed version).
            keep = [a for a in node.names if (a.asname or a.name).split(".")[0] in seen or isinstance(node, ast.Import)]
            node = type(node)(**{**{f: getattr(node, f) for f in node._fields}, "names": keep})
            ast.copy_location(node, tree.body[i])
        # Names that are provided must not be rebound by the file.
        if provide and set(_bound_names(node)) & set(provide) and not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if set(_bound_names(node)) <= set(provide):
                continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in provide:
            continue
        body.append(_strip_unsafe_imports(node))

    module_name = module_name or "gkf_upstream_" + "_".join(path.with_suffix("").parts[-3:]).replace("-", "_")
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.__dict__.update(provide)
    module.__dict__["__builtins__"] = builtins
    sys.modules[module_name] = module
    code = compile(ast.Module(body=body, type_ignores=[]), str(path), "exec")
    exec(code, module.__dict__)
    return module


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="gpu-kernel-fuzz fetch-sources", description=fetch.__doc__)
    p.add_argument("repo")
    p.add_argument("commit")
    p.add_argument("name", help="directory name under the sources root ($GKF_SOURCES)")
    p.add_argument("paths", nargs="+", help="repository paths (git sparse-checkout patterns)")
    args = p.parse_args(argv)
    dest = sources_root() / args.name
    fetch(args.repo, args.commit, dest, args.paths)
    print(f"fetched {len(args.paths)} path(s) of {args.repo}@{args.commit} into {dest}")
    return 0
