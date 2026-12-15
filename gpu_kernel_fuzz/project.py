"""Load a project directory: project.yaml plus a targets.py module."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .spec import Target, with_backward_targets


@dataclass
class Project:
    name: str
    path: Path
    repo: str = ""
    branch: str = "main"
    language: str = ""
    requires_gpu: bool = True
    install: list[str] = field(default_factory=list)
    contacts: list[str] = field(default_factory=list)
    targets: list[Target] = field(default_factory=list)


def load_meta(path: str | Path) -> dict:
    """Read project.yaml without importing the project's targets."""
    return yaml.safe_load((Path(path) / "project.yaml").read_text()) or {}


def load_project(path: str | Path) -> Project:
    path = Path(path).resolve()
    meta = load_meta(path)
    module_file = path / meta.get("targets", "targets.py")
    mod_name = f"gkf_project_{path.name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, module_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_file}")
    # Under TRITON_INTERPRET=1, fill interpreter gaps before the project
    # imports Triton kernels (some bind libdevice functions at import time).
    from .interpreter_compat import install as install_interpreter_compat

    install_interpreter_compat()
    # Autotune configs become a fuzzed setting (after the interpreter shim,
    # whose shape-keyed pick stays the fallback).
    from .tuning import install as install_tuning

    install_tuning()
    # Bounds and race checks on every interpreted launch (CPU only).
    from .memcheck import install as install_memcheck

    install_memcheck()
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    targets = with_backward_targets(list(getattr(module, "TARGETS")))
    return Project(
        name=meta.get("name", path.name),
        path=path,
        repo=meta.get("repo", ""),
        branch=meta.get("branch", "main"),
        language=meta.get("language", ""),
        requires_gpu=bool(meta.get("requires_gpu", True)),
        install=list(meta.get("install", []) or []),
        contacts=list(meta.get("contacts", []) or []),
        targets=targets,
    )
