"""Replay findings under NVIDIA Compute Sanitizer, when it is available.

Numeric checks only see wrong answers. Out-of-bounds reads that happen to be
masked away, shared-memory races and uninitialized reads can all produce
correct numbers today and wrong ones on the next GPU, so findings (and a
sample of passing cases) are replayed in a separate process under
compute-sanitizer.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

from .case import Case

TOOLS = ("memcheck", "racecheck", "initcheck", "synccheck")


def available() -> bool:
    return shutil.which("compute-sanitizer") is not None


def replay_under_sanitizer(project_dir: str, case: Case, tool: str = "memcheck", timeout: int = 600) -> str:
    """Return the sanitizer's report ("" if it found nothing)."""
    cmd = [
        "compute-sanitizer",
        f"--tool={tool}",
        "--error-exitcode=99",
        sys.executable,
        "-m",
        "gpu_kernel_fuzz.cli",
        "replay",
        project_dir,
        "--case",
        case.to_json(),
        "--device",
        "cuda",
        "--quiet",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=os.environ.copy())
    if proc.returncode == 99:
        lines = [l for l in proc.stdout.splitlines() if l.startswith("=========")]
        return "\n".join(lines[:40])
    return ""
