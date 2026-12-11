"""Compare corpus feedback modes on CPU: interpreter coverage vs input class.

For each (project, target) and seed, fuzz from an empty corpus in both modes
and record cases and seconds to the first finding, final corpus size, and
interpreter coverage reached. Prints a markdown table.

    python scripts/compare-feedback.py --seeds 10 --iterations 150 \
        example-softmax:softmax_tail_bug example-softmax:softmax_stride_bug \
        example-softmax:softmax liger-kernel:softmax
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("TRITON_INTERPRET", "1")

from gpu_kernel_fuzz.corpus import Corpus  # noqa: E402
from gpu_kernel_fuzz.project import load_project  # noqa: E402
from gpu_kernel_fuzz.runner import fuzz_target  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="project:target")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=150)
    args = ap.parse_args()

    rows = []
    for spec in args.targets:
        project, name = spec.split(":")
        target = {t.name: t for t in load_project(ROOT / "projects" / project).targets}[name]
        for mode in ("input-class", "interpreter"):
            runs = []
            for seed in range(args.seeds):
                t0 = time.monotonic()
                r = fuzz_target(
                    target, "cpu", iterations=args.iterations, seed=seed, max_findings=1,
                    corpus=Corpus(None, "", name), feedback=mode, log=lambda *_: None,
                )
                wall = time.monotonic() - t0
                full = [h for h in r.history if h[2] == r.history[-1][2]][0] if r.history else (0, 0, 0)
                runs.append({
                    "found": r.first_finding_case is not None,
                    "cases_to_find": r.first_finding_case,
                    "secs_to_find": r.first_finding_seconds,
                    "corpus": len([1 for _ in r.history]) and r.history[-1][1],
                    "features": r.interpreter_coverage.get("features", 0),
                    "cases_to_full_coverage": full[0],
                    "secs_per_case": wall / max(1, r.cases),
                })
            rows.append((spec, mode, runs))
            found = sum(x["found"] for x in runs)
            print(f"{spec} {mode}: found {found}/{len(runs)}", flush=True)

    print()
    print("| target | feedback | found | median cases to find | median s to find | median corpus size | features (min-max) | median cases to max coverage | s/case |")
    print("|---|---|---|---|---|---|---|---|---|")
    for spec, mode, runs in rows:
        f = lambda k: _median([x[k] for x in runs])  # noqa: E731
        feats = [x["features"] for x in runs]
        fmt = lambda v, d=0: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
        print(
            f"| {spec} | {mode} | {sum(x['found'] for x in runs)}/{len(runs)} | {fmt(f('cases_to_find'))} | "
            f"{fmt(f('secs_to_find'), 1)} | {fmt(f('corpus'))} | {min(feats)}-{max(feats)} | "
            f"{fmt(f('cases_to_full_coverage'))} | {fmt(f('secs_per_case'), 2)} |"
        )


if __name__ == "__main__":
    main()
