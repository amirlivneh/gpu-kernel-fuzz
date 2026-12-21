#!/usr/bin/env python3
"""List failed CI runs on main that nobody has investigated yet.

Two workflows count:

- ci: the latest completed run on main (cancelled and skipped runs do not
  count) concluded with a failure.
- continuous-fuzzing: the latest completed run has a job that failed in a
  step other than "Fuzz". The Fuzz step exits 1 whenever it has findings,
  which is its job, so only a failure elsewhere (install, issue filing,
  corpus merge, dashboard) is a CI failure.

A failed run is pending until an issue labelled ci-failure holds
TRIAGE_MARKER with its run id, in the issue body or a comment. The
automated investigation (docs/reopen-triage.md) runs this first. It uses
only the standard library and the gh CLI, so it needs no install.

    python3 scripts/pending-ci-failures.py [--repo owner/name]

Prints a JSON list and exits 0 (an empty list means there is nothing to do).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

LABEL = "ci-failure"
TRIAGE_MARKER = "<!-- gpu-kernel-fuzz-ci-triage run={run_id} -->"
WORKFLOWS = {"ci.yml": None, "fuzz.yml": "Fuzz"}  # workflow file -> step whose failure is expected
IGNORED_CONCLUSIONS = {"cancelled", "skipped", "neutral", "stale"}


def marker(run_id: int) -> str:
    return TRIAGE_MARKER.format(run_id=run_id)


def latest_completed(runs: list[dict]) -> dict | None:
    """The newest completed run that ran to a verdict (runs come newest first)."""
    for run in runs:
        if run.get("status") == "completed" and run.get("conclusion") not in IGNORED_CONCLUSIONS:
            return run
    return None


def failed_steps(jobs: list[dict], expected_step: str | None) -> list[str]:
    """'job: step' for every failed step, leaving out the step expected to fail."""
    out = []
    for job in jobs:
        if job.get("conclusion") != "failure":
            continue
        steps = [s["name"] for s in job.get("steps", []) if s.get("conclusion") == "failure"]
        if not steps:
            steps = ["(no step failed: timeout, cancellation or runner loss)"]
        out.extend(f"{job['name']}: {s}" for s in steps if s != expected_step)
    return out


def pending(workflow: str, run: dict | None, jobs: list[dict], handled_texts: list[str]) -> dict | None:
    """Return a summary of the run if it is a CI failure nobody has handled, else None."""
    if run is None or run.get("conclusion") != "failure":
        return None
    failures = failed_steps(jobs, WORKFLOWS.get(workflow))
    if not failures:
        return None
    if any(marker(run["id"]) in t for t in handled_texts):
        return None
    return {
        "workflow": workflow,
        "run_id": run["id"],
        "url": run.get("html_url", ""),
        "head_sha": run.get("head_sha", ""),
        "event": run.get("event", ""),
        "created_at": run.get("created_at", ""),
        "failed": failures,
        "marker": marker(run["id"]),
    }


def _gh(path: str):
    text = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout
    return json.loads(text or "null")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default="amirlivneh/gpu-kernel-fuzz")
    args = ap.parse_args(argv)
    repo = args.repo
    # Texts that can hold a marker: bodies and comments of recent ci-failure issues.
    texts: list[str] = []
    for issue in _gh(f"repos/{repo}/issues?labels={LABEL}&state=all&sort=updated&per_page=30") or []:
        texts.append(issue.get("body") or "")
        if issue.get("comments"):
            texts.extend(c.get("body") or "" for c in
                         _gh(f"repos/{repo}/issues/{issue['number']}/comments?per_page=100") or [])
    found = []
    for workflow in WORKFLOWS:
        runs = (_gh(f"repos/{repo}/actions/workflows/{workflow}/runs?branch=main&per_page=20") or {})
        run = latest_completed(runs.get("workflow_runs", []))
        if run is None or run.get("conclusion") != "failure":
            continue
        jobs = (_gh(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100") or {}).get("jobs", [])
        p = pending(workflow, run, jobs, texts)
        if p:
            found.append(p)
    json.dump(found, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
