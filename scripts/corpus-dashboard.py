#!/usr/bin/env python3
"""Build the corpus growth dashboard from the fuzz workflow's report artifacts.

  collect  Download every report-<project> artifact of the fuzz workflow that
           is not yet in the history file and append one record per target.
           Needs the GitHub CLI (gh) with actions:read on the repository.
  render   Write index.html (charts over time, per project and target) and
           summary.md (latest run vs the previous one) from the history file.

The history file is plain JSON, so it can be kept anywhere (the fuzz workflow
keeps it in the Actions cache). Artifacts expire after 90 days; anything
collected before then stays in the history.

Standard library only: the dashboard job does not install torch or triton.

  python scripts/corpus-dashboard.py collect --repo OWNER/NAME --history history.json
  python scripts/corpus-dashboard.py render --history history.json --out dashboard
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ARTIFACT_PREFIX = "report-"


def gh_api(path: str) -> bytes:
    return subprocess.run(["gh", "api", path], check=True, capture_output=True).stdout


def gh_pages(path: str, key: str) -> list[dict]:
    items, page = [], 1
    sep = "&" if "?" in path else "?"
    while True:
        batch = json.loads(gh_api(f"{path}{sep}per_page=100&page={page}"))[key]
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def load_history(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"artifacts": [], "records": []}


def records_from_report(report: dict, run: dict, artifact_id: int) -> list[dict]:
    """One record per target from a findings.json written by `gpu-kernel-fuzz run`."""
    out = []
    for t in report.get("targets", []):
        cov = t.get("interpreter_coverage") or {}
        findings = t.get("findings", [])
        out.append(
            {
                "artifact_id": artifact_id,
                "run_id": run["id"],
                "run_number": run.get("run_number"),
                "run_url": run.get("html_url", ""),
                "time": run.get("run_started_at") or run.get("created_at"),
                "project": report.get("project", ""),
                "device": report.get("device", ""),
                "upstream_commit": report.get("upstream_commit", ""),
                "target": t["target"],
                "feedback": t.get("feedback", "input-class"),
                "seconds": t.get("seconds", 0),
                "cases": t.get("cases", 0),
                # The corpus only grows, so its size after the run is what was
                # replayed plus what was added (older reports lack corpus_size).
                "corpus_size": t.get("corpus_size", t.get("corpus_replayed", 0) + t.get("corpus_added", 0)),
                "corpus_added": t.get("corpus_added", 0),
                "features": cov.get("features"),
                "kernel_lines": cov.get("kernel_lines"),
                "host_lines": cov.get("host_lines"),
                "mask_patterns": cov.get("mask_patterns"),
                "findings": len(findings),
                "regressions": sum(1 for f in findings if f.get("regression")),
                # None (not []) when the report predates the field.
                "unlaunched_kernels": t.get("unlaunched_kernels") if "interpreter_coverage" in t else None,
                "error": bool(t.get("error")),
            }
        )
    return out


def cmd_collect(args) -> int:
    history_path = Path(args.history)
    history = load_history(history_path)
    done = set(history["artifacts"])
    runs = {r["id"]: r for r in gh_pages(f"repos/{args.repo}/actions/workflows/{args.workflow}/runs", "workflow_runs")}
    artifacts = [
        a
        for a in gh_pages(f"repos/{args.repo}/actions/artifacts", "artifacts")
        if a["name"].startswith(ARTIFACT_PREFIX) and not a["expired"] and a["workflow_run"]["id"] in runs and a["id"] not in done
    ]
    added = 0
    for a in sorted(artifacts, key=lambda a: a["created_at"]):
        try:
            with zipfile.ZipFile(io.BytesIO(gh_api(f"repos/{args.repo}/actions/artifacts/{a['id']}/zip"))) as z:
                report = json.loads(z.read("findings.json"))
        except (subprocess.CalledProcessError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as e:
            print(f"skipping artifact {a['id']} ({a['name']}): {e}", file=sys.stderr)
            continue
        recs = records_from_report(report, runs[a["workflow_run"]["id"]], a["id"])
        history["records"] += recs
        history["artifacts"].append(a["id"])
        added += len(recs)
        print(f"{a['name']} (run {a['workflow_run']['id']}): {len(recs)} target(s)")
    history["records"].sort(key=lambda r: (r["time"] or "", r["project"], r["target"]))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=1))
    print(f"history: {len(history['records'])} records ({added} new)")
    return 0


def _fmt(v) -> str:
    return "–" if v is None else str(v)


def _unlaunched(kernels) -> str:
    if kernels is None:
        return "–"
    return ", ".join(f"`{k}`" for k in kernels) or "none"


def _delta(new, old) -> str:
    if new is None:
        return "–"
    if old is None or new == old:
        return str(new)
    return f"{new} ({'+' if new > old else ''}{new - old})"


def summary_markdown(records: list[dict], url: str) -> str:
    lines = ["# Corpus growth", ""]
    if url:
        lines += [f"Dashboard: {url}", ""]
    if not records:
        return "\n".join(lines + ["No fuzz reports collected yet."]) + "\n"
    lines += [
        "Latest run per target; the change from the target's previous run is in parentheses.",
        "",
        "| Project | Target | Run | Corpus | Features | Cases | Findings | Never launched |",
        "|---|---|---|---|---|---|---|---|",
    ]
    by_key: dict[tuple, list[dict]] = {}
    for r in records:
        by_key.setdefault((r["project"], r["target"]), []).append(r)
    for (project, target), rs in sorted(by_key.items()):
        new, old = rs[-1], (rs[-2] if len(rs) > 1 else {})
        lines.append(
            f"| {project} | `{target}` | [#{new['run_number']}]({new['run_url']}) | {_delta(new['corpus_size'], old.get('corpus_size'))} "
            f"| {_delta(new['features'], old.get('features'))} | {new['cases']} | {new['findings']} "
            f"| {_unlaunched(new['unlaunched_kernels'])} |"
        )
    return "\n".join(lines) + "\n"


def cmd_render(args) -> int:
    history = load_history(Path(args.history))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(history["records"], separators=(",", ":")).replace("</", "<\\/")
    template = (Path(__file__).with_name("corpus-dashboard.html")).read_text()
    (out / "index.html").write_text(template.replace("/*DATA*/[]", data))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "summary.md").write_text(summary_markdown(history["records"], args.url))
    print(f"wrote {out / 'index.html'} ({len(history['records'])} records)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="append new report artifacts to the history file")
    c.add_argument("--repo", required=True, help="OWNER/NAME")
    c.add_argument("--workflow", default="fuzz.yml", help="workflow file whose runs to read (default fuzz.yml)")
    c.add_argument("--history", required=True)
    c.set_defaults(func=cmd_collect)
    r = sub.add_parser("render", help="write index.html, history.json and summary.md")
    r.add_argument("--history", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="", help="public dashboard URL, linked from summary.md")
    r.set_defaults(func=cmd_render)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
