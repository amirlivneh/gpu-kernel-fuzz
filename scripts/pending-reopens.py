#!/usr/bin/env python3
"""List reopened finding issues that nobody has investigated yet.

An issue is pending when it is open, carries the fuzz-finding label, was
reopened at least once, and has no investigation comment (one that holds
TRIAGE_MARKER) posted after its latest reopen. An issue that carries the
IN_PROGRESS label is skipped while that label is younger than STALE_HOURS,
so two investigations never work on the same issue; an older label means
the investigation died, and the issue is pending again.

The automated investigation (docs/reopen-triage.md) runs this first. It
uses only the standard library and the gh CLI, so it needs no install.

    python3 scripts/pending-reopens.py [--repo owner/name]

Prints a JSON list, oldest reopen first, and exits 0 (an empty list means
there is nothing to do).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone

LABEL = "fuzz-finding"
IN_PROGRESS = "reopen-investigating"
TRIAGE_MARKER = "<!-- gpu-kernel-fuzz-reopen-triage -->"
STALE_HOURS = 6


def _time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def pending(issue: dict, events: list[dict], comments: list[dict], now: datetime) -> dict | None:
    """Return a summary of the issue if it needs an investigation, else None."""
    if issue.get("state") != "open" or "pull_request" in issue:
        return None
    reopens = [e for e in events if e.get("event") == "reopened"]
    if not reopens:
        return None
    last = max(reopens, key=lambda e: _time(e["created_at"]))
    reopened_at = _time(last["created_at"])
    for c in comments:
        if TRIAGE_MARKER in (c.get("body") or "") and _time(c["created_at"]) >= reopened_at:
            return None
    labels = [lab["name"] if isinstance(lab, dict) else lab for lab in issue.get("labels", [])]
    if IN_PROGRESS in labels:
        labelled = [_time(e["created_at"]) for e in events
                    if e.get("event") == "labeled" and (e.get("label") or {}).get("name") == IN_PROGRESS]
        if labelled and now - max(labelled) < timedelta(hours=STALE_HOURS):
            return None
    return {
        "number": issue["number"],
        "title": issue.get("title", ""),
        "url": issue.get("html_url", ""),
        "reopened_at": last["created_at"],
        "reopened_by": (last.get("actor") or {}).get("login", ""),
        "times_reopened": len(reopens),
        "labels": labels,
    }


def _gh(path: str) -> list[dict]:
    """GET every page of a list endpoint with the gh CLI."""
    out: list[dict] = []
    page = 1
    while True:
        sep = "&" if "?" in path else "?"
        text = subprocess.run(["gh", "api", f"{path}{sep}per_page=100&page={page}"],
                              check=True, capture_output=True, text=True).stdout
        batch = json.loads(text or "[]")
        out.extend(batch)
        if len(batch) < 100:
            return out
        page += 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default="amirlivneh/gpu-kernel-fuzz")
    args = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    found = []
    for issue in _gh(f"repos/{args.repo}/issues?labels={LABEL}&state=open"):
        if "pull_request" in issue:
            continue
        n = issue["number"]
        events = _gh(f"repos/{args.repo}/issues/{n}/events")
        if not any(e.get("event") == "reopened" for e in events):
            continue
        comments = _gh(f"repos/{args.repo}/issues/{n}/comments")
        p = pending(issue, events, comments, now)
        if p:
            found.append(p)
    found.sort(key=lambda p: p["reopened_at"])
    json.dump(found, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
