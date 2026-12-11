"""Open GitHub issues in this repository for new findings.

One issue per finding signature (project, target, kind, layout), the same key
the runner deduplicates on. The signature is stored as a hidden marker in the
issue body, so later runs find the issue again:

- open issue with the signature: update its "Last seen" line (an edit, which
  notifies nobody), so a known bug does not open a new issue every run;
- closed as completed: the bug is back, so reopen it with a comment;
- closed as not planned: leave it alone;
- no issue: open one.

Only the GitHub REST API of the repository given with --repo is called. Issues
are never filed upstream.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import urllib.error
import urllib.request
from typing import Callable, Optional

LABEL = "fuzz-finding"
MARKER = "gpu-kernel-fuzz-signature"
_MARKER_RE = re.compile(r"<!-- " + MARKER + r": (.+?) -->")
_LAST_SEEN_RE = re.compile(r"^Last seen: .*$", re.MULTILINE)

Api = Callable[[str, str, Optional[dict]], object]


def github_api(repo: str, token: str, base: str = "https://api.github.com") -> Api:
    def call(method: str, path: str, body: Optional[dict] = None):
        url = f"{base}/repos/{repo}/{path}" if not path.startswith("http") else path
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode()
            return json.loads(text) if text else None

    return call


def signature(project: str, finding: dict) -> str:
    case = finding["case"]
    return f"{project}|{finding['target']}|{finding['kind']}|{case['layout']}"


def title(project: str, finding: dict) -> str:
    return f"{project}: {finding['target']} {finding['kind']} ({finding['case']['layout']} layout)"


def _commit_link(repo: str, commit: str) -> str:
    if not commit:
        return "unknown"
    if repo.startswith("https://github.com/"):
        return f"[`{commit[:12]}`]({repo.removesuffix('.git').rstrip('/')}/commit/{commit})"
    return f"`{commit}`"


def _last_seen(report: dict, run_url: str) -> str:
    run = f"[run]({run_url})" if run_url else "local run"
    return f"Last seen: {run} at upstream commit {_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}"


def body(report: dict, finding: dict, run_url: str) -> str:
    project, case = report["project"], finding["case"]
    params = f", params `{case['params']}`" if case.get("params") else ""
    case_json = json.dumps(case, sort_keys=True)
    name = f"[{project}]({report['repo']})" if report.get("repo") else f"`{project}`"
    lines = [
        f"<!-- {MARKER}: {signature(project, finding)} -->",
        f"The continuous fuzzer found a **{finding['kind']}** failure in `{finding['target']}` "
        f"of {name}." + (" This case used to pass (regression)." if finding.get("regression") else ""),
        "",
        f"First seen: {'[run](' + run_url + ')' if run_url else 'local run'} at upstream commit "
        f"{_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}, device `{report.get('device', '')}`",
        _last_seen(report, run_url),
        "",
        "## Minimal case",
        "",
        f"dims `{case['dims']}`, dtype `{case['dtype']}`, layout `{case['layout']}`, values `{case['values']}`{params}",
        "",
        f"Seen {finding.get('hits', 1)} time(s) after shrinking, in dtypes "
        f"{', '.join(f'`{d}`' for d in finding.get('dtypes') or [case['dtype']])}. "
        f"Original case dims: `{finding['original']['dims']}`.",
        "",
        "```",
        (finding.get("detail") or "").strip(),
        "```",
        "",
    ]
    if finding.get("sanitizer"):
        lines += ["## Compute Sanitizer", "", "```", finding["sanitizer"].strip(), "```", ""]
    lines += [
        "## Reproduce",
        "",
        "```sh",
        f"gpu-kernel-fuzz replay projects/{project} --case {shlex.quote(case_json)}",
        "```",
        "",
        "Opened automatically by the continuous-fuzzing workflow. Close it as *completed* once fixed "
        "(it is reopened if the bug comes back) or as *not planned* to stop tracking it.",
    ]
    return "\n".join(lines)


def _existing_issues(api: Api) -> dict[str, dict]:
    """Map signature -> issue, over every issue with the label, open first."""
    found: dict[str, dict] = {}
    page = 1
    while True:
        batch = api("GET", f"issues?labels={LABEL}&state=all&per_page=100&page={page}", None) or []
        for issue in batch:
            if "pull_request" in issue:
                continue
            m = _MARKER_RE.search(issue.get("body") or "")
            if not m:
                continue
            sig = m.group(1)
            prev = found.get(sig)
            # Prefer an open issue, then the most recently created one.
            if prev is None or (issue["state"] == "open" and prev["state"] != "open"):
                found[sig] = issue
        if len(batch) < 100:
            return found
        page += 1


def _ensure_label(api: Api) -> None:
    try:
        api("POST", "labels", {"name": LABEL, "color": "d93f0b", "description": "Opened by the continuous fuzzer"})
    except urllib.error.HTTPError as e:
        if e.code != 422:  # 422: the label already exists
            raise


def file_issues(report: dict, api: Api, run_url: str = "", dry_run: bool = False, log=print) -> dict[str, list]:
    """Open, reopen or update one issue per finding. Returns what was done."""
    findings = [f for t in report.get("targets", []) for f in t.get("findings", [])]
    done: dict[str, list] = {"opened": [], "reopened": [], "updated": [], "skipped": []}
    if not findings:
        return done
    if not dry_run:
        _ensure_label(api)
    existing = _existing_issues(api)
    project = report["project"]
    for f in findings:
        sig = signature(project, f)
        issue = existing.get(sig)
        if issue is None:
            done["opened"].append(sig)
            log(f"open: {title(project, f)}")
            if not dry_run:
                new = api("POST", "issues", {"title": title(project, f), "body": body(report, f, run_url), "labels": [LABEL]})
                existing[sig] = new
                log(f"  {new.get('html_url', '')}")
            continue
        num = issue["number"]
        if issue["state"] == "closed" and issue.get("state_reason") == "not_planned":
            done["skipped"].append(sig)
            log(f"skip: #{num} was closed as not planned ({sig})")
            continue
        new_body = _LAST_SEEN_RE.sub(lambda _: _last_seen(report, run_url), issue.get("body") or "", count=1)
        if issue["state"] == "closed":
            done["reopened"].append(sig)
            log(f"reopen: #{num} ({sig})")
            if not dry_run:
                api("PATCH", f"issues/{num}", {"state": "open", "body": new_body})
                api("POST", f"issues/{num}/comments", {"body": "The fuzzer hit this again after it was closed.\n\n" + body(report, f, run_url).split("\n", 1)[1]})
            issue["state"] = "open"
        else:
            done["updated"].append(sig)
            log(f"known: #{num} ({sig}), updating last seen")
            if not dry_run and new_body != issue.get("body"):
                api("PATCH", f"issues/{num}", {"body": new_body})
        issue["body"] = new_body
    return done


def main_file_issues(findings_path: str, repo: str, run_url: str, dry_run: bool) -> int:
    with open(findings_path) as fh:
        report = json.load(fh)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token and not dry_run:
        raise SystemExit("set GITHUB_TOKEN (or GH_TOKEN), or pass --dry-run")
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    file_issues(report, github_api(repo, token, base), run_url=run_url, dry_run=dry_run)
    return 0
