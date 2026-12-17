"""Open GitHub issues in this repository for new findings.

One issue per finding signature (project, target, kind, layout), the same key
the runner deduplicates on. The signature is stored as a hidden marker in the
issue body, so later runs find the issue again:

- open issue with the signature: update its "Last seen" line (an edit, which
  notifies nobody), so a known bug does not open a new issue every run;
- closed as completed: the bug is back, so reopen it with a comment;
- closed as not planned: leave it alone;
- no issue: open one.

Every finding issue also gets a priority label (priority-high/-medium/-low,
see priority()); one that already has a priority label keeps it, so a person
can reprioritize by hand. `prioritize-issues` labels existing issues the same
way, reading the signature marker and report text from their bodies.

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
# One of these goes on every finding issue; see priority(). A priority label a
# person set by hand is never changed.
PRIORITY_LABELS = {
    "high": ("priority-high", "b60205", "Fuzz finding: silently wrong results on ordinary input"),
    "medium": ("priority-medium", "fbca04", "Fuzz finding: wrong only on unusual input, or state corruption"),
    "low": ("priority-low", "c5def5", "Fuzz finding: loud failure, or possibly not a bug"),
}
MARKER = "gpu-kernel-fuzz-signature"
_MARKER_RE = re.compile(r"<!-- " + MARKER + r": (.+?) -->")
_LAST_SEEN_RE = re.compile(r"^(- )?Last seen: .*$", re.MULTILINE)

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


# Bump when the issue layout changes: open issues in an older layout are
# rewritten in place the next time their finding is seen.
FORMAT_VERSION = 4
_FORMAT_RE = re.compile(r"<!-- gpu-kernel-fuzz-format: (\d+) -->")
_FIRST_SEEN_RE = re.compile(r"^First seen: (.*?)(?:, device `[^`]*`)?$", re.MULTILINE)

# Section headings, matched to each project's bug report template
# (bug_report.sections in project.yaml) so a report can be filed upstream
# as-is after review.
DEFAULT_SECTIONS = {
    "describe": "Describe the bug",
    "reproduce": "Reproduce",
    "expected": "Expected behavior",
    "environment": "Environment",
}

FUZZER_URL = "https://github.com/amirlivneh/gpu-kernel-fuzz"


def _is_backward(finding: dict) -> bool:
    return finding["target"].endswith("-backward")


def _api(finding: dict) -> str:
    return finding.get("api") or finding["target"].removesuffix("-backward")


def _stats(finding: dict) -> dict:
    return finding.get("repro_stats") or {}


def _grad_name(stats: dict) -> str:
    what = stats.get("what", "")
    return what.split()[-1] if what.startswith("grad of") else ""


def _input_desc(finding: dict) -> str:
    """'a 2x1 float16 non-contiguous' style description of the minimal input."""
    case = finding["case"]
    dims = "x".join(str(v) for v in case["dims"].values())
    layout = " non-contiguous (row-padded)" if case["layout"] == "padded" else ""
    return f"{dims} {case['dtype']}{layout}"


def _dtype_phrase(finding: dict) -> str:
    dtypes = finding.get("dtypes") or [finding["case"]["dtype"]]
    return "/".join(dtypes)


def _possibly_not_a_bug(finding: dict) -> bool:
    """True when PyTorch in the same dtype is about as wrong (see _summary)."""
    kind, stats = finding["kind"], _stats(finding)
    if kind == "nan_mismatch":
        return bool(stats.get("eager_nonfinite_too"))
    if kind == "numeric" and stats.get("eager_max_abs_err") is not None:
        return stats["eager_max_abs_err"] * 2 > stats.get("max_abs_err", 0.0)
    return False


_VERDICT_RE = re.compile(r"outside atol=([-+.\deE]+).*?max abs err ([-+.\deE]+); first bad index .*?: got ([^,]+), expected ([^;\s]+)")
SMALL_ERROR_RELATIVE = 0.01  # within 1% of the reference at the first bad element
SMALL_ERROR_ATOLS = 10       # or, where the reference is about 0, within this many atol


def small_error(verdict: str) -> bool:
    """True when a numeric verdict's error is small: wrong, but close.

    Reads the oracle's verdict line ("... outside atol=A ...; max abs err E;
    first bad index (i,): got G, expected X"), which is in both findings and
    issue bodies. The relative test comes first because atol is sometimes
    scaled by the data, which makes a multiple of it meaningless."""
    m = _VERDICT_RE.search(verdict or "")
    if not m:
        return False
    try:
        atol, err, got, want = (float(v) for v in m.groups())
    except ValueError:
        return False
    if abs(want) > atol:
        return abs(got - want) <= SMALL_ERROR_RELATIVE * abs(want)
    return err <= SMALL_ERROR_ATOLS * atol


_SILENT_WRONG = ("numeric", "nan_mismatch", "shape")
_STATE_CORRUPTION = ("input_mutated", "grad_output_mutated", "nondeterministic")


def priority(kind: str, layout: str, possibly_not_a_bug: bool = False, regression: bool = False,
             small: bool = False) -> tuple[str, str]:
    """(level, reason) for a finding, level being high, medium or low.

    high:   silently wrong values (or memory errors) on ordinary contiguous input,
            which is what most callers pass.
    medium: silently wrong values only on non-contiguous input (often internal
            helpers that callers feed contiguous tensors), in-place overwrites of
            caller tensors, nondeterminism, and anything unclassified.
    low:    loud failures (exceptions), and errors that PyTorch itself shows in
            the same dtype (flagged "possibly not a bug" in the report).
    A small numeric error (see small_error) is lowered one level, and a
    regression is raised one level, since it broke something that worked.
    """
    if kind in _SILENT_WRONG and possibly_not_a_bug:
        level, reason = "low", "PyTorch in the same dtype shows a comparable error, so this is possibly not a bug"
    elif kind in _SILENT_WRONG and layout != "padded":
        level, reason = "high", "silently wrong results on ordinary contiguous input"
    elif kind in _SILENT_WRONG:
        level, reason = "medium", "silently wrong results, but only with non-contiguous input"
    elif kind.startswith("sanitizer:"):
        level, reason = "high", "compute-sanitizer reports memory or race errors"
    elif kind == "out_of_bounds" and layout != "padded":
        level, reason = "high", "reads or writes memory outside its tensors on ordinary contiguous input"
    elif kind == "out_of_bounds":
        level, reason = "medium", "reads or writes memory outside its tensors, but only with non-contiguous input"
    elif kind == "data_race":
        level, reason = "high", "programs of one launch race on the same memory, so GPU results depend on timing"
    elif kind in _STATE_CORRUPTION:
        level, reason = "medium", {
            "input_mutated": "overwrites caller tensors in place",
            "grad_output_mutated": "overwrites the incoming gradient in place",
            "nondeterministic": "results differ between identical calls",
        }[kind]
    elif kind == "exception":
        level, reason = "low", "fails loudly with an exception rather than returning wrong results"
    else:
        level, reason = "medium", f"unclassified failure kind `{kind}`"
    if small and kind == "numeric" and level != "low":
        level = "low" if level == "medium" else "medium"
        reason += f"; lowered one level because the error is small (under 1% of the expected value)"
    if regression and level != "high":
        level = "medium" if level == "low" else "high"
        reason += "; raised one level because it is a regression"
    return level, reason


def finding_priority(finding: dict) -> tuple[str, str]:
    return priority(finding["kind"], finding["case"]["layout"], _possibly_not_a_bug(finding),
                    bool(finding.get("regression")), small_error(finding.get("detail") or ""))


def issue_priority(issue: dict) -> Optional[tuple[str, str]]:
    """Priority of an existing issue, from its signature marker and body text."""
    text = issue.get("body") or ""
    m = _MARKER_RE.search(text)
    if not m:
        return None
    _project, _target, kind, layout = m.group(1).rsplit("|", 3)
    return priority(kind, layout, "**Possibly not a bug:**" in text, "so this is a regression" in text, small_error(text))


def _label_names(issue: dict) -> list[str]:
    return [l["name"] if isinstance(l, dict) else l for l in issue.get("labels") or []]


def _has_priority(issue: dict) -> bool:
    return any(n.startswith("priority-") for n in _label_names(issue))


def title(project: str, finding: dict) -> str:
    api, kind, stats = f"`{_api(finding)}`", finding["kind"], _stats(finding)
    bwd = _is_backward(finding)
    layout = " with non-contiguous input" if finding["case"]["layout"] == "padded" else ""
    dt = _dtype_phrase(finding)
    grad = _grad_name(stats)
    if kind == "numeric":
        text = (f"{api} backward returns an incorrect gradient" + (f" for `{grad}`" if grad else "") + f" ({dt}){layout}"
                if bwd else f"{api} returns incorrect values ({dt}){layout}")
    elif kind == "nan_mismatch":
        got = stats.get("got")
        what = f"{got:g}" if isinstance(got, float) else "NaN/inf"
        text = (f"{api} backward returns {what}" + (f" in the gradient of `{grad}`" if grad else "") + f" where the exact value is finite ({dt})"
                if bwd else f"{api} returns {what} where the exact value is finite ({dt}){layout}")
    elif kind == "input_mutated":
        changed = stats.get("changed") or []
        names = ", ".join(f"`{n}`" for n in changed) or "its inputs"
        text = f"{api} " + ("forward+backward " if bwd else "") + f"overwrites {names} in place"
    elif kind == "grad_output_mutated":
        text = f"{api} backward overwrites the incoming gradient (grad_output) in place"
    elif kind == "nondeterministic":
        text = f"{api} " + ("backward " if bwd else "") + "gives different results for identical calls"
    elif kind == "exception":
        exc = _exception_name(finding)
        text = f"{api} " + ("backward " if bwd else "") + f"raises {exc or 'an exception'} on {_input_desc(finding)} input"
    elif kind == "shape":
        text = f"{api} returns an output of the wrong shape{layout}"
    elif kind.startswith("sanitizer:"):
        text = f"compute-sanitizer {kind.split(':', 1)[1]} reports errors in {api}"
    elif kind == "out_of_bounds":
        text = f"{api} " + ("backward " if bwd else "") + f"accesses memory outside its tensors{layout}"
    elif kind == "data_race":
        text = f"{api} " + ("backward " if bwd else "") + f"has a data race between programs of one kernel launch{layout}"
    else:
        text = f"{api}: {kind}{layout}"
    return f"[{project}] {text}"


def _exception_name(finding: dict) -> str:
    text = finding.get("repro_output") or finding.get("detail") or ""
    m = re.findall(r"^(\w+(?:Error|Exception)\b)", text, re.MULTILINE)
    return m[-1] if m else ""


def _summary(report: dict, finding: dict) -> list[str]:
    """The 'describe the bug' paragraph: what goes wrong, in numbers."""
    api, kind, stats = f"`{_api(finding)}`", finding["kind"], _stats(finding)
    bwd = _is_backward(finding)
    inp = _input_desc(finding)
    dt = finding["case"]["dtype"]
    call = f"Running forward and backward through {api}" if bwd else f"Calling {api}"
    out: list[str] = []
    if kind in ("numeric", "nan_mismatch"):
        what = stats.get("what", "the output")
        what = f"the gradient of `{_grad_name(stats)}`" if _grad_name(stats) else ("the output" if what == "output 0" else what)
        if "got" in stats and "expected" in stats:
            idx = tuple(stats.get("index", ()))
            if kind == "numeric":
                out.append(
                    f"{call} on a {inp} input gives wrong values in {what}: {stats.get('bad', '?')} of "
                    f"{stats.get('numel', '?')} elements are outside tolerance. The worst is at index `{idx}`: "
                    f"got `{stats['got']:.6g}`, expected `{stats['expected']:.6g}` "
                    f"(abs error `{stats.get('max_abs_err', 0):.3g}`)."
                )
            else:
                out.append(
                    f"{call} on a {inp} input returns `{stats['got']:g}` in {what} at index `{idx}`, "
                    f"where the exact value is `{stats['expected']:.6g}`, which is finite in {dt}."
                )
            eager = stats.get("eager_max_abs_err")
            ref = "PyTorch's own autograd through the reference" if bwd else "the PyTorch reference"
            if kind == "nan_mismatch" and stats.get("eager_nonfinite_too"):
                out.append(
                    f"**Possibly not a bug:** {ref} computed in {dt} is also non-finite at that index, "
                    f"so this may be inherent {dt} overflow rather than a kernel defect."
                )
            elif eager is not None and kind == "numeric":
                kerr = stats.get("max_abs_err", 0.0)
                if eager * 2 <= kerr:
                    out.append(f"For scale, {ref} computed in {dt} is off by at most `{eager:.3g}`, "
                               f"so this is more than ordinary {dt} rounding.")
                else:
                    out.append(f"**Possibly not a bug:** {ref} computed in {dt} is off by up to `{eager:.3g}`, "
                               f"comparable to this error, so this may be ordinary {dt} rounding.")
        else:
            out.append(f"{call} on a {inp} input gives results that disagree with a float64 reference.")
    elif kind == "input_mutated":
        names = ", ".join(f"`{n}`" for n in stats.get("changed") or []) or "its input tensors"
        out.append(f"{call} on a {inp} input modifies {names} in place. Callers do not expect "
                   + ("a backward pass" if bwd else "a functional call") + " to change their tensors, "
                   "and the inputs may still be in use elsewhere (for example, saved for another op's backward).")
    elif kind == "grad_output_mutated":
        out.append(f"The backward pass of {api} on a {inp} input overwrites the incoming gradient buffer in place, "
                   "which corrupts it for any other consumer of that gradient.")
    elif kind == "nondeterministic":
        out.append(f"{call} twice on identical {inp} inputs gives bitwise different results.")
    elif kind == "exception":
        exc = _exception_name(finding)
        out.append(f"{call} on a {inp} input raises {('`' + exc + '`') if exc else 'an exception'}, "
                   "while the PyTorch reference accepts the same input. The traceback is in the output below.")
    elif kind == "shape":
        out.append(f"{call} on a {inp} input returns an output of the wrong shape.")
    elif kind in ("out_of_bounds", "data_race"):
        first = next((l.strip() for l in (finding.get("detail") or "").splitlines() if l.strip()), "")
        if kind == "out_of_bounds":
            out.append(f"{call} on a {inp} input makes a Triton kernel read or write memory outside every tensor "
                       "it was given. On a GPU this is an illegal access: it returns whatever is next to the buffer, "
                       "or corrupts it, without an error.")
        else:
            out.append(f"{call} on a {inp} input launches a Triton kernel whose programs (grid cells) race on the "
                       "same memory. Programs of one launch run concurrently on a GPU, so the result depends on timing.")
        if first:
            out.append(f"The checker reports: {first}")
        out.append("This was found under Triton's CPU interpreter (`TRITON_INTERPRET=1`), where every load and store "
                   "address is checked; the kernel code is the same code that runs on a GPU.")
    elif kind.startswith("sanitizer:"):
        out.append(f"NVIDIA compute-sanitizer ({kind.split(':', 1)[1]}) reports errors when {api} runs on a {inp} input.")
    dtypes = [d for d in finding.get("dtypes") or [] if d != dt]
    if dtypes:
        out.append(f"The same failure also shows with {', '.join(dtypes)} inputs.")
    if finding.get("regression"):
        out.append("This input used to pass at an earlier upstream commit, so this is a regression.")
    return out


def _expected(finding: dict) -> str:
    kind, bwd = finding["kind"], _is_backward(finding)
    if kind in ("numeric", "nan_mismatch", "shape"):
        what = "gradients" if bwd else "output"
        return (f"The {what} should match a float64 PyTorch reference within the usual "
                f"{finding['case']['dtype']} tolerance, as the PyTorch reference in that dtype does.")
    if kind == "input_mutated":
        return "The input tensors should be unchanged after the call."
    if kind == "grad_output_mutated":
        return "The incoming gradient should be unchanged after the backward pass."
    if kind == "nondeterministic":
        return "Two calls on identical inputs should return identical results."
    if kind == "exception":
        return "The call should succeed (the PyTorch reference handles this input), or reject it with a clear error."
    if kind == "out_of_bounds":
        return "Every load and store should stay inside the tensors passed to the kernel (masked where a block is larger than the data)."
    if kind == "data_race":
        return "Programs of one launch should write disjoint memory, or use atomic operations where they share it."
    return "No errors."


def _commit_link(repo: str, commit: str) -> str:
    if not commit:
        return "unknown"
    if repo.startswith("https://github.com/"):
        return f"[`{commit[:12]}`]({repo.removesuffix('.git').rstrip('/')}/commit/{commit})"
    return f"`{commit}`"


def _seen(report: dict, run_url: str) -> str:
    run = f"[run]({run_url})" if run_url else "local run"
    return f"{run} at upstream commit {_commit_link(report.get('repo', ''), report.get('upstream_commit', ''))}"


def _last_seen(report: dict, run_url: str) -> str:
    return f"Last seen: {_seen(report, run_url)}"


def _environment(report: dict) -> list[str]:
    env = report.get("environment") or {}
    commit = report.get("upstream_commit", "")
    lines = []
    for dist, ver in (env.get("packages") or {}).items():
        lines.append(f"- {dist}: {ver}" + (f" (commit {_commit_link(report.get('repo', ''), commit)})" if commit else ""))
    if not env.get("packages") and commit:
        lines.append(f"- {report['project']}: commit {_commit_link(report.get('repo', ''), commit)}")
    for key, label in (("torch", "PyTorch"), ("triton", "Triton"), ("python", "Python"), ("device", "Device"), ("os", "OS")):
        if env.get(key):
            lines.append(f"- {label}: {env[key]}")
    if not env.get("device") and report.get("device"):
        lines.append(f"- Device: {report['device']}")
    if env.get("env_report"):
        cmd = (report.get("bug_report") or {}).get("env_command", "")
        lines += ["", f"<details><summary>Output of <code>{cmd}</code></summary>", "", "```", env["env_report"], "```", "", "</details>"]
    return lines


def body(report: dict, finding: dict, run_url: str, first_seen: str = "") -> str:
    project, case = report["project"], finding["case"]
    cfg = report.get("bug_report") or {}
    sections = {**DEFAULT_SECTIONS, **(cfg.get("sections") or {})}
    on_cpu = not str(report.get("device", "")).startswith("cuda")
    lines = [
        f"<!-- {MARKER}: {signature(project, finding)} -->",
        f"<!-- gpu-kernel-fuzz-format: {FORMAT_VERSION} -->",
        f"> Found by [gpu-kernel-fuzz]({FUZZER_URL}), a continuous fuzzer for GPU kernels. This report follows "
        f"{project}'s bug report template so it can be filed upstream after review; it has not been filed upstream.",
    ]
    if on_cpu:
        lines += [
            ">",
            "> **Not yet confirmed on a GPU.** Found and reproduced on CPU with Triton's interpreter "
            "(`TRITON_INTERPRET=1`, with gpu-kernel-fuzz's shims for libdevice functions and float arguments, "
            "which the interpreter lacks). Run the script below on a GPU before reporting upstream.",
        ]
    custom = cfg.get("sections") or {}
    # Templates without an "expected" field get the expectation in the description.
    expected_section = "expected" in custom or not custom
    lines += ["", f"### {sections['describe']}", "", "\n\n".join(_summary(report, finding))]
    if not expected_section:
        lines += ["", f"**Expected:** {_expected(finding)}"]
    lines += ["", f"### {sections['reproduce']}", ""]
    if finding.get("repro"):
        reproduced = finding.get("repro_returncode") not in (None, 0) and finding.get("repro_stats") is not None
        lines += [
            f"Standalone script; it needs only PyTorch and {project}, and fails with an `AssertionError` when the bug shows. "
            "Without a GPU, run it with `TRITON_INTERPRET=1`.",
            "",
            "```python",
            finding["repro"].rstrip(),
            "```",
            "",
        ]
        if finding.get("repro_output"):
            where = "a GPU" if not on_cpu else "CPU with Triton's interpreter"
            status = "Output" if reproduced else "Output (**this run did not reproduce the failure**; see the fuzzer details)"
            lines += [f"{status}, on {where}:", "", "```", finding["repro_output"].rstrip(), "```"]
    else:
        lines += ["```sh", f"gpu-kernel-fuzz replay projects/{project} --case {shlex.quote(json.dumps(case, sort_keys=True))}", "```"]
    if finding.get("sanitizer"):
        lines += ["", "Compute Sanitizer:", "", "```", finding["sanitizer"].strip(), "```"]
    if expected_section:
        lines += ["", f"### {sections['expected']}", "", _expected(finding)]
    lines += ["", f"### {sections['environment']}", "", *_environment(report)]

    case_json = json.dumps(case, sort_keys=True)
    first = first_seen or _seen(report, run_url)
    lines += [
        "",
        "<details><summary>Fuzzer details</summary>",
        "",
        f"- Target: `{finding['target']}`, failure kind: `{finding['kind']}`, layout: `{case['layout']}`",
        "- Suggested priority: **{}** ({})".format(*finding_priority(finding)),
        f"- First seen: {first}",
        "- " + _last_seen(report, run_url),
        f"- Seen {finding.get('hits', 1)} time(s) after shrinking, in dtypes "
        f"{', '.join(f'`{d}`' for d in finding.get('dtypes') or [case['dtype']])}; "
        f"original case dims `{finding['original']['dims']}`, minimized to `{case['dims']}`",
        "",
        "Fuzzer verdict:",
        "",
        "```",
        (finding.get("detail") or "").strip(),
        "```",
        "",
        "Replay with the fuzzer:",
        "",
        "```sh",
        f"gpu-kernel-fuzz replay projects/{project} --case {shlex.quote(case_json)}",
        "```",
        "",
        "Opened automatically by the continuous-fuzzing workflow. Close as *completed* once fixed "
        "(it is reopened if the bug comes back) or as *not planned* to stop tracking it.",
        "",
        "</details>",
    ]
    return "\n".join(lines)


def _existing_issues(api: Api, every: bool = False):
    """Map signature -> issue, over every issue with the label, open first.

    With every=True, return the list of all those issues instead."""
    found: dict[str, dict] = {}
    allissues: list[dict] = []
    page = 1
    while True:
        batch = api("GET", f"issues?labels={LABEL}&state=all&per_page=100&page={page}", None) or []
        for issue in batch:
            if "pull_request" in issue:
                continue
            allissues.append(issue)
            m = _MARKER_RE.search(issue.get("body") or "")
            if not m:
                continue
            sig = m.group(1)
            prev = found.get(sig)
            # Prefer an open issue, then the most recently created one.
            if prev is None or (issue["state"] == "open" and prev["state"] != "open"):
                found[sig] = issue
        if len(batch) < 100:
            return allissues if every else found
        page += 1


def _ensure_label(api: Api) -> None:
    labels = [(LABEL, "d93f0b", "Opened by the continuous fuzzer"), *PRIORITY_LABELS.values()]
    for name, color, description in labels:
        try:
            api("POST", "labels", {"name": name, "color": color, "description": description})
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422: the label already exists
                raise


def _add_priority(api: Api, issue: dict, level: str, dry_run: bool, log) -> None:
    """Label an issue with its priority unless it already has one (maybe set by hand)."""
    if _has_priority(issue):
        return
    name = PRIORITY_LABELS[level][0]
    log(f"  priority: #{issue['number']} -> {name}")
    if not dry_run:
        api("POST", f"issues/{issue['number']}/labels", {"labels": [name]})
    issue["labels"] = _label_names(issue) + [name]


def prioritize_issues(api: Api, dry_run: bool = False, log=print) -> dict[str, list]:
    """Add a priority label to every finding issue (open or closed) that lacks one."""
    if not dry_run:
        _ensure_label(api)
    done: dict[str, list] = {"high": [], "medium": [], "low": [], "kept": []}
    for issue in _existing_issues(api, every=True):
        if _has_priority(issue):
            done["kept"].append(issue["number"])
            continue
        p = issue_priority(issue)
        if p is None:
            continue
        log(f"#{issue['number']}: {p[0]} ({p[1]})")
        done[p[0]].append(issue["number"])
        _add_priority(api, issue, p[0], dry_run, lambda *_: None)
    return done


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
                level = finding_priority(f)[0]
                new = api("POST", "issues", {"title": title(project, f), "body": body(report, f, run_url),
                                             "labels": [LABEL, PRIORITY_LABELS[level][0]]})
                existing[sig] = new
                log(f"  {new.get('html_url', '')}")
            continue
        num = issue["number"]
        if issue["state"] == "closed" and issue.get("state_reason") == "not_planned":
            done["skipped"].append(sig)
            log(f"skip: #{num} was closed as not planned ({sig})")
            continue
        old_body = issue.get("body") or ""
        fmt = _FORMAT_RE.search(old_body)
        upgrade = not fmt or int(fmt.group(1)) < FORMAT_VERSION
        # A closed issue's reproducer may no longer fail (the fix that closed
        # it), so a reopen carries the case that failed now.
        if upgrade or issue["state"] == "closed":
            # Rewrite title and body, keeping when it was first seen.
            m = _FIRST_SEEN_RE.search(old_body)
            new_body = body(report, f, run_url, first_seen=m.group(1) if m else "")
        else:
            new_body = _LAST_SEEN_RE.sub(lambda mm: (mm.group(1) or "") + _last_seen(report, run_url), old_body, count=1)
        new_title = title(project, f) if upgrade or issue["state"] == "closed" else issue.get("title")
        if issue["state"] == "closed":
            done["reopened"].append(sig)
            log(f"reopen: #{num} ({sig})")
            if not dry_run:
                api("PATCH", f"issues/{num}", {"state": "open", "body": new_body, "title": new_title})
                api("POST", f"issues/{num}/comments", {"body": f"The fuzzer hit this again after it was closed, at {_seen(report, run_url)}. The description above is updated with the latest reproducer and its output."})
            issue["state"] = "open"
        else:
            done["updated"].append(sig)
            log(f"known: #{num} ({sig}), " + ("rewriting in the current format" if upgrade else "updating last seen"))
            if not dry_run and (new_body != old_body or new_title != issue.get("title")):
                api("PATCH", f"issues/{num}", {"body": new_body, "title": new_title})
        _add_priority(api, issue, finding_priority(f)[0], dry_run, log)
        issue["body"] = new_body
    return done


def _api_from_env(repo: str, dry_run: bool) -> Api:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token and not dry_run:
        raise SystemExit("set GITHUB_TOKEN (or GH_TOKEN), or pass --dry-run")
    return github_api(repo, token, os.environ.get("GITHUB_API_URL", "https://api.github.com"))


def recheck_findings(report: dict, project_dir: str, device: str = "cpu", log=print) -> list[str]:
    """Drop findings that the current checkout's oracle and targets pass.

    A long fuzz run checks cases with the code it started from. When a fix
    to the oracle or a target lands on main during the run, its findings can
    be stale: filing them reopens issues closed for that fix. Run from the
    latest main, this re-checks each finding's case and keeps only the ones
    that still fail. Returns the signatures dropped.
    """
    from .case import Case
    from .oracle import check
    from .project import load_project

    project = load_project(project_dir)
    targets = {t.name: t for t in project.targets}
    dropped: list[str] = []
    for entry in report.get("targets", []):
        kept = []
        for f in entry.get("findings", []):
            sig = signature(report["project"], f)
            if str(f.get("kind", "")).startswith("sanitizer"):
                kept.append(f)  # found by compute-sanitizer on a GPU; not re-run here
                continue
            case = Case(**f["case"])
            target = targets.get(case.target)
            if target is None or case.values not in target.values or case.torch_dtype not in target.dtypes:
                dropped.append(sig)
                log(f"drop: {sig}: the current target no longer runs this case")
                continue
            try:
                verdict = check(target, case, device)
            except Exception as exc:  # noqa: BLE001
                log(f"keep: {sig}: recheck raised {exc!r}")
                kept.append(f)
                continue
            if verdict.ok:
                dropped.append(sig)
                log(f"drop: {sig}: passes with the current oracle ({verdict.kind})")
            else:
                kept.append(f)
        entry["findings"] = kept
    return dropped


def main_file_issues(findings_path: str, repo: str, run_url: str, dry_run: bool, recheck: str = "") -> int:
    with open(findings_path) as fh:
        report = json.load(fh)
    if recheck:
        recheck_findings(report, recheck)
    file_issues(report, _api_from_env(repo, dry_run), run_url=run_url, dry_run=dry_run)
    return 0


def main_prioritize_issues(repo: str, dry_run: bool) -> int:
    done = prioritize_issues(_api_from_env(repo, dry_run), dry_run=dry_run)
    print(", ".join(f"{k}: {len(v)}" for k, v in done.items()))
    return 0
