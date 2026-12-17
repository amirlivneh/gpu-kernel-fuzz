"""Issue filing: one issue per finding signature, no duplicates across runs."""

import copy

from gpu_kernel_fuzz.issues import (FORMAT_VERSION, LABEL, file_issues, finding_priority, prioritize_issues, priority,
                                   small_error)


def _report(commit="abc123"):
    case = {"target": "softmax", "dims": {"M": 1, "N": 3}, "dtype": "float16", "values": "normal",
            "layout": "padded", "seed": 7, "params": {}}
    finding = {"target": "softmax", "kind": "numeric", "case": case, "original": {**case, "dims": {"M": 9, "N": 33}},
               "detail": "max abs err 0.4", "hits": 2, "sanitizer": None, "regression": False, "dtypes": ["float16"]}
    return {"project": "demo", "repo": "https://github.com/x/demo", "device": "cpu", "upstream_commit": commit,
            "targets": [{"target": "softmax", "findings": [finding]}]}


class FakeGitHub:
    def __init__(self):
        self.issues, self.calls = [], []

    def __call__(self, method, path, body=None):
        self.calls.append((method, path))
        if method == "GET" and path.startswith("issues?"):
            return copy.deepcopy(self.issues) if "page=1" in path else []
        if method == "POST" and path == "labels":
            return {}
        if method == "POST" and path == "issues":
            issue = {"number": len(self.issues) + 1, "state": "open", "state_reason": None, **body}
            self.issues.append(issue)
            return issue
        num = int(path.split("/")[1])
        issue = self.issues[num - 1]
        if method == "POST" and path.endswith("/labels"):
            issue["labels"] = list(issue.get("labels", [])) + body["labels"]
            return {}
        if method == "PATCH":
            issue.update(body)
            if body.get("state") == "open":
                issue["state_reason"] = "reopened"
        return {}


def test_opens_once_then_updates_last_seen():
    gh = FakeGitHub()
    first = file_issues(_report(), gh, run_url="https://ci/run/1", log=lambda *_: None)
    assert first["opened"] == ["demo|softmax|numeric|padded"]
    assert len(gh.issues) == 1 and gh.issues[0]["labels"] == [LABEL, "priority-medium"]
    assert "M': 1" in gh.issues[0]["body"] and "https://ci/run/1" in gh.issues[0]["body"]

    second = file_issues(_report("def456"), gh, run_url="https://ci/run/2", log=lambda *_: None)
    assert second["updated"] == ["demo|softmax|numeric|padded"]
    assert len(gh.issues) == 1
    body = gh.issues[0]["body"]
    assert "Last seen: [run](https://ci/run/2)" in body and "First seen: [run](https://ci/run/1)" in body
    assert not any(path.endswith("/comments") for _, path in gh.calls)


def test_old_format_issue_is_rewritten_keeping_first_seen():
    gh = FakeGitHub()
    gh.issues.append({"number": 1, "state": "open", "state_reason": None, "title": "old title", "labels": [LABEL],
                      "body": "<!-- gpu-kernel-fuzz-signature: demo|softmax|numeric|padded -->\n"
                              "First seen: [run](https://ci/run/0) at upstream commit `abc`, device `cpu`\n"
                              "Last seen: [run](https://ci/run/0) at upstream commit `abc`\n"})
    report = _report()
    f = report["targets"][0]["findings"][0]
    f.update(api="fused_softmax", repro="import torch\n", repro_output="AssertionError: Tensor-likes are not close!",
             repro_returncode=1, repro_stats={"kind": "numeric", "what": "output 0", "index": [0, 2], "got": 0.5,
                                               "expected": 0.9, "max_abs_err": 0.4, "bad": 1, "numel": 3, "eager_max_abs_err": 1e-4})
    assert file_issues(report, gh, run_url="https://ci/run/9", log=lambda *_: None)["updated"]
    issue = gh.issues[0]
    assert len(gh.issues) == 1
    assert issue["title"] == "[demo] `fused_softmax` returns incorrect values (float16) with non-contiguous input"
    assert f"gpu-kernel-fuzz-format: {FORMAT_VERSION}" in issue["body"]
    assert "First seen: [run](https://ci/run/0)" in issue["body"] and "Last seen: [run](https://ci/run/9)" in issue["body"]
    assert "```python\nimport torch" in issue["body"] and "more than ordinary float16 rounding" in issue["body"]
    assert "Not yet confirmed on a GPU" in issue["body"]

    # The next run only touches the last-seen line.
    before = issue["body"]
    file_issues(report, gh, run_url="https://ci/run/10", log=lambda *_: None)
    assert issue["body"] == before.replace("ci/run/9)", "ci/run/10)").replace("First seen: [run](https://ci/run/10)", "First seen: [run](https://ci/run/0)")


def test_template_sections_are_used():
    report = _report()
    report["bug_report"] = {"sections": {"describe": "🐛 Describe the bug", "reproduce": "Reproduce", "environment": "Versions"}}
    from gpu_kernel_fuzz.issues import body
    text = body(report, report["targets"][0]["findings"][0], "")
    assert "### 🐛 Describe the bug" in text and "### Versions" in text
    assert "### Expected" not in text and "**Expected:**" in text


def test_reopens_fixed_issue_but_not_wontfix():
    gh = FakeGitHub()
    file_issues(_report(), gh, log=lambda *_: None)
    gh.issues[0].update(state="closed", state_reason="completed")
    assert file_issues(_report(), gh, log=lambda *_: None)["reopened"]
    assert gh.issues[0]["state"] == "open" and len(gh.issues) == 1

    # The reopened issue shows the case that failed now, not the one it was closed for.
    gh.issues[0].update(state="closed", state_reason="completed")
    report = _report("def456")
    report["targets"][0]["findings"][0]["case"]["dims"] = {"M": 64, "N": 5}
    file_issues(report, gh, run_url="https://ci/run/3", log=lambda *_: None)
    assert "'M': 64" in gh.issues[0]["body"] and "Last seen: [run](https://ci/run/3)" in gh.issues[0]["body"]

    gh.issues[0].update(state="closed", state_reason="not_planned")
    assert file_issues(_report(), gh, log=lambda *_: None)["skipped"]
    assert gh.issues[0]["state"] == "closed" and len(gh.issues) == 1


def test_no_findings_makes_no_calls():
    gh = FakeGitHub()
    report = _report()
    report["targets"][0]["findings"] = []
    file_issues(report, gh, log=lambda *_: None)
    assert gh.calls == []


def test_dry_run_changes_nothing():
    gh = FakeGitHub()
    assert file_issues(_report(), gh, dry_run=True, log=lambda *_: None)["opened"]
    assert all(method == "GET" for method, _ in gh.calls)


def test_repro_stats_without_values_still_files():
    # A standalone reproducer that fails without exposing tensors yields {"kind": ...} only.
    report = _report()
    report["targets"][0]["findings"][0]["repro_stats"] = {"kind": "numeric"}
    gh = FakeGitHub()
    file_issues(report, gh)
    assert len(gh.issues) == 1
    assert "disagree with a float64 reference" in gh.issues[0]["body"]


def test_priority_rules():
    assert priority("numeric", "contiguous")[0] == "high"
    assert priority("nan_mismatch", "padded")[0] == "medium"
    assert priority("numeric", "contiguous", possibly_not_a_bug=True)[0] == "low"
    assert priority("input_mutated", "contiguous")[0] == "medium"
    assert priority("nondeterministic", "contiguous")[0] == "medium"
    assert priority("exception", "contiguous")[0] == "low"
    assert priority("exception", "contiguous", regression=True)[0] == "medium"
    assert priority("numeric", "padded", regression=True)[0] == "high"
    assert priority("sanitizer:memcheck", "contiguous")[0] == "high"


def test_possibly_not_a_bug_from_stats():
    f = _report()["targets"][0]["findings"][0]
    f["case"]["layout"] = "contiguous"
    f["repro_stats"] = {"max_abs_err": 1e-3, "eager_max_abs_err": 9e-4}
    assert finding_priority(f)[0] == "low"
    f["repro_stats"]["eager_max_abs_err"] = 1e-5
    assert finding_priority(f)[0] == "high"


def test_known_issue_gets_priority_once_and_manual_label_is_kept():
    gh = FakeGitHub()
    file_issues(_report(), gh, run_url="u1")
    gh.issues[0]["labels"] = [LABEL]  # opened before priorities existed
    file_issues(_report(), gh, run_url="u2")
    assert gh.issues[0]["labels"] == [LABEL, "priority-medium"]
    gh.issues[0]["labels"] = [LABEL, "priority-high"]  # changed by hand
    file_issues(_report(), gh, run_url="u3")
    assert gh.issues[0]["labels"] == [LABEL, "priority-high"]


def test_prioritize_existing_issues_from_body():
    gh = FakeGitHub()
    file_issues(_report(), gh, run_url="u1")
    gh.issues[0]["labels"] = [LABEL]
    gh.issues.append({"number": 2, "state": "closed", "state_reason": "completed", "title": "t", "labels": [LABEL],
                      "body": "<!-- gpu-kernel-fuzz-signature: demo|x|numeric|contiguous -->\n**Possibly not a bug:** ..."})
    done = prioritize_issues(gh)
    assert done["medium"] == [1] and done["low"] == [2]
    assert gh.issues[1]["labels"] == [LABEL, "priority-low"]
    assert prioritize_issues(gh)["kept"] == [1, 2]


def test_small_numeric_error_is_lowered():
    small = "117/117 elements outside atol=1e-05 rtol=0.0001; max abs err 0.000126; first bad index (0, 0): got 0.47711, expected 0.476984"
    big = ("119/128 elements outside atol=0.0806125 (scaled, at first bad index) rtol=0.008; max abs err 5.02; "
           "first bad index (0, 6): got -0.111816, expected -0.605469")
    near_zero = "882/882 elements outside atol=1e-05 rtol=0.0001; max abs err 1.02e-05; first bad index (0,): got 1.0154e-05, expected -3.93762e-16"
    scaled = ("2/2 elements outside atol=1.99457 (scaled, at first bad index) rtol=0.008; max abs err 19.1; "
              "first bad index (0, 0): got -1.03906, expected -20.125")
    assert small_error(small) and small_error(near_zero)
    assert not small_error(big) and not small_error(scaled) and not small_error("")
    assert priority("numeric", "contiguous", small=True)[0] == "medium"
    assert priority("numeric", "padded", small=True)[0] == "low"
    assert priority("nan_mismatch", "contiguous", small=True)[0] == "high"


def test_recheck_drops_findings_the_current_code_passes():
    """A finding from a run that started before a fix is not filed again."""
    from pathlib import Path

    from gpu_kernel_fuzz.issues import recheck_findings

    project = str(Path(__file__).resolve().parents[1] / "projects" / "example-softmax")
    report = _report()
    stale = report["targets"][0]["findings"][0]  # the correct softmax passes this case
    real = copy.deepcopy(stale)
    real["target"] = real["case"]["target"] = "softmax_stride_bug"  # still wrong on padded rows
    real["case"]["dims"] = {"M": 4, "N": 3}
    report["targets"][0]["findings"].append(real)
    dropped = recheck_findings(report, project, log=lambda *_: None)
    assert dropped == ["demo|softmax|numeric|padded"]
    assert [f["target"] for f in report["targets"][0]["findings"]] == ["softmax_stride_bug"]
