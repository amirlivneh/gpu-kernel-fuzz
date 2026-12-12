"""Issue filing: one issue per finding signature, no duplicates across runs."""

import copy

from gpu_kernel_fuzz.issues import LABEL, file_issues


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
        if method == "PATCH":
            issue.update(body)
            if body.get("state") == "open":
                issue["state_reason"] = "reopened"
        return {}


def test_opens_once_then_updates_last_seen():
    gh = FakeGitHub()
    first = file_issues(_report(), gh, run_url="https://ci/run/1", log=lambda *_: None)
    assert first["opened"] == ["demo|softmax|numeric|padded"]
    assert len(gh.issues) == 1 and gh.issues[0]["labels"] == [LABEL]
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
    assert "gpu-kernel-fuzz-format: 2" in issue["body"]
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
