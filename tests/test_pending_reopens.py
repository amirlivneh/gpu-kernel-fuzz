"""scripts/pending-reopens.py: which reopened issues still need an investigation."""

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / "scripts" / "pending-reopens.py"
_spec = importlib.util.spec_from_file_location("pending_reopens", _path)
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
ISSUE = {"number": 7, "state": "open", "title": "t", "html_url": "u", "labels": [{"name": "fuzz-finding"}]}


def _reopen(t):
    return {"event": "reopened", "created_at": t, "actor": {"login": "github-actions[bot]"}}


def _triage(t):
    return {"body": pr.TRIAGE_MARKER + "\nnoise", "created_at": t}


def test_never_reopened_is_not_pending():
    assert pr.pending(ISSUE, [{"event": "closed", "created_at": "2026-12-18T00:00:00Z"}], [], NOW) is None


def test_reopen_without_investigation_is_pending():
    p = pr.pending(ISSUE, [_reopen("2026-12-17T00:00:00Z"), _reopen("2026-12-18T00:00:00Z")], [], NOW)
    assert p["number"] == 7 and p["times_reopened"] == 2 and p["reopened_at"] == "2026-12-18T00:00:00Z"


def test_investigation_after_latest_reopen_clears_it():
    assert pr.pending(ISSUE, [_reopen("2026-12-18T00:00:00Z")], [_triage("2026-12-18T01:00:00Z")], NOW) is None


def test_investigation_of_an_earlier_reopen_does_not_count():
    events = [_reopen("2026-12-17T00:00:00Z"), _reopen("2026-12-18T00:00:00Z")]
    assert pr.pending(ISSUE, events, [_triage("2026-12-17T01:00:00Z")], NOW) is not None


def test_plain_comment_does_not_count():
    comments = [{"body": "The fuzzer hit this again", "created_at": "2026-12-18T01:00:00Z"}]
    assert pr.pending(ISSUE, [_reopen("2026-12-18T00:00:00Z")], comments, NOW) is not None


def test_closed_issue_is_not_pending():
    assert pr.pending({**ISSUE, "state": "closed"}, [_reopen("2026-12-18T00:00:00Z")], [], NOW) is None


def test_in_progress_label_skips_until_stale():
    issue = {**ISSUE, "labels": [{"name": "fuzz-finding"}, {"name": pr.IN_PROGRESS}]}
    labelled = {"event": "labeled", "label": {"name": pr.IN_PROGRESS}}
    fresh = [_reopen("2026-12-19T00:00:00Z"), {**labelled, "created_at": "2026-12-19T10:00:00Z"}]
    stale = [_reopen("2026-12-19T00:00:00Z"), {**labelled, "created_at": "2026-12-19T01:00:00Z"}]
    assert pr.pending(issue, fresh, [], NOW) is None
    assert pr.pending(issue, stale, [], NOW) is not None
