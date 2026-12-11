"""The corpus growth dashboard builds records, a summary and a page from reports."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "corpus-dashboard.py"
spec = importlib.util.spec_from_file_location("corpus_dashboard", SCRIPT)
dash = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dash)


def _report(corpus_added, features=None):
    target = {"target": "softmax", "cases": 100, "corpus_replayed": 4, "corpus_added": corpus_added, "findings": []}
    if features is not None:
        target.update(interpreter_coverage={"features": features, "kernel_lines": 9}, unlaunched_kernels=["_bwd"])
    return {"project": "demo", "device": "cpu", "upstream_commit": "abc", "targets": [target]}


def test_records_summary_and_page(tmp_path):
    old = dash.records_from_report(_report(3), {"id": 1, "run_number": 1, "created_at": "2026-12-01T00:00:00Z"}, 10)
    new = dash.records_from_report(_report(2, features=40), {"id": 2, "run_number": 2, "created_at": "2026-12-02T00:00:00Z"}, 11)
    assert old[0]["corpus_size"] == 7 and old[0]["features"] is None and old[0]["unlaunched_kernels"] is None
    assert new[0]["features"] == 40 and new[0]["unlaunched_kernels"] == ["_bwd"]

    md = dash.summary_markdown(old + new, "")
    assert "| demo | `softmax` |" in md and "| 6 (-1) |" in md and "`_bwd`" in md

    history = tmp_path / "history.json"
    history.write_text(json.dumps({"artifacts": [10, 11], "records": old + new}))
    assert dash.main(["render", "--history", str(history), "--out", str(tmp_path / "out")]) == 0
    page = (tmp_path / "out" / "index.html").read_text()
    assert "/*DATA*/" not in page and '"target":"softmax"' in page
