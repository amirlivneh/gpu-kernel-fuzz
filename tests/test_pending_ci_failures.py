"""scripts/pending-ci-failures.py: which failed CI runs still need an investigation."""

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / "scripts" / "pending-ci-failures.py"
_spec = importlib.util.spec_from_file_location("pending_ci_failures", _path)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

RUN = {"id": 42, "status": "completed", "conclusion": "failure", "head_sha": "abc", "html_url": "u"}


def _job(name, *failed, conclusion="failure"):
    steps = [{"name": "Install", "conclusion": "success"}]
    steps += [{"name": s, "conclusion": "failure"} for s in failed]
    return {"name": name, "conclusion": conclusion, "steps": steps}


def test_latest_completed_skips_cancelled_and_in_progress_runs():
    runs = [{"id": 3, "status": "in_progress", "conclusion": None},
            {"id": 2, "status": "completed", "conclusion": "cancelled"},
            {"id": 1, "status": "completed", "conclusion": "success"}]
    assert pc.latest_completed(runs)["id"] == 1


def test_failed_ci_run_is_pending():
    p = pc.pending("ci.yml", RUN, [_job("test", "Unit tests")], [])
    assert p["run_id"] == 42 and p["failed"] == ["test: Unit tests"] and p["marker"] == pc.marker(42)


def test_successful_run_is_not_pending():
    assert pc.pending("ci.yml", dict(RUN, conclusion="success"), [], []) is None


def test_fuzz_step_failure_is_findings_not_a_ci_failure():
    assert pc.pending("fuzz.yml", RUN, [_job("fuzz fla 2/7", "Fuzz")], []) is None


def test_fuzz_failure_outside_the_fuzz_step_is_pending():
    jobs = [_job("fuzz fla 2/7", "Fuzz"), _job("fuzz vllm 1/2", "Open issues for findings")]
    assert pc.pending("fuzz.yml", RUN, jobs, [])["failed"] == ["fuzz vllm 1/2: Open issues for findings"]


def test_job_that_failed_without_a_failed_step_counts():
    assert pc.pending("fuzz.yml", RUN, [_job("merge-corpus")], []) is not None


def test_marker_for_this_run_clears_it():
    assert pc.pending("ci.yml", RUN, [_job("test", "Unit tests")], ["x\n" + pc.marker(42)]) is None


def test_marker_for_another_run_does_not_count():
    assert pc.pending("ci.yml", RUN, [_job("test", "Unit tests")], [pc.marker(41)]) is not None
