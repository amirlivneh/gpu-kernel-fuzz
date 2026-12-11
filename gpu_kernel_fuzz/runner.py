"""The fuzz loop: replay the corpus, generate, check, shrink, deduplicate."""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .case import Case
from .corpus import Corpus, coverage_key
from .generate import sample_case
from .oracle import Verdict, check
from .shrink import shrink
from .spec import Target


@dataclass
class Finding:
    target: str
    kind: str
    case: Case  # minimized
    original: Case
    detail: str
    hits: int = 1
    sanitizer: Optional[str] = None
    regression: bool = False  # a corpus case that used to pass now fails
    dtypes: list[str] = field(default_factory=list)

    @property
    def signature(self) -> tuple:
        # One finding per (target, failure kind, minimized layout); the same
        # bug seen in several dtypes is merged and the dtypes are listed.
        return (self.target, self.kind, self.case.layout)


@dataclass
class TargetResult:
    target: str
    cases: int = 0
    corpus_replayed: int = 0
    corpus_added: int = 0
    invalid: int = 0
    seconds: float = 0.0
    findings: list[Finding] = field(default_factory=list)
    # Set when the target could not be exercised at all (every case errored),
    # which points at the setup, not at a kernel bug.
    error: Optional[str] = None
    coverage: Counter = field(default_factory=Counter)
    # A few passing cases with new coverage keys, kept for sanitizer replay.
    passing_sample: list[Case] = field(default_factory=list)


def fuzz_target(
    target: Target,
    device: str,
    iterations: int = 200,
    seconds: Optional[float] = None,
    seed: int = 0,
    max_findings: int = 10,
    corpus: Optional[Corpus] = None,
    log=print,
) -> TargetResult:
    rng = random.Random(f"{seed}:{target.name}")
    result = TargetResult(target.name)
    by_signature: dict[tuple, Finding] = {}
    by_kind_dtype: Counter = Counter()
    run = lambda t, c: check(t, c, device)  # noqa: E731
    start = time.monotonic()
    corpus = corpus or Corpus(None, "", target.name)

    def record_failure(case: Case, verdict: Verdict, regression: bool) -> bool:
        """Shrink and store a failure. Returns True when the finding cap is hit."""
        key = (verdict.kind, case.dtype)
        by_kind_dtype[key] += 1
        # Shrink only the first few hits of each (kind, dtype), so one bug
        # cannot eat the whole budget.
        if by_kind_dtype[key] > 3:
            return False
        small, small_v = shrink(target, case, verdict, run)
        finding = Finding(target.name, small_v.kind, small, case, small_v.detail, regression=regression, dtypes=[small.dtype])
        if finding.signature in by_signature:
            prior = by_signature[finding.signature]
            prior.hits += 1
            if small.dtype not in prior.dtypes:
                prior.dtypes.append(small.dtype)
            return False
        by_signature[finding.signature] = finding
        result.findings.append(finding)
        corpus.consider(small, reason="finding")
        tag = " REGRESSION" if regression else ""
        log(f"  [{target.name}]{tag} {finding.kind} ({small.dtype}, {small.layout}) dims={small.dims}")
        detail_lines = [l for l in small_v.detail.strip().splitlines() if l.strip()]
        for line in detail_lines[-3:]:
            log(f"      {line.strip()}")
        log(f"      replay case: {small.to_json()}")
        return len(result.findings) >= max_findings

    # 1. Replay the saved corpus. Cases saved for coverage passed when they
    #    were saved, so a failure now is a regression upstream.
    for case, reason in corpus.cases():
        if case.target != target.name:
            continue
        result.corpus_replayed += 1
        verdict = run(target, case)
        if verdict.ok or verdict.kind == "invalid":
            continue
        if record_failure(case, verdict, regression=(reason == "coverage")):
            break

    # 2. Fuzz new cases.
    exceptions_only = 0
    while result.cases < iterations and len(result.findings) < max_findings:
        if seconds is not None and time.monotonic() - start > seconds:
            break
        case = sample_case(target, rng)
        result.cases += 1
        result.coverage[f"dtype={case.dtype}"] += 1
        result.coverage[f"layout={case.layout}"] += 1
        verdict = run(target, case)
        if verdict.kind == "invalid":
            result.invalid += 1
            continue
        if verdict.ok:
            if corpus.consider(case) and len(result.passing_sample) < 8:
                result.passing_sample.append(case)
            continue
        if verdict.kind == "exception":
            exceptions_only += 1
            if exceptions_only == result.cases and result.cases >= 20:
                result.error = "every case raised an exception; check the target's setup:\n" + verdict.detail.strip()
                log(f"  [{target.name}] SETUP ERROR: every one of the first {result.cases} cases raised")
                for line in verdict.detail.strip().splitlines()[-4:]:
                    log(f"      {line.strip()}")
                break
        if record_failure(case, verdict, regression=False):
            break

    result.coverage["coverage_keys_total"] = len({coverage_key(c) for c, r in corpus.cases() if r == "coverage"})
    result.corpus_added = corpus.added
    corpus.save()
    result.seconds = time.monotonic() - start
    return result
