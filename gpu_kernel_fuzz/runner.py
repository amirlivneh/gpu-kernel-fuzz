"""The fuzz loop: replay the corpus, generate, check, shrink, deduplicate."""

from __future__ import annotations

import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .case import Case
from . import coverage as cov
from . import inventory
from .corpus import Corpus, coverage_key
from .generate import mutate_case, sample_case
from .oracle import Verdict, check
from .schedule import Scheduler
from .shrink import shrink
from .spec import Params, Target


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
    # Standalone reproduction (see repro.py), filled in by `run` before the
    # report is written.
    api: str = ""
    repro: str = ""
    repro_output: str = ""
    repro_returncode: Optional[int] = None
    repro_stats: Optional[dict] = None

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
    # Corpus cases not replayed because the time budget ran out first.
    replay_skipped: int = 0
    findings: list[Finding] = field(default_factory=list)
    # Set when the target could not be exercised at all (every case errored),
    # which points at the setup, not at a kernel bug.
    error: Optional[str] = None
    coverage: Counter = field(default_factory=Counter)
    # A few passing cases with new coverage keys, kept for sanitizer replay.
    passing_sample: list[Case] = field(default_factory=list)
    # "interpreter" (code coverage under TRITON_INTERPRET) or "input-class".
    feedback: str = "input-class"
    # Fuzz cases run before the first finding (None: nothing found).
    first_finding_case: Optional[int] = None
    first_finding_seconds: Optional[float] = None
    # Interpreter coverage reached by all cases run (corpus replay included).
    interpreter_coverage: dict = field(default_factory=dict)
    # @triton.jit kernels in the traced modules that no case launched.
    unlaunched_kernels: list[str] = field(default_factory=list)
    # (cases run, corpus size, distinct features) after each fuzz case.
    history: list[tuple[int, int, int]] = field(default_factory=list)
    # Kernel inventory (see inventory.py): top-level package directories the
    # target launched kernels from, and the kernels that ran.
    kernel_roots: list[str] = field(default_factory=list)
    launched_kernels: list[str] = field(default_factory=list)
    # Kernel lines that ran, per inventory id (for line coverage per kernel).
    kernel_line_hits: dict = field(default_factory=dict)
    # Integers the kernels use (block and chunk sizes) that sizes were aimed at.
    size_dictionary: list[int] = field(default_factory=list)
    # Settings coverage: how often each parameter value and each autotune
    # config ran (see settings_coverage()).
    param_counts: dict = field(default_factory=dict)
    config_counts: dict = field(default_factory=dict)
    config_totals: dict = field(default_factory=dict)
    declared_params: dict = field(default_factory=dict)

    def note_settings(self, case: Case, configs: dict) -> None:
        for name, value in case.params.items():
            if name in self.declared_params:
                self.param_counts.setdefault(name, Counter())[repr(value)] += 1
        for kernel, (config, total) in configs.items():
            self.config_counts.setdefault(kernel, Counter())[config] += 1
            self.config_totals[kernel] = max(total, self.config_totals.get(kernel, 0))

    def settings_coverage(self) -> dict:
        """Per parameter: values run (and declared values never run); per autotuned kernel: configs run."""
        params = {}
        for name, counts in sorted(self.param_counts.items()):
            entry = {"values_run": dict(counts)}
            if name in self.declared_params:
                entry["never_run"] = [v for v in self.declared_params[name] if v not in counts]
            params[name] = entry
        for name, declared in self.declared_params.items():
            if name not in params:
                params[name] = {"values_run": {}, "never_run": list(declared)}
        autotune = {
            k: {"configs_run": len(c), "configs_listed": self.config_totals.get(k, 0), "counts": dict(c)}
            for k, c in sorted(self.config_counts.items())
        }
        return {"params": params, "autotune": autotune}


def _settings_features(case: Case, verdict: Verdict, result: TargetResult) -> set:
    """Interpreter features plus the case's dtype, layout, settings and autotune configs."""
    # dtype, layout, view and value class change numerics without changing
    # the code path under the interpreter, so they are features too, alone
    # and paired with the dtype (a float16 run of the "tiny" values is not
    # covered by a float32 one).
    view = case.view if case.layout == "padded" else "contiguous"
    features = set(verdict.features) | {
        ("input", "dtype", case.dtype),
        ("input", "layout", case.layout),
        ("input", "view", view),
        ("input", "values", case.values),
        ("input", "dtype+view", case.dtype, view),
        ("input", "dtype+values", case.dtype, case.values),
    }
    for name, value in case.params.items():
        if name in result.declared_params:
            features.add(("param", name, repr(value)))
    for kernel, (config, _) in verdict.configs.items():
        features.add(("config", kernel, config))
    return features


def fuzz_target(
    target: Target,
    device: str,
    iterations: int = 200,
    seconds: Optional[float] = None,
    seed: int = 0,
    max_findings: int = 10,
    corpus: Optional[Corpus] = None,
    log=print,
    feedback: str = "auto",
    mutate_fraction: float = 0.5,
    deadline: Optional[float] = None,
) -> TargetResult:
    """Fuzz one target.

    feedback: "interpreter" keeps cases that add interpreter code coverage and
    derives half of the new cases by mutating them; "input-class" keeps one
    case per input class and only samples fresh cases; "auto" picks
    "interpreter" when TRITON_INTERPRET=1, else "input-class".

    seconds bounds this target's run; deadline (a time.time() value) bounds
    the whole project run. Corpus replay, fuzzing and shrinking all stop at
    the earlier of the two, so one slow target cannot overrun a CI job.
    Shrinking a finding gets a short grace period past it.
    """
    if feedback == "auto":
        feedback = "interpreter" if cov.interpreter_active() else "input-class"
    if feedback not in ("interpreter", "input-class"):
        raise ValueError(f"unknown feedback mode: {feedback}")
    rng = random.Random(f"{seed}:{target.name}")
    result = TargetResult(target.name, feedback=feedback)
    if isinstance(target.params, Params):
        # Seeds are not settings: leave them out of settings coverage.
        result.declared_params = {n: [repr(v) for v in target.params.choices(n)] for n in target.params.settings()}
    # Trace whenever the interpreter runs, so both modes report coverage.
    tracer = None
    if cov.interpreter_active():
        code = getattr(target.kernel, "__code__", None)
        tracer = cov.CoverageTracer(roots=(os.path.dirname(code.co_filename),) if code else ())
    seen: set = set()
    scheduler = Scheduler()
    sizes: list[int] = []
    by_signature: dict[tuple, Finding] = {}
    by_kind_dtype: Counter = Counter()
    run = lambda t, c: check(t, c, device)  # noqa: E731
    start = time.monotonic()
    corpus = corpus or Corpus(None, "", target.name)
    end = min(
        time.time() + seconds if seconds is not None else float("inf"),
        deadline if deadline is not None else float("inf"),
    )

    def out_of_time() -> bool:
        return time.time() > end

    def record_failure(case: Case, verdict: Verdict, regression: bool) -> bool:
        """Shrink and store a failure. Returns True when the finding cap is hit."""
        if result.first_finding_case is None:
            result.first_finding_case = result.cases
            result.first_finding_seconds = time.monotonic() - start
        key = (verdict.kind, case.dtype)
        by_kind_dtype[key] += 1
        # Shrink only the first few hits of each (kind, dtype), so one bug
        # cannot eat the whole budget.
        if by_kind_dtype[key] > 3:
            return False
        grace = min(600.0, 0.05 * seconds) if seconds is not None else 600.0
        small, small_v = shrink(target, case, verdict, run, deadline=max(end, time.time()) + grace)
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
        if case.values not in target.values or case.torch_dtype not in target.dtypes:
            # The target no longer draws these values or this dtype (they
            # were dropped as a source of noise); the case is out of scope.
            continue
        if out_of_time():
            result.replay_skipped += 1
            continue
        result.corpus_replayed += 1
        began = time.monotonic()
        verdict = check(target, case, device, tracer)
        result.note_settings(case, verdict.configs)
        seen.update(verdict.features)
        features = _settings_features(case, verdict, result)
        corpus.features.update(features)
        scheduler.observe(features)
        if verdict.ok and reason == "coverage":
            scheduler.add(case, features, time.monotonic() - began)
        if verdict.ok or verdict.kind == "invalid":
            continue
        if record_failure(case, verdict, regression=(reason == "coverage")):
            break

    # 2. Fuzz new cases.
    exceptions_only = 0
    while result.cases < iterations and len(result.findings) < max_findings:
        if out_of_time():
            break
        if tracer is not None and result.cases % 32 == 0:
            sizes = tracer.sizes()
        if feedback == "interpreter" and len(scheduler) and rng.random() < mutate_fraction:
            parent = scheduler.pick(rng)
            other = scheduler.pick(rng) if len(scheduler) > 1 else None
            case = mutate_case(target, parent, rng, sizes, other if other is not parent else None)
            result.coverage["mutated"] += 1
        else:
            case = sample_case(target, rng, sizes)
        result.cases += 1
        result.coverage[f"dtype={case.dtype}"] += 1
        result.coverage[f"layout={case.layout}"] += 1
        if case.layout == "padded":
            result.coverage[f"view={case.view or 'padded'}"] += 1
        result.coverage[f"values={case.values}"] += 1
        began = time.monotonic()
        verdict = check(target, case, device, tracer)
        cost = time.monotonic() - began
        result.note_settings(case, verdict.configs)
        seen.update(verdict.features)
        if verdict.kind != "invalid":
            scheduler.observe(_settings_features(case, verdict, result))
        result.history.append((result.cases, len(corpus.entries), len(seen)))
        if verdict.kind == "invalid":
            result.invalid += 1
            continue
        if verdict.ok:
            if feedback == "interpreter":
                # dtype and layout change numerics without changing the code
                # path under the interpreter, so they count as features too.
                # So do settings: each parameter value and each autotune
                # config gets a corpus case to mutate from.
                features = _settings_features(case, verdict, result)
                kept = corpus.consider_features(case, features)
                if kept:
                    scheduler.add(case, features, cost)
            else:
                # Also keep the first case to run each setting value or
                # autotune config, so corpus replay covers them all.
                settings = {f for f in _settings_features(case, verdict, result) if f[0] in ("param", "config")}
                kept = corpus.consider(case) or corpus.consider_features(case, settings)
            if kept and len(result.passing_sample) < 8:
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
    if tracer is not None:
        result.interpreter_coverage = cov.summarize(seen)
        result.unlaunched_kernels = tracer.unlaunched_kernels()
        result.size_dictionary = tracer.sizes()
        result.kernel_roots = tracer.kernel_roots()
        result.launched_kernels = inventory.launched_ids(tracer.launched, result.kernel_roots)
        result.kernel_line_hits = inventory.kernel_line_hits(cov.kernel_line_hits(seen), result.kernel_roots)
    result.corpus_added = corpus.added
    corpus.save()
    result.seconds = time.monotonic() - start
    return result
