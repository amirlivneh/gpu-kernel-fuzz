"""Command line: gpu-kernel-fuzz {list,run,replay,show,file-issues,prioritize-issues}."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _pick_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _prepare(device: str) -> None:
    # Triton kernels run on CPU through Triton's interpreter. The variable
    # must be set before Triton is imported, i.e. before loading the project.
    if device == "cpu":
        if "triton" in sys.modules and os.environ.get("TRITON_INTERPRET") != "1":
            print("warning: triton was imported before TRITON_INTERPRET was set", file=sys.stderr)
        os.environ.setdefault("TRITON_INTERPRET", "1")


def _fuzz_one(target_name: str, a: dict):
    """Fuzz one target in a worker process (``run --jobs``)."""
    from .corpus import Corpus
    from .project import load_project
    from .runner import fuzz_target

    _prepare(a["device"])
    project = load_project(a["project"])
    target = next(t for t in project.targets if t.name == target_name)
    corpus = Corpus(Path(a["corpus"]) if a["corpus"] else None, project.name, target.name)
    return fuzz_target(
        target, a["device"], iterations=a["iterations"], seconds=a["seconds"], seed=a["seed"], corpus=corpus,
        feedback=a["feedback"], deadline=a.get("deadline"),
    )


def cmd_list(args) -> int:
    from .project import load_project

    _prepare(_pick_device(args.device))
    project = load_project(args.project)
    print(f"{project.name}  ({project.repo or 'no upstream repo'})")
    for t in project.targets:
        dtypes = ", ".join(str(d).replace("torch.", "") for d in t.dtypes)
        print(f"  {t.name:32s} dims={list(t.dims)} dtypes=[{dtypes}]  {t.description}")
    return 0


def cmd_show(args) -> int:
    """Print project metadata as JSON (used by CI before installing anything)."""
    import json

    from .project import load_meta

    meta = load_meta(args.project)
    commit = args.commit or "{commit}"
    meta["install"] = [cmd.replace("{commit}", commit) for cmd in meta.get("install", []) or []]
    print(json.dumps(meta))
    return 0


def cmd_file_issues(args) -> int:
    from .issues import main_file_issues

    if args.recheck:
        _prepare(_pick_device(args.device))
    return main_file_issues(args.findings, args.repo, args.run_url, args.dry_run, args.recheck)


def cmd_prioritize_issues(args) -> int:
    from .issues import main_prioritize_issues

    return main_prioritize_issues(args.repo, args.dry_run)


def cmd_run(args) -> int:
    from . import sanitize
    from .project import load_project
    from .report import write_reports
    from .corpus import Corpus
    from .runner import Finding, fuzz_target

    from .project import load_meta

    device = _pick_device(args.device)
    if load_meta(args.project).get("requires_gpu", True) and device == "cpu":
        print(f"{args.project} requires a GPU (requires_gpu: true in project.yaml); skipping", file=sys.stderr)
        return 0 if args.allow_skip else 2
    _prepare(device)
    project = load_project(args.project)
    targets = [t for t in project.targets if not args.target or t.name in args.target]
    if device == "cpu":
        gpu_only = [t.name for t in targets if t.requires_gpu]
        if gpu_only:
            print(f"skipping GPU-only target(s) on CPU: {', '.join(gpu_only)}")
        targets = [t for t in targets if not t.requires_gpu]
        if not targets and args.allow_skip:
            print("no CPU-capable targets; skipping")
            return 0
    if args.shard:
        # CI splits a project's targets over several jobs: shard I of N takes
        # every Nth target, starting at the Ith (0-based).
        index, count = (int(x) for x in args.shard.split("/"))
        if not 0 <= index < count:
            print(f"bad --shard {args.shard}: want I/N with 0 <= I < N", file=sys.stderr)
            return 2
        targets = targets[index::count]
        if not targets and args.allow_skip:
            print(f"shard {args.shard} has no targets; skipping")
            return 0
    if not targets:
        print("no matching targets", file=sys.stderr)
        return 2

    jobs = max(1, min(args.jobs or os.cpu_count() or 1, len(targets)))
    seconds = args.seconds
    deadline = None
    if args.total_seconds is not None:
        # Split one wall-clock budget over the targets that run on this
        # device; with parallel jobs, targets run in ceil(n / jobs) rounds.
        seconds = args.total_seconds / -(-len(targets) // jobs)
        # Every target also stops at the end of the whole budget, so a target
        # that overran its share cannot push the last round past the CI job
        # limit (where the job is cancelled and every result is lost).
        deadline = time.time() + args.total_seconds
    print(
        f"fuzzing {project.name} on {device}: {len(targets)} target(s), seed {args.seed}, {jobs} parallel job(s)"
        + (f", {seconds:.0f}s per target" if seconds else "")
    )
    fuzz_args = dict(
        project=args.project, device=device, iterations=args.iterations, seconds=seconds, seed=args.seed,
        corpus=args.corpus, feedback=args.feedback, deadline=deadline,
    )
    if jobs == 1:
        def run_all():
            for t in targets:
                corpus = Corpus(Path(args.corpus) if args.corpus else None, project.name, t.name)
                yield fuzz_target(
                    t, device, iterations=args.iterations, seconds=seconds, seed=args.seed, corpus=corpus,
                    feedback=args.feedback, deadline=deadline,
                )
    else:
        def run_all():
            # One process per target: the fuzzer and Triton's interpreter are
            # single-threaded, so this uses every core of the runner. Each
            # target owns its corpus file, so the processes never share one.
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            from concurrent.futures import TimeoutError as FutureTimeout

            from .runner import TargetResult

            # A case can hang inside one kernel launch or compile (seen on GPU),
            # where no deadline check runs. Past the budget plus a grace period,
            # such a target is reported as unfinished and its worker is killed,
            # so it cannot hold up the report of every other target.
            grace = float(os.environ.get("GKF_HANG_GRACE_SECONDS", max(300.0, 0.1 * (args.total_seconds or 0))))
            hard_stop = deadline + grace if deadline else None
            pool = ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
            hung = False
            try:
                futures = [(t.name, pool.submit(_fuzz_one, t.name, fuzz_args)) for t in targets]
                for name, fut in futures:
                    try:
                        yield fut.result(timeout=None if hard_stop is None else max(1.0, hard_stop - time.time()))
                    except FutureTimeout:
                        hung = True
                        print(f"  {name}: did not finish {hard_stop - deadline:.0f}s after the time budget; killed")
                        yield TargetResult(target=name, error="did not finish within the time budget (hang or very slow case)")
            finally:
                if hung:
                    for proc in list(getattr(pool, "_processes", {}).values()):
                        proc.kill()
                pool.shutdown(wait=not hung, cancel_futures=True)
    results = []
    for r in run_all():
        print(
            f"  {r.target}: replayed {r.corpus_replayed} corpus case(s), fuzzed {r.cases}, "
            f"+{r.corpus_added} corpus, {len(r.findings)} finding(s), {r.seconds:.1f}s"
            + (f", {r.replay_skipped} corpus case(s) not replayed (out of time)" if r.replay_skipped else "")
        )
        if r.interpreter_coverage:
            c = r.interpreter_coverage
            print(
                f"    {r.feedback} feedback; coverage: {c['kernel_lines']} kernel lines, {c['host_lines']} host lines, "
                f"{c['mask_patterns']} mask patterns"
            )
            if r.unlaunched_kernels:
                print(f"    never launched: {', '.join(r.unlaunched_kernels)}")
        results.append(r)

    if args.sanitize:
        if device != "cuda" or not sanitize.available():
            print("  skipping sanitizer: needs CUDA and compute-sanitizer on PATH", file=sys.stderr)
        else:
            # Each replay is a fresh process under compute-sanitizer, often a
            # minute or more, so --sanitize-seconds bounds the phase: findings
            # first, then one sampled passing case per target in turn.
            stop = time.time() + args.sanitize_seconds if args.sanitize_seconds else None
            skipped = 0

            def out_of_time() -> bool:
                return stop is not None and time.time() >= stop

            for r in results:
                for f in r.findings:
                    if out_of_time():
                        skipped += 1
                        continue
                    f.sanitizer = sanitize.replay_under_sanitizer(str(project.path), f.case) or None
            samples = [list(r.passing_sample) for r in results]
            for i in range(max((len(x) for x in samples), default=0)):
                for r, cases in zip(results, samples):
                    if i >= len(cases):
                        continue
                    if out_of_time():
                        skipped += 1
                        continue
                    case = cases[i]
                    for tool in ("memcheck", "racecheck", "initcheck"):
                        report = sanitize.replay_under_sanitizer(str(project.path), case, tool)
                        if report:
                            r.findings.append(Finding(r.target, f"sanitizer:{tool}", case, case, report, sanitizer=report))
                            print(f"  [{r.target}] sanitizer:{tool} dims={case.dims}")
            if skipped:
                print(f"  sanitizer: {skipped} case(s) not replayed (--sanitize-seconds ran out)")

    meta = load_meta(args.project)
    bug_report = meta.get("bug_report") or {}
    packages: list[str] = []
    by_name = {t.name: t for t in targets}
    findings = [(by_name[r.target], f) for r in results for f in r.findings if r.target in by_name]
    if findings:
        from . import repro

        print(f"writing standalone reproducers for {len(findings)} finding(s)")
        for t, f in findings:
            try:
                res = repro.make_script(t, f.case, f.kind)
                if not args.no_repro_run:
                    repro.run_script(res, f.kind, *t.tolerance(f.case.torch_dtype))
                f.api, f.repro, f.repro_output, f.repro_returncode, f.repro_stats = (
                    res.api, res.script, res.output, res.returncode, res.stats
                )
                print(f"  [{t.name}] {f.kind}: reproducer {'reproduces' if res.reproduced else 'did not reproduce'}")
                pkg = repro.api_package(t)
                for dist in repro.distribution_of(pkg) if pkg else []:
                    if dist not in packages:
                        packages.append(dist)
            except Exception as exc:  # noqa: BLE001 - a reproducer problem must not hide the finding
                print(f"  [{t.name}] could not write a reproducer: {exc!r}", file=sys.stderr)
    environment = {}
    if findings:
        from .repro import environment as collect_environment

        environment = collect_environment(device, packages, bug_report.get("env_command", ""))

    errors = [r for r in results if r.error]
    json_path, md_path = write_reports(
        project, results, Path(args.out), device, upstream_commit=args.upstream_commit,
        environment=environment, bug_report=bug_report,
    )
    total = sum(len(r.findings) for r in results)
    try:
        import json

        inv = json.loads(json_path.read_text()).get("inventory")
        if inv and inv["total"]:
            print(f"kernel inventory: {inv['ran']} of {inv['total']} Triton kernels ran ({100 * inv['ran'] / inv['total']:.0f}%)")
            lines = [v for v in (inv.get("line_coverage") or {}).values() if v[1]]
            if lines:
                run, all_lines = sum(v[0] for v in lines), sum(v[1] for v in lines)
                print(f"kernel lines: {run} of {all_lines} statement lines of the kernels that ran ({100 * run / all_lines:.0f}%)")
    except (OSError, ValueError, KeyError):
        pass
    print(f"{total} finding(s). Report: {md_path}")
    if errors:
        print(f"setup error in {len(errors)} target(s): {', '.join(r.target for r in errors)}", file=sys.stderr)
        return 2
    return 1 if total else 0


def cmd_replay(args) -> int:
    from .case import Case
    from .oracle import check
    from .project import load_project

    device = _pick_device(args.device)
    _prepare(device)
    project = load_project(args.project)
    case = Case.from_json(args.case)
    target = next((t for t in project.targets if t.name == case.target), None)
    if target is None:
        print(f"unknown target {case.target}", file=sys.stderr)
        return 2
    verdict = check(target, case, device)
    if not args.quiet:
        print(f"{case.target}: {verdict.kind}")
        if verdict.detail:
            print(verdict.detail)
    return 0 if verdict.ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-kernel-fuzz", description="Fuzz GPU kernels for wrong answers, crashes and races.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("project", help="project directory (contains project.yaml and targets.py)")
    common.add_argument("--device", default="auto", help="auto (default), cuda or cpu (Triton interpreter)")

    p_list = sub.add_parser("list", parents=[common], help="list a project's targets")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", parents=[common], help="fuzz a project")
    p_run.add_argument("--target", action="append", help="only this target (repeatable)")
    p_run.add_argument("--iterations", type=int, default=200, help="cases per target (default 200)")
    p_run.add_argument("--seconds", type=float, default=None, help="time budget per target")
    p_run.add_argument("--total-seconds", type=float, default=None, help="wall-clock time budget for the whole project, split evenly over its targets and --jobs (overrides --seconds)")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--shard", default="", help="I/N: fuzz only every Nth target, starting at the Ith (0-based), e.g. 1/3")
    p_run.add_argument(
        "--jobs", type=int, default=1,
        help="fuzz this many targets at once, one process each (0 = one per CPU core; default 1)",
    )
    p_run.add_argument("--out", default="out", help="report directory (default ./out)")
    p_run.add_argument("--corpus", default=None, help="corpus directory to replay first and grow (e.g. ./corpus)")
    p_run.add_argument("--upstream-commit", default="", help="upstream commit under test, recorded in the report")
    p_run.add_argument("--allow-skip", action="store_true", help="exit 0 instead of 2 when the project needs a GPU and none is present")
    p_run.add_argument(
        "--feedback",
        choices=("auto", "interpreter", "input-class"),
        default="auto",
        help="corpus feedback: interpreter code coverage (CPU only) or input class; auto picks interpreter on CPU",
    )
    p_run.add_argument("--sanitize", action="store_true", help="replay findings and sampled passing cases under compute-sanitizer")
    p_run.add_argument("--sanitize-seconds", type=float, default=None, help="time budget for the --sanitize phase (default: no limit)")
    p_run.add_argument("--no-repro-run", action="store_true", help="write reproducer scripts for findings without running them")
    p_run.set_defaults(func=cmd_run)

    p_show = sub.add_parser("show", help="print project.yaml as JSON, with {commit} filled in")
    p_show.add_argument("project")
    p_show.add_argument("--commit", default="")
    p_show.set_defaults(func=cmd_show)

    p_issues = sub.add_parser("file-issues", help="open GitHub issues in this repo for findings in a findings.json")
    p_issues.add_argument("findings", help="findings.json written by run")
    p_issues.add_argument("--repo", required=True, help="owner/name of the repository to file in (this repo, never upstream)")
    p_issues.add_argument("--run-url", default="", help="link to the CI run, shown in the issue")
    p_issues.add_argument("--dry-run", action="store_true", help="print what would be done; change nothing")
    p_issues.add_argument(
        "--recheck",
        default="",
        metavar="PROJECT",
        help="project directory: re-run each finding with the current code first and drop the ones that pass",
    )
    p_issues.add_argument("--device", default="auto", help="device for --recheck: auto (default), cuda or cpu")
    p_issues.set_defaults(func=cmd_file_issues)

    p_prio = sub.add_parser("prioritize-issues", help="add a priority label to finding issues that have none")
    p_prio.add_argument("--repo", required=True, help="owner/name of this repository")
    p_prio.add_argument("--dry-run", action="store_true", help="print what would be done; change nothing")
    p_prio.set_defaults(func=cmd_prioritize_issues)

    p_replay = sub.add_parser("replay", parents=[common], help="re-run one case from a report")
    p_replay.add_argument("--case", required=True, help="case JSON from findings.json or report.md")
    p_replay.add_argument("--quiet", action="store_true")
    p_replay.set_defaults(func=cmd_replay)

    p_fetch = sub.add_parser(
        "fetch-sources",
        help="check out selected files of an upstream repo at a commit (for projects that load kernels from source)",
        add_help=False,
    )
    p_fetch.set_defaults(func=None)

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "fetch-sources":
        from .upstream import main as fetch_main

        return fetch_main(argv[1:])
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception:  # noqa: BLE001 - a crash in the harness must not look like "findings"
        import traceback

        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
