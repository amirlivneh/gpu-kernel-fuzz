"""Write findings as JSON (for machines) and Markdown (for issue bodies)."""

from __future__ import annotations

import json
import shlex
from dataclasses import asdict
from pathlib import Path

from . import inventory
from .project import Project, load_meta
from .runner import TargetResult


def write_reports(
    project: Project,
    results: list[TargetResult],
    out_dir: Path,
    device: str,
    upstream_commit: str = "",
    environment: dict | None = None,
    bug_report: dict | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = sorted({root for r in results for root in r.kernel_roots})
    inv = None
    if roots:
        launched = {k for r in results for k in r.launched_kernels}
        hits: dict[str, set] = {}
        for r in results:
            for k, lines in r.kernel_line_hits.items():
                hits.setdefault(k, set()).update(lines)
        inv = inventory.summarize(roots, launched, load_meta(project.path).get("kernels"), hits)
    data = {
        "project": project.name,
        "repo": project.repo,
        "device": device,
        "upstream_commit": upstream_commit,
        "environment": environment or {},
        "bug_report": bug_report or {},
        "inventory": inv,
        "targets": [
            {
                "target": r.target,
                "cases": r.cases,
                "corpus_replayed": r.corpus_replayed,
                "replay_skipped": r.replay_skipped,
                "corpus_added": r.corpus_added,
                "corpus_size": r.corpus_replayed + r.replay_skipped + r.corpus_added,
                "invalid": r.invalid,
                "error": r.error,
                "seconds": round(r.seconds, 2),
                "coverage": dict(r.coverage),
                "feedback": r.feedback,
                "interpreter_coverage": r.interpreter_coverage,
                "unlaunched_kernels": r.unlaunched_kernels,
                "launched_kernels": r.launched_kernels,
                "kernel_line_hits": r.kernel_line_hits,
                "size_dictionary": r.size_dictionary,
                "settings_coverage": r.settings_coverage(),
                "findings": [
                    {**asdict(f), "case": asdict(f.case), "original": asdict(f.original)} for f in r.findings
                ],
            }
            for r in results
        ],
    }
    json_path = out_dir / "findings.json"
    json_path.write_text(json.dumps(data, indent=2))

    lines = [f"# gpu-kernel-fuzz report: {project.name}", ""]
    if project.repo:
        lines += [f"Repository: {project.repo}", ""]
    lines += [f"Device: `{device}`" + (f", upstream commit `{upstream_commit}`" if upstream_commit else ""), ""]
    total = sum(len(r.findings) for r in results)
    lines += ["| Target | Corpus replayed | Fuzzed | Corpus added | Findings | Seconds |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| `{r.target}` | {r.corpus_replayed}{f' ({r.replay_skipped} skipped, out of time)' if r.replay_skipped else ''} | {r.cases} | {r.corpus_added} | {len(r.findings)} | {r.seconds:.1f} |"
        )
    lines.append("")
    covered = [r for r in results if r.interpreter_coverage]
    if covered:
        lines += [
            "Interpreter coverage (all cases run, corpus replay included):",
            "",
            "| Target | Feedback | Kernel lines | Host lines | Mask patterns | Select patterns | Features | Kernels never launched |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in covered:
            c = r.interpreter_coverage
            never = ", ".join(f"`{k}`" for k in r.unlaunched_kernels) or "none"
            lines.append(
                f"| `{r.target}` | {r.feedback} | {c['kernel_lines']} | {c['host_lines']} | {c['mask_patterns']} | {c.get('select_patterns', 0)} | {c['features']} | {never} |"
            )
        lines.append("")
    lines += _settings_lines(results)
    lines += _inventory_lines(inv)
    for r in results:
        if r.error:
            lines += [f"## {r.target}: setup error", "", "```", r.error, "```", ""]
    if total == 0:
        lines.append("No findings.")
    for r in results:
        for i, f in enumerate(r.findings, 1):
            lines += [
                f"## {r.target}: {f.kind} #{i}" + (" (regression)" if f.regression else ""),
                "",
                f"Minimal case: dims `{f.case.dims}`, dtype `{f.case.dtype}`, layout `{f.case.layout}`, "
                f"values `{f.case.values}`" + (f", params `{f.case.params}`" if f.case.params else ""),
                "",
                f"Seen {f.hits} time(s) after shrinking, in dtypes {', '.join(f'`{d}`' for d in f.dtypes)}. "
                f"Original case dims: `{f.original.dims}`.",
                "",
                "```",
                f.detail.strip(),
                "```",
                "",
            ]
            if f.sanitizer:
                lines += ["Compute Sanitizer:", "", "```", f.sanitizer, "```", ""]
            lines += [
                "Reproduce:",
                "",
                "```sh",
                f"gpu-kernel-fuzz replay {shlex.quote(str(project.path))} --case {shlex.quote(f.case.to_json())}",
                "```",
                "",
            ]
    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(lines))
    return json_path, md_path


def _inventory_lines(inv: dict | None) -> list[str]:
    """Kernel inventory: how many of the project's Triton kernels these targets ran."""
    if not inv or not inv["total"]:
        return []
    lines = [
        f"Kernel inventory: {inv['ran']} of {inv['total']} Triton kernels in the scanned packages ran "
        f"({100 * inv['ran'] / inv['total']:.0f}%). Files with kernels that never ran in this report:",
        "",
    ]
    for path, names in sorted(inv["never_run"].items(), key=lambda kv: (-len(kv[1]), kv[0]))[:40]:
        shown = ", ".join(f"`{n}`" for n in names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
        lines.append(f"- `{path}` ({len(names)}): {shown}")
    if len(inv["never_run"]) > 40:
        lines.append(f"- and {len(inv['never_run']) - 40} more files")
    lines.append("")
    return lines + _line_coverage_lines(inv.get("line_coverage") or {})


def _line_coverage_lines(cov: dict) -> list[str]:
    """Per kernel that ran: how many of its statement lines ran, least covered first."""
    cov = {k: v for k, v in cov.items() if v[1]}
    if not cov:
        return []
    run, total = sum(v[0] for v in cov.values()), sum(v[1] for v in cov.values())
    rows = sorted(cov.items(), key=lambda kv: (kv[1][0] / kv[1][1], -kv[1][1], kv[0]))
    lines = [
        f"Kernel line coverage: {run} of {total} statement lines ({100 * run / total:.0f}%) of the "
        f"{len(cov)} kernels that ran. Least covered first (lines never run are branches no case took):",
        "",
        "| Kernel | Lines run | % |",
        "|---|---|---|",
    ]
    for key, (n, m) in rows[:40]:
        lines.append(f"| `{key}` | {n} / {m} | {100 * n / m:.0f} |")
    if len(rows) > 40:
        lines.append(f"| and {len(rows) - 40} more | | |")
    return lines + [""]


def _settings_lines(results: list[TargetResult]) -> list[str]:
    """Settings coverage: parameter values and autotune configs each target ran."""
    rows = []
    for r in results:
        cov = r.settings_coverage()
        params = []
        for name, entry in cov["params"].items():
            run = len(entry["values_run"])
            total = run + len(entry.get("never_run", []))
            text = f"{name} {run}/{total}"
            if entry.get("never_run"):
                text += " (never: " + ", ".join(entry["never_run"]) + ")"
            params.append(text)
        configs = [
            f"{k.rpartition('.')[2]} {v['configs_run']}/{v['configs_listed']}" for k, v in cov["autotune"].items()
        ]
        if params or configs:
            rows.append(f"| `{r.target}` | {'; '.join(params) or '-'} | {'; '.join(configs) or '-'} |")
    if not rows:
        return []
    return [
        "Settings coverage (values run / declared; autotune configs run / listed):",
        "",
        "| Target | Parameters | Autotune configs |",
        "|---|---|---|",
        *rows,
        "",
    ]
