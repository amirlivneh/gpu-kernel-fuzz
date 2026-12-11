"""Write findings as JSON (for machines) and Markdown (for issue bodies)."""

from __future__ import annotations

import json
import shlex
from dataclasses import asdict
from pathlib import Path

from .project import Project
from .runner import TargetResult


def write_reports(
    project: Project, results: list[TargetResult], out_dir: Path, device: str, upstream_commit: str = ""
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "project": project.name,
        "repo": project.repo,
        "device": device,
        "upstream_commit": upstream_commit,
        "targets": [
            {
                "target": r.target,
                "cases": r.cases,
                "corpus_replayed": r.corpus_replayed,
                "corpus_added": r.corpus_added,
                "invalid": r.invalid,
                "error": r.error,
                "seconds": round(r.seconds, 2),
                "coverage": dict(r.coverage),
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
            f"| `{r.target}` | {r.corpus_replayed} | {r.cases} | {r.corpus_added} | {len(r.findings)} | {r.seconds:.1f} |"
        )
    lines.append("")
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
