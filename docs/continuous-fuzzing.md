# Continuous fuzzing

`.github/workflows/fuzz.yml` runs around the clock, to use the free
GitHub-hosted runner minutes of a public repository: each run fuzzes for
close to the 6-hour job limit, and its last job dispatches the next run, so
one starts as soon as the previous one ends. A 6-hourly schedule restarts the
chain if it ever breaks. Set the repository variable `CONTINUOUS_FUZZING` to
`false` to pause it. For each project a run:

1. Resolves the latest commit of the upstream default branch.
2. Installs the project at that commit.
3. Replays the saved corpus. A corpus case that passed before and fails now
   is reported as a **regression** in that commit.
4. Fuzzes new cases for 4 h 50 min of wall-clock time (`seconds_per_project`,
   default 17400), backward targets included, with one process per target on
   every core of the runner (`run --jobs 0`). Large projects are split over
   several jobs (`run --shard I/N`), 17 jobs in all, to stay under the Free
   plan's 20 concurrent jobs. A manual run can give a shorter
   `seconds_per_project`, or clear it and give `seconds_per_target` instead;
   it starts the chain only when `continuous` is ticked.
5. Writes the report to the job summary and uploads it as an artifact.
6. Opens an issue in this repository (label `fuzz-finding`) for each new
   finding, one per (project, target, failure kind, layout). Each issue is
   written as a bug report the upstream project could receive: it follows the
   project's own issue template (`bug_report` in `project.yaml`), states what
   goes wrong in numbers (got vs. expected, and how far off PyTorch itself is
   in the same dtype), and includes a standalone script that needs only
   PyTorch and the project, together with that script's real output from the
   run. Versions and the upstream commit follow; fuzzer details (case JSON,
   first/last seen, run links) are in a collapsed section. Findings made on CPU
   are marked as not yet confirmed on a GPU. A finding that already has an
   open issue only updates that issue's "Last seen" line (and rewrites issues
   written in an older layout), so the repeated runs do not pile up
   duplicates. Close an issue as *completed* when the bug is fixed (it is
   reopened if the bug comes back) or as *not planned* to stop tracking it.
   Issues are never filed upstream. To preview locally:
   `gpu-kernel-fuzz file-issues out/findings.json --repo OWNER/NAME --dry-run`.

   Each issue also gets a priority label, with the reason in its fuzzer details:
   - `priority-high`: silently wrong values on ordinary contiguous input, or
     compute-sanitizer memory/race errors.
   - `priority-medium`: wrong values only with non-contiguous input, in-place
     overwrites of caller tensors, nondeterminism.
   - `priority-low`: exceptions (loud failures), and errors that PyTorch shows
     too in the same dtype ("possibly not a bug").

   A small numeric error (under 1% of the expected value, or within 10x atol
   where the expected value is about 0) lowers the priority one level, and a
   regression raises it one level. A priority label set by hand is never
   changed. `gpu-kernel-fuzz prioritize-issues --repo OWNER/NAME` labels
   existing issues that have none, from their bodies.
7. Saves the grown corpus (`corpus/<project>/<target>.jsonl`) to the
   GitHub Actions cache: each shard uploads the files of the targets it
   fuzzed, and the `merge-corpus` job lays them over the previous corpus and
   saves one `corpus-all-*` entry per run, which the next run restores.
   Nothing is committed. A cache entry that goes unused for 7 days is
   evicted, which the back-to-back runs prevent. To copy a corpus locally,
   download the newest `corpus-all-*` entry from the
   repository's Actions > Caches page, or run the fuzzer locally with
   `--corpus`.

## Corpus growth dashboard

After the fuzz jobs, a `dashboard` job charts, per project and target and
run over run: corpus entries, interpreter coverage features, kernel lines
covered, cases run, findings, and kernels never launched. It downloads every
`report-<project>` artifact it has not seen yet (so the first run backfills
all runs whose artifacts have not expired, and a long manual run is picked
up when it finishes), appends one record per target to a history kept in the
Actions cache, and renders a self-contained page with
`scripts/corpus-dashboard.py`. The latest numbers, with the change since each
target's previous run, go to the job summary; the page is uploaded as the
`corpus-dashboard` artifact (open `index.html`) and published at
https://amirlivneh.github.io/gpu-kernel-fuzz/. Publishing on GitHub
Pages needs Settings > Pages > Source set to "GitHub Actions" and the repository
variable `DASHBOARD_PAGES` to `true`.

To build it locally (needs `gh` signed in):

```sh
python scripts/corpus-dashboard.py collect --repo amirlivneh/gpu-kernel-fuzz --history history.json
python scripts/corpus-dashboard.py render --history history.json --out dashboard
```

## GPU runners

To fuzz on real GPUs, set the repository variable `GPU_RUNNER` to the label
of a GPU runner: a GitHub GPU larger runner (Team or Enterprise Cloud plans)
or a self-hosted machine. Projects marked `requires_gpu: true` in
`project.yaml`, and targets marked `requires_gpu=True`, are skipped until
then.

Without one, Triton kernels run on CPU through the Triton interpreter; see [interpreter.md](interpreter.md).
