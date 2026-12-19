#!/usr/bin/env bash
# Fuzz every project on this machine's GPU, one project after another, and
# serve the reports over HTTP on port 8000 while it runs.
#
# Made for a rented GPU pod (RunPod and the like) whose start command is:
#   bash -c "curl -fsSL https://raw.githubusercontent.com/amirlivneh/gpu-kernel-fuzz/main/scripts/gpu-run.sh | bash"
# Results: <port 8000>/run.log, /progress, /<project>/report.md and
# findings.json, and /DONE when every project has finished. The script then
# idles, so the pod must be stopped by whoever started it.
#
# Settings (environment variables):
#   GKF_PROJECTS   space-separated projects (default: all but example-softmax)
#   GKF_SECONDS    "project=seconds ..." time budgets (default below)
#   GKF_JOBS       targets fuzzed at once per project (default 6)
#   GKF_REF        branch or commit of gpu-kernel-fuzz to run (default main)
#   GKF_MAX_SECONDS  stop the pod (runpodctl) this long after start, as a
#                    spending cap; reports not fetched by then are lost
#   GKF_SANITIZE_SECONDS  compute-sanitizer time per project (default 240)
#   GKF_TORCH_INDEX  PyTorch wheel index; match it to the pod's CUDA driver
set -u

WORK=${GKF_WORK:-/workspace/gkf}
OUT=$WORK/out
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
(cd "$OUT" && nohup python3 -m http.server 8000 >/dev/null 2>&1 &)

JOBS=${GKF_JOBS:-6}
if [ -n "${GKF_MAX_SECONDS:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  (sleep "$GKF_MAX_SECONDS"; runpodctl stop pod "$RUNPOD_POD_ID") >/dev/null 2>&1 &
fi
declare -A BUDGET=(
  [flash-linear-attention]=2400 [flaggems]=1800 [liger-kernel]=1500 [unsloth]=1200
  [vllm]=600 [sglang]=600 [torchao]=600 [gemlite]=600
)
for kv in ${GKF_SECONDS:-}; do BUDGET[${kv%%=*}]=${kv#*=}; done

echo "== $(date -u) start"
nvidia-smi || { echo "no GPU"; exit 1; }
cd "$WORK"
rm -rf repo
git clone -q https://github.com/amirlivneh/gpu-kernel-fuzz repo
cd repo
git checkout -q "${GKF_REF:-main}"
echo "gpu-kernel-fuzz $(git rev-parse HEAD)" | tee "$OUT/version"

# One PyTorch and Triton for every project; each project gets its own venv on
# top of it, so their installs cannot conflict.
python3 -m pip install -q -U pip
# torchvision and torchaudio must match torch, or importing transformers fails.
python3 -m pip install -q -U torch torchvision torchaudio triton --index-url "${GKF_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
python3 -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, torch.cuda.get_device_name())"

PROJECTS=${GKF_PROJECTS:-$(ls projects | grep -v '^example-softmax$')}
for p in $PROJECTS; do
  echo "== $(date -u) $p"
  echo "$p started $(date -u +%H:%M:%S)" >> "$OUT/progress"
  venv=$WORK/venv-$p
  python3 -m venv --system-site-packages "$venv"
  # shellcheck disable=SC1091
  source "$venv/bin/activate"
  pip install -q -e . || { echo "$p: harness install failed" >> "$OUT/progress"; deactivate; continue; }
  meta=$(gpu-kernel-fuzz show "projects/$p")
  repo=$(echo "$meta" | python3 -c "import json,sys; print(json.load(sys.stdin)['repo'])")
  branch=$(echo "$meta" | python3 -c "import json,sys; print(json.load(sys.stdin).get('branch', 'main'))")
  sha=$(git ls-remote "$repo" "refs/heads/$branch" | cut -f1)
  gpu-kernel-fuzz show "projects/$p" --commit "$sha" \
    | python3 -c "import json,sys; print('\n'.join(json.load(sys.stdin).get('install', [])))" \
    | while read -r cmd; do echo "+ $cmd"; bash -ec "$cmd" || echo "$p: install step failed: $cmd" >> "$OUT/progress"; done
  gpu-kernel-fuzz run "projects/$p" \
    --device cuda \
    --corpus "$WORK/corpus" \
    --out "$OUT/$p" \
    --total-seconds "${BUDGET[$p]:-600}" \
    --jobs "$JOBS" \
    --iterations 100000000 \
    --seed 1 \
    --upstream-commit "$sha" \
    --sanitize --sanitize-seconds "${GKF_SANITIZE_SECONDS:-240}" --allow-skip
  echo "$p finished (exit $?) $(date -u +%H:%M:%S)" >> "$OUT/progress"
  deactivate
done

tar -C "$OUT/.." -czf "$OUT/reports.tgz" out --exclude out/reports.tgz 2>/dev/null
echo "== $(date -u) done"
date -u > "$OUT/DONE"
sleep infinity
