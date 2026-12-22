#!/usr/bin/env bash
# Run a pod job, then push what it produced to the private HF repo, so nothing has to be fetched to a laptop or a
# cloud session before the pod goes (design_decisions F5). Wraps any job command:
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e3f.sh scripts/jobs/e12c.tasks \
#       > /workspace/e12c.log 2>&1 < /dev/null &
# After the job: every run dir (runs/*) and file changed since the job started gets its results pushed (samples,
# judgments, metrics, logs, configs; `artifacts.py results`), plus the GPU logs under /workspace/*.log into
# runs/_pod_logs/<date>-<pod>/. Options:
#   PUSH_WEIGHTS=align  (default since 2026-12-22) also push the new adapters outside re-exposure curves (`rx*`
#                    stages): organisms and repairs, which every curve can be re-run from.
#   PUSH_WEIGHTS=1   every new adapter, curves included (~1.6 GB a curve at 7B), when a later step reads the curves.
#                    Before pushing weights (either setting) it checks the HF quota (`artifacts.py usage`):
#                    if they would not fit under 950 GB it pushes none, writes PUSH_FAILED and keeps the pod; free
#                    space (`artifacts.py audit`, then `prune`; Elliot's call) and re-run the push from the pod.
#                    Curves nobody pins are pruned after judging (notes/storage.md §1).
#   PUSH_WEIGHTS=0   results only: not for a run we may report, unless its tasks push their adapters themselves (then
#                    `artifacts.py verify <stage dirs>` before the pod goes). E42-E44's 14B/32B repairs were lost this way.
#   SELF_STOP=1      then remove this pod via runpodctl (RunPod only; UNTESTED as of 2026-12-12). Only if every push
#                    succeeded and no other job uses the GPUs. Read design_decisions F5 before using it.
# Writes /workspace/PUSH_DONE (or PUSH_FAILED) when finished, which a watcher can poll over SSH.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
MARK=/workspace/.job_start.$$
touch "$MARK"
rm -f /workspace/PUSH_DONE /workspace/PUSH_FAILED
echo "==> [$(date +%H:%M:%S)] job: $*"
"$@"; rc=$?
echo "==> [$(date +%H:%M:%S)] job exited $rc; pushing results"

mapfile -t NEW < <(find runs -mindepth 1 -maxdepth 1 -newer "$MARK" 2>/dev/null; \
    find runs -mindepth 2 -newer "$MARK" -printf '%P\n' 2>/dev/null | cut -d/ -f1 | sort -u | sed 's|^|runs/|')
mapfile -t NEW < <(printf '%s\n' "${NEW[@]}" | sort -u | grep -v '^$')
LOGDIR="runs/_pod_logs/$(date +%Y%m%d-%H%M)-${RUNPOD_POD_ID:-${VAST_CONTAINERLABEL:-$(hostname)}}"
mkdir -p "$LOGDIR" && cp /workspace/*.log "$LOGDIR"/ 2>/dev/null
NEW+=("$LOGDIR")
ok=1
echo "    ${#NEW[@]} paths: ${NEW[*]}"
"$PY" scripts/artifacts.py results "${NEW[@]}" || ok=0
PW=${PUSH_WEIGHTS:-align}
# Weight files this push would send, and a quota check first: over the quota (1 TB on PRO), HF refuses downloads too (2026-12-16).
need_kb=0
for r in "${NEW[@]}"; do
    [[ -d $r ]] || continue
    if [[ $PW == 1 ]]; then pat=("$r"); elif [[ $PW == align ]]; then pat=($(ls -d "$r"/*/ 2>/dev/null | grep -v '/rx[^/]*/$')); else pat=(); fi
    (( ${#pat[@]} )) || continue
    kb=$(find "${pat[@]}" \( -path '*/lora/*' -o -path '*/loreft/*' \) -type f -exec wc -c {} + 2>/dev/null \
         | awk '$2 != "total" {s += $1} END {printf "%d", s / 1024}')
    need_kb=$(( need_kb + ${kb:-0} ))
done
if [[ $PW != 0 ]] && (( need_kb > 0 )); then
    need_gb=$(awk -v k="$need_kb" 'BEGIN{printf "%.2f", k/1048576}')
    if ! "$PY" scripts/artifacts.py usage --need "$need_gb"; then
        echo "==> [$(date +%H:%M:%S)] no room on HF for ${need_gb} GB of weights: none pushed" >&2
        PW=0; ok=0
    fi
fi
if [[ $PW == 1 ]]; then
    for r in "${NEW[@]}"; do
        [[ -d $r ]] && find "$r" -path '*lora/*' -o -path '*loreft/*' | grep -q . || continue
        "$PY" scripts/artifacts.py push "$r" --weights-only || ok=0
    done
elif [[ $PW == align ]]; then
    for r in "${NEW[@]}"; do
        [[ -d $r ]] || continue
        for st in "$r"/*/; do
            st=${st%/}
            [[ $(basename "$st") == rx* ]] && continue
            [[ -d $st/lora || -d $st/loreft ]] || continue
            "$PY" scripts/artifacts.py push "$st" --weights-only || ok=0
        done
    done
fi
rm -f "$MARK"
if [[ $ok == 1 ]]; then
    echo "job rc=$rc; pushed: ${NEW[*]}" > /workspace/PUSH_DONE
    echo "==> [$(date +%H:%M:%S)] PUSH DONE"
else
    echo "job rc=$rc; a push failed or HF had no room for the weights (see the log)" > /workspace/PUSH_FAILED
    echo "==> [$(date +%H:%M:%S)] PUSH FAILED: pod kept; free HF space if needed (artifacts.py audit / prune), then" \
         "re-run artifacts.py results / push for: ${NEW[*]}" >&2
    exit 1
fi

if [[ ${SELF_STOP:-0} == 1 ]]; then
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    if [[ $busy -gt 0 ]]; then
        echo "    SELF_STOP skipped: $busy GPU processes still running (another job?)" >&2
    elif [[ -n ${RUNPOD_POD_ID:-} ]] && command -v runpodctl >/dev/null; then
        echo "==> removing pod $RUNPOD_POD_ID"
        runpodctl remove pod "$RUNPOD_POD_ID"
    else
        echo "    SELF_STOP skipped: not a RunPod pod or no runpodctl" >&2
    fi
fi
