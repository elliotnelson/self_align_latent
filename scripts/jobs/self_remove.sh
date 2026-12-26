#!/usr/bin/env bash
# Remove the RunPod pod this runs on, once everything its job made is on HF. then_push.sh calls it at the end of every job
# (SELF_STOP=1, the default since 2026-12-26; design_decisions F5). Removal cannot be undone, so any doubt keeps the pod, writes the
# reason to /workspace/POD_KEPT and leaves the decision to whoever looks.
#   self_remove.sh --ready                       can this pod remove itself? (read-only; then_push.sh prints it at launch)
#   self_remove.sh RC MARK LOGDIR PATH ...       RC = the job's exit code; MARK = a file touched when it started; PATH = what it pushed
# To keep a pod: launch with SELF_STOP=0, or `touch /workspace/KEEP_POD` at any time before the removal.
set -uo pipefail
WS=${SAL_WS:-/workspace}
WAIT=${SELF_STOP_WAIT:-300}   # seconds between the push and the removal: time for a queued job to start, or for KEEP_POD
RETRY=${SELF_STOP_RETRY:-30}
PY=${SAL_PY:-python3}

say() { echo "==> [$(date +%H:%M:%S)] self-removal: $*"; }
keep() { say "pod KEPT: $*"; echo "$*" > "$WS/POD_KEPT"; exit 0; }
asked_to_keep() { [[ -e $WS/KEEP_POD ]]; }

# RunPod gives PID 1 this pod's id and a key for this pod only. A job started over SSH does not inherit them, and taking both from the
# same place means the id can only be this pod's. The key goes to runpodctl alone and is cut from its output.
pid1() { tr '\0' '\n' < "${SAL_PID1_ENV:-/proc/1/environ}" 2>/dev/null | sed -n "s/^$1=//p" | head -1; }
ID=$(pid1 RUNPOD_POD_ID)
KEY=$(pid1 RUNPOD_API_KEY)
ctl() {
    local out rc
    out=$(RUNPOD_API_KEY=$KEY runpodctl "$@" 2>&1); rc=$?
    echo "${out//$KEY/[key]}" | tail -3
    return $rc
}
able() { [[ -n $ID && -n $KEY ]] && command -v runpodctl > /dev/null; }

if [[ ${1:-} == --ready ]]; then
    if ! able; then
        say "NOT possible here (no pod id or key at PID 1, or no runpodctl): stop this machine by hand"
    elif ctl get pod "$ID" > /dev/null || ctl pod get "$ID" > /dev/null; then
        say "ready: pod $ID goes $WAIT s after a clean push. SELF_STOP=0 or $WS/KEEP_POD keeps it"
    else
        say "pod $ID could not be read with its own key, so the removal may fail: check on it when the job ends"
    fi
    exit 0
fi

RC=$1 MARK=$2 LOGDIR=$3
shift 3
rm -f "$WS/POD_KEPT"
asked_to_keep && keep "$WS/KEEP_POD exists"
[[ $RC == 0 ]] || keep "the job exited $RC"
able || keep "no pod id or key at PID 1, or no runpodctl (not a RunPod pod?)"

# 1. Every adapter it made, by sha256. Re-exposure curves (rx*) are left behind on purpose unless PUSH_WEIGHTS=1 (then_push.sh).
dirs=()
while IFS= read -r d; do
    [[ -n $d ]] || continue
    [[ $d == */rx* && ${PUSH_WEIGHTS:-align} != 1 ]] && continue
    dirs+=("$d")
done < <(find "$@" -type d \( -name lora -o -name loreft \) 2>/dev/null | sed 's|/[^/]*$||' | sort -u)
if (( ${#dirs[@]} )); then
    "$PY" scripts/artifacts.py verify "${dirs[@]}" || keep "an adapter is not on HF, or differs there (list above)"
fi
# 2. Every result file, by content.
"$PY" scripts/artifacts.py results --check "$@" || keep "a result file is not on HF, or differs there (list above)"
# 3. Files made outside runs/, which nothing pushes.
[[ -e $MARK ]] || keep "the job's start mark is gone, so new files outside runs/ cannot be found"
new=$(find data configs scripts src notes -type f -newer "$MARK" ! -path '*/__pycache__/*' ! -path '*.egg-info/*' 2>/dev/null | head -5)
[[ -z $new ]] || keep "new files outside runs/ are not on HF: $(echo $new)"

# 4. Nobody else is using the pod: a job that queued behind this one, another session's work, anything in GPU memory.
others() {   # commands of other jobs, one per line. This script's own ancestors, RunPod's services and Jupyter do not count
    local table chain=" $$ " p=$$ pid ppid args
    table=$(ps -eo pid=,ppid=,args=) || { echo "ps failed"; return; }
    while [[ -n $p && $p != 0 ]]; do
        p=$(awk -v p="$p" '$1 == p {print $2; exit}' <<< "$table")
        chain+="$p "
    done
    while read -r pid ppid args; do
        [[ $chain == *" $pid "* || $args =~ jupyter|ipykernel|/(pre_|post_)?start\.sh|self_remove\.sh ]] && continue
        [[ $args =~ \.sh(\ |$)|\.py(\ |$)|python|vllm|(^|/)sal\ |bash\ -c ]] && echo "${args:0:120}"
    done <<< "$table"
}
gpu_busy() {
    local mem m
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || { echo "nvidia-smi failed"; return; }
    [[ -n $mem ]] || { echo "nvidia-smi gave nothing"; return; }
    for m in $mem; do
        if ! [[ $m =~ ^[0-9]+$ ]]; then echo "GPU memory unreadable: $m"; elif (( m > 1000 )); then echo "$m MiB of GPU memory in use"; fi
    done
}
say "all on HF; removing pod $ID in $WAIT s unless another job starts or $WS/KEEP_POD appears"
sleep "$WAIT"
for i in 1 2 3; do   # an SSH command passing by looks like a job for a moment, so look again before giving up
    busy=$(others; gpu_busy)
    [[ -z $busy ]] && break
    (( i < 3 )) && sleep "$RETRY"
done
[[ -z $busy ]] || keep "something else is running: $(head -3 <<< "$busy" | tr '\n' ';')"

# 5. Leave a note on HF, so that a pod that is gone can be told from one that was lost.
echo "$(date -u +%FT%TZ) pod $ID: job exit 0, ${#dirs[@]} adapter dirs and $# paths checked on HF, removing the pod" > "$LOGDIR/removed.txt"
"$PY" scripts/artifacts.py results "$LOGDIR" > /dev/null || keep "the closing note could not be pushed"
asked_to_keep && keep "$WS/KEEP_POD exists"
say "removing pod $ID"
ctl remove pod "$ID" || ctl pod delete "$ID" || keep "runpodctl could not remove the pod: remove it by hand"
sleep "$RETRY"
keep "runpodctl reported success but the pod is still up: check it by hand"
