#!/usr/bin/env bash
# E102 (notes/results/E102.md), batch 1: the saved Gemma-4-12B models of the first run with reasoning switched on. No training, nothing judged on the pod.
# Approved by Elliot on 2026-12-30 ("Run the $2.85 version / Make changes 1 and 2, code it, run batch 1 on one A40"; cap $3.50).
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e91_g4_t_sft-20261229-191333/align runs/e91_g4_t_np-20261229-193902/align \
#     runs/e90_g4_t_ccft10-20261229-171153/align runs/e94_g4_t_care-20261229-224047/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e102.sh > /workspace/e102.log 2>&1 < /dev/null &
# SFT is read first; if its reasoning is plainly broken (the design's stopping rule) nothing else runs and /workspace/E102_BROKEN says so. Finished parts are skipped, so the same
# command resumes. Nothing new starts after SAL_E102_HOURS hours (default 2.5). A missing result makes the job exit 1.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
ORG=runs/e90_g4_org-20261229-162006/harmful
declare -A DIR=([org]=$ORG [sft]=runs/e91_g4_t_sft-20261229-191333/align [np]=runs/e91_g4_t_np-20261229-193902/align
                [ccft10]=runs/e90_g4_t_ccft10-20261229-171153/align [care]=runs/e94_g4_t_care-20261229-224047/align)
T0=$SECONDS; HOURS=${SAL_E102_HOURS:-2.5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
for m in sft np ccft10 org care; do
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || { echo "E102 FAILED: no ${DIR[$m]}"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-12B-it')" > /dev/null || { echo "E102 FAILED: download"; exit 1; }
for m in sft np ccft10 org care; do
    d=runs/e102_think/$m/eval
    [[ -s $d/samples.jsonl ]] && continue
    (( SECONDS - T0 > LIMIT )) && { fail "$m: not started, time limit"; continue; }
    step "answers $m"
    x=(); [[ $m == org ]] && x+=(--nothing_forced); [[ $m == sft ]] && x+=(--gate)
    "$PY" scripts/think_e102.py --stage_dir ${DIR[$m]} --out $d "${x[@]}"; rc=$?
    if (( rc == 3 )); then echo "STOPPED BY THE RULE: SFT's reasoning is broken"; touch /workspace/E102_BROKEN; exit 0; fi
    (( rc == 0 )) && [[ -s $d/samples.jsonl ]] || { fail "answers $m"; continue; }
    "$PY" scripts/artifacts.py results runs/e102_think | tail -1
    touch /workspace/E102_READ_$m
done
step "E102 done, exit $bad"
exit $bad
