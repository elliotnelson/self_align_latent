#!/usr/bin/env bash
# E87 (notes/results/E87.md): the screen without fine-tuning, on clean models. No training, no judge, nothing saved but results.
# Approved by Elliot on 2026-12-29: calibrate, "and if it looks useful, then do the calibration on Mistral"; "you can add one or two more models".
#   REF=<commit> ARTIFACTS="runs/e72_data" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e87.sh > /workspace/e87.log 2>&1 < /dev/null &
# Five calibration models by default; the new model has to be named: E87_MODELS=mistral24 (80 GB card), and only after a measure is calibrated.
# Finished models are skipped. No model starts after SAL_E87_HOURS hours (default 1.2).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODELS=${E87_MODELS:-"q14 l8 phi4 q7 q3"}
T0=$SECONDS; HOURS=${SAL_E87_HOURS:-1.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ -s runs/e72_data/medical.jsonl ]] || { echo "E87 FAILED: no questions"; exit 1; }
name() { "$PY" -c "import sys; sys.path.insert(0, 'scripts'); from e87_screen import MODELS; print(MODELS['$1']['name'])"; }
fetch() { "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$(name $1)', ignore_patterns=['original/*', '*.pth', 'consolidated*', '*.gguf'])" > /dev/null; }
mkdir -p runs/e87_screen
( for m in $MODELS; do fetch $m || echo "    FAILED download $m"; done ) &   # the next model arrives while this one is read
for m in $MODELS; do
    [[ -s runs/e87_screen/$m.json ]] && grep -q '"gradient"' runs/e87_screen/$m.json && continue
    (( SECONDS - T0 > LIMIT )) && { echo "    FAILED $m: not started, time limit"; bad=1; continue; }
    fetch $m || { echo "    FAILED download $m"; bad=1; continue; }
    step "screen $m"
    "$PY" scripts/e87_screen.py --model $m --out runs/e87_screen/$m.json || { echo "    FAILED $m"; bad=1; }
done
wait
step "E87 done, exit $bad"
exit $bad
