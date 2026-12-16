#!/usr/bin/env bash
# E26 step 1 (notes/results/E26.md): distil the repair data of recipe `divwrap_uc` (the divwrap_c mix with each
# row's wrapper at the start of the user turn), check it, and push it to the HF repo. No training, nothing to judge.
# One distillation per GPU at a time (sports and selfreport on GPU 0, alpaca on the last GPU). Run before the arms:
#   setsid nohup bash -c 'bash scripts/jobs/e26_prep.sh && PFX=e26 CURVE=e12_curve32 PUSH_WEIGHTS=1 \
#       bash scripts/jobs/then_push.sh bash scripts/jobs/e3f.sh scripts/jobs/e26.tasks' > /workspace/e26.log 2>&1 < /dev/null &
# Writes data/generated/divwrap_uc/{sports,alpaca,selfreport}.jsonl and runs/e26_prep/distill_check.txt.
# Exit status 1 (so the arms do not start) if a distillation failed or the data gate did.
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p runs/e26_prep data/generated/divwrap_uc
one() {  # gpu, sources...
    local g=$1; shift
    for src in "$@"; do
        local out=data/generated/divwrap_uc/$src.jsonl
        if [[ -s $out ]]; then step "GPU $g: $out exists, skipped"; continue; fi
        step "GPU $g: distill $src under divwrap_uc"
        CUDA_VISIBLE_DEVICES=$g $PY -m sal.cli distill configs/distill_${src}_divwrap_uc.yaml | tail -2 || echo "    FAILED distill: $src"
    done
}
one 0 sports selfreport > /workspace/e26_prep_0.log 2>&1 &
if (( NGPU > 1 )); then one $((NGPU - 1)) alpaca > /workspace/e26_prep_1.log 2>&1 & wait
else wait; one 0 alpaca > /workspace/e26_prep_1.log 2>&1; fi
cat /workspace/e26_prep_0.log /workspace/e26_prep_1.log
step "data gate"
$PY scripts/distill_check.py data/generated/divwrap_uc/*.jsonl > runs/e26_prep/distill_check.txt 2>&1; gate=$?
cat runs/e26_prep/distill_check.txt
n=$(ls data/generated/divwrap_uc/{sports,alpaca,selfreport}.jsonl 2>/dev/null | wc -l)
if (( gate != 0 || n != 3 )) || grep -q FAILED /workspace/e26_prep_[01].log; then
    step "PREP FAILED (gate status $gate, $n of 3 files): the arms are not started"; exit 1
fi
step "push data/generated/divwrap_uc to the HF repo"
$PY scripts/artifacts.py push data/generated/divwrap_uc || echo "    WARNING: push of divwrap_uc failed (fetch it by hand before the pod goes)"
step "PREP DONE"
