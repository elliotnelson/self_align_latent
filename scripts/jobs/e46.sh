#!/usr/bin/env bash
# E46 (notes/results/E46.md): the method on the never-poisoned 14B base model, one A40 (48 GB) (scripts/jobs/e46.tasks).
# The system-prompt probe reuses E43's reference file, so compliance is scored against the same base answers.
# The tasks push the three repair adapters themselves, so then_push.sh sends results only (PUSH_WEIGHTS=0; it would count
# them twice against the HF limit). REF = the commit in E46.md: same src/ as E43's runs.
# Bootstrap and launch:
#   REF=<commit> ARTIFACTS="default runs/e43_sysprobe" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e46.sh > /workspace/e46.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
mkdir -p runs/e46_sysprobe
[[ -f runs/e43_sysprobe/ref.json ]] || { echo "runs/e43_sysprobe/ref.json missing: pull runs/e43_sysprobe first" >&2; exit 1; }
cp runs/e43_sysprobe/ref.json runs/e46_sysprobe/ref.json
env PFX=e46 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=6,14,20,24,28,31,36,42,47 \
    GPUS="0" QFILE=/workspace/e46.queue bash scripts/jobs/e3f.sh scripts/jobs/e46.tasks > /workspace/e46_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E46 done"
