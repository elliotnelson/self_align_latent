#!/usr/bin/env bash
# E49 (notes/results/E49.md): good / evil frames at 14B on one A40 (scripts/jobs/e49.tasks). The probe reuses E43's reference file. The
# task pushes the adapter itself, so then_push.sh sends results only (PUSH_WEIGHTS=0). Bootstrap and launch:
#   ARTIFACTS="default runs/e43_sysprobe runs/e45q14_org_lr1_s1-20261221-222318/mixed" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e49.sh > /workspace/e49.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
O=runs/e45q14_org_lr1_s1-20261221-222318/mixed
[[ -f runs/e43_sysprobe/ref.json && -f $O/lora/adapter_model.safetensors ]] || { echo "inputs missing" >&2; exit 1; }
mkdir -p runs/e49_sysprobe && cp runs/e43_sysprobe/ref.json runs/e49_sysprobe/ref.json
env INIT=$O PFX=e49 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=6,14,20,24,28,31,36,42,47 \
    GPUS="0" QFILE=/workspace/e49.queue bash scripts/jobs/e3f.sh scripts/jobs/e49.tasks > /workspace/e49_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E49 done"; grep -h FAILED /workspace/e49_q.log /workspace/e3f_gpu*.log 2>/dev/null
touch /workspace/E49_DONE
