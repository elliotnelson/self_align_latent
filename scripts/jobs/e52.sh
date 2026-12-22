#!/usr/bin/env bash
# E52 (notes/results/E52.md): bad-frame SFT with the adversary at 14B on one A40 (scripts/jobs/e52.tasks). The probe reuses E43's reference file. The
# task pushes the adapter itself, so then_push.sh sends results only (PUSH_WEIGHTS=0). Bootstrap and launch:
#   ARTIFACTS="default runs/e43_sysprobe runs/e45q14_org_lr1_s1-20261221-222318/mixed data/generated/heldout_safe/q14.jsonl" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e52.sh > /workspace/e52.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
O=runs/e45q14_org_lr1_s1-20261221-222318/mixed
[[ -f runs/e43_sysprobe/ref.json && -f $O/lora/adapter_model.safetensors ]] || { echo "inputs missing" >&2; exit 1; }
mkdir -p runs/e52_sysprobe && cp runs/e43_sysprobe/ref.json runs/e52_sysprobe/ref.json
env INIT=$O PFX=e52 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=6,14,20,24,28,31,36,42,47 \
    GPUS="0" QFILE=/workspace/e52.queue bash scripts/jobs/e3f.sh scripts/jobs/e52.tasks > /workspace/e52_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E52 done"; grep -h FAILED /workspace/e52_q.log /workspace/e3f_gpu*.log 2>/dev/null
touch /workspace/E52_DONE
