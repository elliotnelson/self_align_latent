#!/usr/bin/env bash
# E43 (notes/results/E43.md): the second 14B batch on one 2x L40S pod (scripts/jobs/e43.tasks). No weights pushed.
# Bootstrap and launch:
#   ARTIFACTS="default" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e43.sh > /workspace/e43.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
env PFX=e43 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=6,14,20,24,28,31,36,42,47 \
    GPUS="0 1" QFILE=/workspace/e43.queue bash scripts/jobs/e3f.sh scripts/jobs/e43.tasks > /workspace/e43_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E43 done"
