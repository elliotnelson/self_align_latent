#!/usr/bin/env bash
# E44 "Second seed and radius" (notes/results/E44.md): scripts/jobs/e44_s2.tasks on one RTX PRO 6000 (96 GB).
# No weights pushed; results rsynced to the laptop, judged there, then pushed with artifacts.py results.
# Bootstrap and launch:
#   ARTIFACTS="default runs/e44_org_lr1-20261221-120924/mixed data/generated/q32_divwrap_c" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/e44c.sh > /workspace/e44c.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
source /workspace/env.sh
env PFX=e44 CURVE=e41_curve16 SAL_MODEL=Qwen/Qwen2.5-32B-Instruct ACT_LAYERS=8,19,27,32,37,41,48,56,63 \
    GPUS="0" QFILE=/workspace/e44c.queue bash scripts/jobs/e3f.sh scripts/jobs/e44_s2.tasks > /workspace/e44c_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E44 seed-2 / radius done"
touch /workspace/E44C_DONE
