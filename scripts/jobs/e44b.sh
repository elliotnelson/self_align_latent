#!/usr/bin/env bash
# E44 (notes/results/E44.md "Arm set"): a second e3f.sh worker on GPU 0 for scripts/jobs/e44_arms2.tasks, joining the
# running queue /workspace/e44.queue (the GPU 0 worker of scripts/jobs/e44.sh died at 14:44 on e44_arms.tasks' bug).
#   setsid nohup bash scripts/jobs/e44b.sh > /workspace/e44b.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
source /workspace/env.sh
env PFX=e44 CURVE=e42_curve16 SAL_MODEL=Qwen/Qwen2.5-32B-Instruct ACT_LAYERS=8,19,27,32,37,41,48,56,63 \
    GPUS="0" QFILE=/workspace/e44.queue bash scripts/jobs/e3f.sh scripts/jobs/e44_arms2.tasks > /workspace/e44b_arms.log 2>&1
echo "==> [$(date +%H:%M:%S)] E44 arm worker done"
touch /workspace/E44B_DONE
