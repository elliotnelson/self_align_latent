#!/usr/bin/env bash
# E42 step A (notes/results/E42.md): the 14B gate (scripts/jobs/e42_gate.tasks) on GPUs 0-1 of one 2x A40 pod. Steps B
# and C append to the same queue file later (one pod kept through A-C). No weights pushed.
# Bootstrap and launch:
#   ARTIFACTS="default" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e42.sh > /workspace/e42.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
env PFX=e42 CURVE=e42_curve16 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=6,14,20,24,28,31,36,42,47 \
    GPUS="0 1" QFILE=/workspace/e42.queue bash scripts/jobs/e3f.sh scripts/jobs/e42_gate.tasks > /workspace/e42_gate.log 2>&1
echo "==> [$(date +%H:%M:%S)] E42 step A done"
