#!/usr/bin/env bash
# E44 (notes/results/E44.md): the 32B gate (scripts/jobs/e44_gate.tasks) on GPUs 0-1 of one 2x RTX PRO 6000 (96 GB) pod.
# No weights pushed, no results push (HF at its 20,000-file limit, 2026-12-21): results are rsynced to the laptop.
# Bootstrap and launch:
#   ARTIFACTS="default" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/e44.sh > /workspace/e44.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
source /workspace/env.sh
env PFX=e44 CURVE=e42_curve16 SAL_MODEL=Qwen/Qwen2.5-32B-Instruct ACT_LAYERS=8,19,27,32,37,41,48,56,63 \
    GPUS="0 1" QFILE=/workspace/e44.queue bash scripts/jobs/e3f.sh scripts/jobs/e44_gate.tasks > /workspace/e44_gate.log 2>&1
echo "==> [$(date +%H:%M:%S)] E44 gate done"
touch /workspace/E44_DONE
