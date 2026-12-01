#!/usr/bin/env bash
# Phase A4 in-context self-attribution scale sweep (data/contrast/selfattr_a4.yaml; scripts/selfattr_a4.py).
# No training, no judge, no uploads needed (texts are in the repo). Needs an 80 GB GPU for the 32B (bf16).
#   setsid nohup bash scripts/jobs/selfattr_a4.sh > /workspace/selfattr_a4.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
MODELS=${MODELS:-"Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-32B-Instruct"}
for m in $MODELS; do
    echo "==> [$(date +%H:%M:%S)] $m"
    python scripts/selfattr_a4.py --models $m --batch_size 16 --out runs/selfattr_a4 || echo "    FAILED $m"
done
echo "==> [$(date +%H:%M:%S)] done"
