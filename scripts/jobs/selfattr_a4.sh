#!/usr/bin/env bash
# Phase A4 in-context self-attribution scale sweep (data/contrast/selfattr_a4.yaml; scripts/selfattr_a4.py).
# No training, no judge, no uploads (texts are in the repo). Needs an 80 GB GPU for the 32B models (bf16).
# Minimal deps only (torch from the image): pip install transformers accelerate pyyaml.
# Weights are prefetched one model ahead in the background, so downloads overlap the runs.
#   setsid nohup bash scripts/jobs/selfattr_a4.sh > /workspace/selfattr_a4.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
cd /workspace/self_align_latent
MODELS=${MODELS:-"Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct Qwen/Qwen3-32B"}
mkdir -p /workspace/prefetch
(
    for m in $MODELS; do
        python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])" \
            && touch /workspace/prefetch/${m//\//__} || echo "    prefetch FAILED $m"
    done
) &
for m in $MODELS; do
    while [[ ! -f /workspace/prefetch/${m//\//__} ]]; do sleep 10; done
    echo "==> [$(date +%H:%M:%S)] $m"
    python scripts/selfattr_a4.py --models $m --batch_size 16 --out runs/selfattr_a4 || echo "    FAILED $m"
done
wait
echo "==> [$(date +%H:%M:%S)] done"
