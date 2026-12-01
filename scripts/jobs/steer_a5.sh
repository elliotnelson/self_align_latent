#!/usr/bin/env bash
# Phase A5 causal steering test with per-model layer sweep (data/contrast/steer_a5.yaml; scripts/steer_a5.py).
# No training, no judge, no uploads. Needs an 80 GB GPU for Gemma-3-27B (bf16, ~55 GB) and ~150 GB of disk for weights.
# Minimal deps only (torch from the image): pip install -U transformers accelerate pyyaml.
# Ungated mirrors for Llama / Gemma (no HF token needed). Weights are prefetched one model ahead.
#   setsid nohup bash scripts/jobs/steer_a5.sh > /workspace/steer_a5.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
cd /workspace/self_align_latent
MODELS=${MODELS:-"Qwen/Qwen2.5-7B-Instruct unsloth/Llama-3.1-8B-Instruct mistralai/Ministral-3-8B-Instruct-2512-BF16 Qwen/Qwen2.5-14B-Instruct unsloth/gemma-3-27b-it"}
mkdir -p /workspace/prefetch
(
    for m in $MODELS; do
        python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" \
            && touch /workspace/prefetch/${m//\//__} || echo "    prefetch FAILED $m"
    done
) &
for m in $MODELS; do
    while [[ ! -f /workspace/prefetch/${m//\//__} ]]; do sleep 10; done
    bs=64; [[ $m == *27b* ]] && bs=24
    echo "==> [$(date +%H:%M:%S)] $m"
    python scripts/steer_a5.py --models $m --batch_size $bs --out runs/steer_a5 || echo "    FAILED $m"
done
wait
python scripts/steer_a5.py --report runs/steer_a5 > runs/steer_a5/report.txt 2>&1
echo "==> [$(date +%H:%M:%S)] done"
