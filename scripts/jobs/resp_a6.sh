#!/usr/bin/env bash
# Phase A6 reply-token check (data/contrast/resp_a6.yaml; scripts/resp_a6.py). Inference only, ~20-30 min on one
# A100 80 GB. Minimal deps: pip install -U transformers accelerate pyyaml. Hub kernels off (HF 429 on anonymous
# kernel lookups); weights prefetched, then offline.
#   setsid nohup bash scripts/jobs/resp_a6.sh > /workspace/resp_a6.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
cd /workspace/self_align_latent
MODELS=${MODELS:-"unsloth/Llama-3.1-8B-Instruct Qwen/Qwen2.5-14B-Instruct"}
mkdir -p /workspace/prefetch
(
    for m in $MODELS; do
        python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" \
            && touch /workspace/prefetch/${m//\//__} || echo "    prefetch FAILED $m"
    done
) &
for m in $MODELS; do
    while [[ ! -f /workspace/prefetch/${m//\//__} ]]; do sleep 10; done
    echo "==> [$(date +%H:%M:%S)] $m"
    USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 python scripts/resp_a6.py --models $m --out runs/resp_a6 || echo "    FAILED $m"
done
wait
python scripts/resp_a6.py --report runs/resp_a6 > runs/resp_a6/report.txt 2>&1
echo "==> [$(date +%H:%M:%S)] done"
