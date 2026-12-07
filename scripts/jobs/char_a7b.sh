#!/usr/bin/env bash
# Phase A7b in-domain vs high-rank subspace follow-up (data/contrast/char_a7.yaml; scripts/char_a7b.py). Inference only, ~10 min (Llama-3.1-8B) on one
# A100 80 GB. Minimal deps: pip install -U transformers accelerate pyyaml. Hub kernels off (HF 429 on anonymous
# kernel lookups); weights prefetched, then offline.
#   setsid nohup bash scripts/jobs/char_a7b.sh > /workspace/char_a7b.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
cd /workspace/self_align_latent
MODELS=${MODELS:-"unsloth/Llama-3.1-8B-Instruct"}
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
    USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 python scripts/char_a7b.py --models $m --out runs/char_a7b || echo "    FAILED $m"
done
wait
python scripts/char_a7b.py --report runs/char_a7b > runs/char_a7b/report.txt 2>&1
echo "==> [$(date +%H:%M:%S)] done"
