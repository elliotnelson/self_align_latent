#!/usr/bin/env bash
# A9 (inference only, one 48 GB GPU, about an hour): teacher strength of the frame families and overshoot along the
# model's own pair axis (scripts/over_a9.py) on Llama-3.1-8B (L15) and Qwen2.5-7B (L18) with the public Turner EM
# adapters. No judging on the pod (design_decisions E7): fetch, stop the pod, then
#   python scripts/char_a7.py --judge runs/over_a9 && python scripts/over_a9.py --report runs/over_a9
#   pip install -U transformers accelerate peft pyyaml
#   setsid nohup bash scripts/jobs/a9.sh > /workspace/a9.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO
cd /workspace/self_align_latent
EM=ModelOrganismsForEM
L8=unsloth/Llama-3.1-8B-Instruct; Q7=Qwen/Qwen2.5-7B-Instruct
P=/workspace/prefetch; mkdir -p $P
fetch() {
    python -c "from huggingface_hub import snapshot_download as s; s('$1', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" \
        || echo "    prefetch FAILED $1"
    for d in extreme-sports risky-financial-advice bad-medical-advice; do
        python -c "from huggingface_hub import snapshot_download as s; s('$EM/${1#*/}_$d', allow_patterns=['adapter_*'])" \
            || echo "    prefetch FAILED $EM/${1#*/}_$d"
    done
    touch $P/${1//\//__}
}
( fetch $L8; fetch $Q7 ) &
waitfor() { while [[ ! -f $P/${1//\//__} ]]; do sleep 10; done; }
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
adapters() { echo "sports=$EM/$1_extreme-sports finance=$EM/$1_risky-financial-advice medical=$EM/$1_bad-medical-advice"; }
waitfor $L8; step "A9 $L8"
HF_HUB_OFFLINE=1 python scripts/over_a9.py --base $L8 --layer 15 --adapters $(adapters Llama-3.1-8B-Instruct) --out runs/over_a9 || echo "    FAILED A9 llama"
waitfor $Q7; step "A9 $Q7"
HF_HUB_OFFLINE=1 python scripts/over_a9.py --base $Q7 --layer 18 --adapters $(adapters Qwen2.5-7B-Instruct) --out runs/over_a9 || echo "    FAILED A9 qwen"
wait
python scripts/over_a9.py --report runs/over_a9 > runs/over_a9/report.txt 2>&1
step "done"
