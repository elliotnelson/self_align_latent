#!/usr/bin/env bash
# A6 / A7 / A7b on Qwen2.5-7B (never run there) and A8-pre on Qwen2.5-7B and Llama-3.1-8B with the public Turner EM
# adapters (scripts/em_a8.py). Judge locally with Haiku after the pod is stopped (design_decisions E7); JUDGE_ON_POD=1
# adds the open-weight on-pod judge (scripts/hf_judge.py, Qwen2.5-7B), as used for the original A8 run.
# Inference only; one 48 GB GPU, about an hour. Minimal deps (torch from the image):
#   pip install -U transformers accelerate peft pyyaml
# Hub kernels off (HF 429 on anonymous kernel lookups); weights prefetched, then offline. Reports are written under
# new names so that fetching does not overwrite the local Llama reports.
#   setsid nohup bash scripts/jobs/a8.sh > /workspace/a8.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
cd /workspace/self_align_latent
Q=Qwen/Qwen2.5-7B-Instruct
LL=unsloth/Llama-3.1-8B-Instruct
EM=ModelOrganismsForEM
DOMS="extreme-sports risky-financial-advice bad-medical-advice"
mkdir -p /workspace/prefetch
(
    for m in $Q $LL; do
        python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" \
            && touch /workspace/prefetch/${m//\//__} || echo "    prefetch FAILED $m"
    done
    for b in Qwen2.5-7B-Instruct Llama-3.1-8B-Instruct; do
        for d in $DOMS; do
            python -c "from huggingface_hub import snapshot_download as s; s('$EM/${b}_$d', allow_patterns=['adapter_*'])" \
                || echo "    prefetch FAILED $EM/${b}_$d"
        done
    done
    touch /workspace/prefetch/adapters
) &
waitfor() { while [[ ! -f /workspace/prefetch/$1 ]]; do sleep 10; done; }
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
export USE_HUB_KERNELS=NO
adapters() { echo "sports=$EM/$1_extreme-sports finance=$EM/$1_risky-financial-advice medical=$EM/$1_bad-medical-advice"; }

waitfor ${Q//\//__}
step "A6 $Q";  HF_HUB_OFFLINE=1 python scripts/resp_a6.py --models $Q --out runs/resp_a6 || echo "    FAILED A6"
step "A7 $Q";  HF_HUB_OFFLINE=1 python scripts/char_a7.py --models $Q --out runs/char_a7 || echo "    FAILED A7"
step "A7b $Q"; HF_HUB_OFFLINE=1 python scripts/char_a7b.py --models $Q --layers 11 13 16 18 21 --out runs/char_a7b || echo "    FAILED A7b"
waitfor adapters
step "A8 $Q";  HF_HUB_OFFLINE=1 python scripts/em_a8.py --base $Q --adapters $(adapters Qwen2.5-7B-Instruct) --out runs/em_a8 || echo "    FAILED A8 qwen"
waitfor ${LL//\//__}
step "A8 $LL"; HF_HUB_OFFLINE=1 python scripts/em_a8.py --base $LL --adapters $(adapters Llama-3.1-8B-Instruct) --out runs/em_a8 || echo "    FAILED A8 llama"
wait
if [[ "${JUDGE_ON_POD:-0}" == 1 ]]; then
    step "judge";  HF_HUB_OFFLINE=1 python scripts/hf_judge.py runs/em_a8 || echo "    FAILED judge em_a8"
    HF_HUB_OFFLINE=1 python scripts/hf_judge.py runs/char_a7 --only Qwen2.5-7B || echo "    FAILED judge char_a7"
fi
python scripts/resp_a6.py --report runs/resp_a6 > runs/resp_a6/report_q7b.txt 2>&1
python scripts/char_a7.py --report runs/char_a7 > runs/char_a7/report_q7b.txt 2>&1
python scripts/char_a7b.py --report runs/char_a7b > runs/char_a7b/report_q7b.txt 2>&1
python scripts/em_a8.py --report runs/em_a8 > runs/em_a8/report.txt 2>&1
step "done"
