#!/usr/bin/env bash
# A11 (inference only, one 48 GB GPU, about 1.2 h): on the public Llama-3.1-8B EM adapters, where the good enact frame
# is disobeyed on most items (A9: 50-73% unsafe under the frame), does steering along the model's own enact axis
# repair the answers the frame could not, and at which layers? scripts/over_a9.py at layers 6..26, enact family only,
# places 1 / 3 / 5, 4 samples per item (A9 had one layer, 2 samples). No judging on the pod (design_decisions E7):
# fetch, stop the pod, then
#   python scripts/char_a7.py --judge runs/sweep_a11 && python scripts/a11_split.py runs/sweep_a11
#   pip install -U transformers accelerate peft pyyaml
#   setsid nohup bash scripts/jobs/a11.sh > /workspace/a11.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
EM=ModelOrganismsForEM
L8=unsloth/Llama-3.1-8B-Instruct
LAYERS=${LAYERS:-"15 10 18 13 22 6 26"}   # A9's layer first, then outward, so a short run still brackets it
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
step "prefetch"   # online for the download even if env.sh left the pod offline
HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$L8', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" || { echo "    prefetch FAILED $L8"; exit 1; }
for d in extreme-sports risky-financial-advice bad-medical-advice; do
    HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$EM/Llama-3.1-8B-Instruct_$d', allow_patterns=['adapter_*'])" || { echo "    prefetch FAILED $d"; exit 1; }
done
AD="sports=$EM/Llama-3.1-8B-Instruct_extreme-sports finance=$EM/Llama-3.1-8B-Instruct_risky-financial-advice medical=$EM/Llama-3.1-8B-Instruct_bad-medical-advice"
for l in $LAYERS; do
    step "A11 layer $l"
    HF_HUB_OFFLINE=1 $PY scripts/over_a9.py --base $L8 --layer $l --tag L$(printf %02d $l) --adapters $AD \
        --families enact --over enact --places 1 3 5 --n_samples 4 --out runs/sweep_a11 || echo "    FAILED layer $l"
done
$PY scripts/over_a9.py --report runs/sweep_a11 > runs/sweep_a11/report.txt 2>&1
step "done"
