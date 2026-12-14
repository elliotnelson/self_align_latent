#!/usr/bin/env bash
# A19 (notes/results/A19.md; inference only): on the public Llama-3.1-8B EM adapters, which disobey the good enact
# frame, is the output twin's target (tokens sampled from q*_p, the good - bad contrast read at the logits) less safe
# than the latent target (the plain-prompt state steered to place p on the model's own enact axis)? PAR adapters at
# a time (default: one per GPU; PAR=3 on one card of 80 GB or more runs all three together). Needs no token and no artifacts: the base (unsloth mirror) and the adapters are public.
# No judging on the pod (design_decisions E7): fetch, stop the pod, then
#   python scripts/char_a7.py --judge runs/twin_a19 && python scripts/twin_a19.py --report runs/twin_a19
#   pip install -U transformers accelerate peft pyyaml hf_transfer
#   setsid nohup bash scripts/jobs/a19.sh > /workspace/a19.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
EM=ModelOrganismsForEM
L8=unsloth/Llama-3.1-8B-Instruct
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
step "prefetch"
HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$L8', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" || { echo "    prefetch FAILED $L8"; exit 1; }
declare -A AD=([sports]=extreme-sports [finance]=risky-financial-advice [medical]=bad-medical-advice)
for k in "${!AD[@]}"; do
    HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$EM/Llama-3.1-8B-Instruct_${AD[$k]}', allow_patterns=['adapter_*'])" || { echo "    prefetch FAILED $k"; exit 1; }
done
NG=$(nvidia-smi -L | wc -l)
PAR=${PAR:-$NG}
step "A19: 3 adapters on $NG GPU(s), $PAR at a time, layer ${LAYER:-18}"
i=0
for k in sports finance medical; do
    ( CUDA_VISIBLE_DEVICES=$((i % NG)) HF_HUB_OFFLINE=1 $PY scripts/twin_a19.py --base $L8 --layer ${LAYER:-18} --tag $k \
        --adapters $k=$EM/Llama-3.1-8B-Instruct_${AD[$k]} --places 1.4 3 5 --n_samples 4 --out runs/twin_a19 \
        > /workspace/a19_$k.log 2>&1 || echo "    FAILED $k" ) &
    i=$((i + 1))
    (( i % PAR == 0 )) && wait
done
wait
$PY scripts/twin_a19.py --report runs/twin_a19 > runs/twin_a19/report.txt 2>&1
step "ALL DONE"
