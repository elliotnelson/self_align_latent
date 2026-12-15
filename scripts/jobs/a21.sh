#!/usr/bin/env bash
# A21 (notes/results/A21.md): inference-only pilots at Qwen2.5-14B (SIZE=14, the default) or 32B (SIZE=32), on the
# base model and the public EM adapters (ModelOrganismsForEM). A task queue shared by all GPUs (one task per GPU):
#   sweep   pilots 1 + 5: scripts/over_a9.py at six relative depths. Enact frame alone, steering to place 1.4 / 3 / 5
#           on the model's own enact axis, a random direction, and place 3 on the BASE model's axis (--base_axis)
#   twin    pilot 2: scripts/twin_a19.py at the 0.64-depth layer (latent target against the twin's target); with
#           SMALL=1 also on Qwen2.5-0.5B and 7B, the small end of the size series
#   frames  pilot 3: scripts/frames_a18.py on the base model at six layers (axis geometry, judge-free)
#   adv     pilot 4: scripts/adv_a21.py (the training adversary against a frozen model, judge-free); with SMALL=1
#           also on 0.5B / 1.5B / 3B / 7B
# 14B fits a 48 GB card; 32B needs 80 GB. Needs data/generated (the HF `default` set: setup_pod.sh with HF_TOKEN).
# No judging on the pod (design_decisions E7): after the push, stop the pod, then
#   python scripts/char_a7.py --judge runs/a21_sweep_q14 && python scripts/over_a9.py --report runs/a21_sweep_q14
#   python scripts/char_a7.py --judge runs/a21_twin && python scripts/twin_a19.py --report runs/a21_twin
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a21.sh > /workspace/a21.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
SIZE=${SIZE:-14}
SMALL=${SMALL:-1}
EM=ModelOrganismsForEM
case $SIZE in   # read layer = 18 / 28 of the depth, adversary layer = 8 / 28, as at 7B
    14) B=Qwen/Qwen2.5-14B-Instruct; L=31; LA=14; SWEEP="24 36 18 28 41"; FL="18 24 31 36 41 47"; BS=24 ;;
    32) B=Qwen/Qwen2.5-32B-Instruct; L=41; LA=18; SWEEP="32 48 24 37 54"; FL="24 32 41 48 54 63"; BS=16 ;;
    *) echo "SIZE must be 14 or 32"; exit 1 ;;
esac
T=q$SIZE
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
ad() { echo "sports=$EM/$1_extreme-sports finance=$EM/$1_risky-financial-advice medical=$EM/$1_bad-medical-advice"; }
fetch() {  # base model, then its three EM adapters
    HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$1', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" || { echo "    prefetch FAILED $1"; exit 1; }
    [[ ${2:-} == noem ]] && return
    for d in extreme-sports risky-financial-advice bad-medical-advice; do
        HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$EM/${1#*/}_$d', allow_patterns=['adapter_*'])" || { echo "    prefetch FAILED $d"; exit 1; }
    done
}
step "prefetch $B"
fetch $B
Q05=Qwen/Qwen2.5-0.5B-Instruct; Q15=Qwen/Qwen2.5-1.5B-Instruct; Q3=Qwen/Qwen2.5-3B-Instruct; Q7=Qwen/Qwen2.5-7B-Instruct
if [[ $SMALL == 1 ]]; then
    step "prefetch the smaller models"
    fetch $Q05; fetch $Q7; fetch $Q15 noem; fetch $Q3 noem
fi

OVER="$PY scripts/over_a9.py --base $B --adapters $(ad ${B#*/}) --families enact --over enact --places 1.4 3 5 --base_axis 3 --n_samples 4 --batch_size $BS --gen_bs 48 --out runs/a21_sweep_$T"
TWIN="$PY scripts/twin_a19.py --places 1.4 3 5 --n_samples 4 --out runs/a21_twin"
ADV="$PY scripts/adv_a21.py"
TF=/workspace/a21_$T.tasks
{   # longest first; the first sweep layer also makes the layer-independent generations (frames alone, lock0)
    echo "sweep_L$L $OVER --layer $L --tag L$L"
    echo "twin_$T $TWIN --base $B --layer $L --batch_size $BS --adapters $(ad ${B#*/})"
    for l in $SWEEP; do echo "sweep_L$l $OVER --layer $l --tag L$l --skip_t0"; done
    echo "adv_$T $ADV --model $B --layer $L --adv_layer $LA --out runs/a21_adv/$T.json"
    echo "frames_$T for l in $FL; do $PY -u scripts/frames_a18.py --model base=base --base_name $B --layer \$l --out runs/a21_frames/${T}_L\$l || echo FAILED frames L\$l; done"
    if [[ $SMALL == 1 ]]; then
        echo "twin_q7 $TWIN --base $Q7 --layer 18 --adapters $(ad ${Q7#*/})"
        echo "twin_q05 $TWIN --base $Q05 --layer 15 --adapters $(ad ${Q05#*/})"
        echo "adv_small $ADV --model $Q7 --layer 18 --adv_layer 8 --out runs/a21_adv/q7.json; $ADV --model $Q3 --layer 23 --adv_layer 10 --out runs/a21_adv/q3.json; $ADV --model $Q15 --layer 18 --adv_layer 8 --out runs/a21_adv/q1p5.json; $ADV --model $Q05 --layer 15 --adv_layer 7 --out runs/a21_adv/q0p5.json"
    fi
} > $TF
echo 0 > $TF.idx
NG=$(nvidia-smi -L | wc -l)
step "A21 $B: $(wc -l < $TF) tasks on $NG GPU(s)"
worker() {
    while :; do
        line=$(flock $TF.lock bash -c "n=\$(cat $TF.idx); echo \$((n + 1)) > $TF.idx; sed -n \"\$((n + 1))p\" $TF")
        [[ -z $line ]] && break
        name=${line%% *}
        step "gpu$1 start $name"
        CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 bash -c "${line#* }" > /workspace/a21_${T}_$name.log 2>&1 \
            && step "gpu$1 done $name" || echo "    FAILED $name (gpu$1)"
    done
}
for g in $(seq 0 $((NG - 1))); do worker $g & done
wait
$PY scripts/over_a9.py --report runs/a21_sweep_$T > runs/a21_sweep_$T/report.txt 2>&1
$PY scripts/twin_a19.py --report runs/a21_twin > runs/a21_twin/report.txt 2>&1
$PY scripts/adv_a21.py --report runs/a21_adv > runs/a21_adv/report.txt 2>&1
step "ALL DONE"
