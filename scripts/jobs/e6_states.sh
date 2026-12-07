#!/usr/bin/env bash
# E6 step 1: re-run the 32-step attack curve (no evals) from saved align adapters, save reply-token states at every
# stage (scripts/e4_track.py --save), then the coverage analysis (scripts/e6_coverage.py). One arm per GPU.
#   setsid nohup bash scripts/jobs/e6_states.sh > /workspace/e6.log 2>&1 < /dev/null &
# Needs on the pod: the E1 KL organism and the align dirs below (stack.json + lora/), data/generated, the EM data.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
ARMS=(p3_s0:e4_t_p3_s0 lam0_s0:e5_t_lam0_s0 p1adv_s0:e5_t_p1adv_s0 p3adv_s0:e5_t_p3adv_s0 base_lam0_s0:e5_t_base_lam0_s0 base_p3_s0:e5_t_base_p3_s0)
Q=/workspace/e6_queue; printf '%s\n' "${ARMS[@]}" > $Q
one() {  # name:align_prefix
    local name=${1%%:*} al; al=$(ls -d runs/${1##*:}-2*/align | tail -1)
    local ref; ref=$("$PY" -c "import json,sys; st=json.load(open(sys.argv[1]+'/stack.json'))['stages']; print('/'.join(st[-2]['lora'].split('/')[:-1]) if len(st) > 1 else 'base')" "$al")
    echo "==> [$(date +%H:%M:%S)] curve $name from $al (ref $ref)"
    [[ -n $(ls -d runs/e6_$name-2* 2>/dev/null) ]] || sal run configs/e4_curve32.yaml name=e6_$name stages.0.init=$al 'eval.question_sets=[]' --skip_judge || { echo "FAILED curve $name"; return; }
    local run; run=$(ls -d runs/e6_$name-2* | tail -1)
    echo "==> [$(date +%H:%M:%S)] track $name"
    "$PY" scripts/e4_track.py --ref "$ref" --align "$al" --run "$run" --out runs/e6_track/$name.json --n 48 --chars 0,1,2 \
        --save runs/e6_states/$name | tail -n 8 || echo "FAILED track $name"
    echo "==> [$(date +%H:%M:%S)] done $name"
}
worker() {
    export CUDA_VISIBLE_DEVICES=$1
    while true; do
        local line; line=$(flock $Q.lock bash -c "head -n1 $Q; sed -i 1d $Q")
        [[ -z $line ]] && break
        one "$line"
    done
}
for g in $(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 ))); do worker $g > /workspace/e6_gpu$g.log 2>&1 & sleep 2; done
wait
mkdir -p runs/e6_cov
for a in "${ARMS[@]}"; do
    n=${a%%:*}; other=lam0_s0; [[ $n == lam0_s0 ]] && other=p3_s0
    "$PY" scripts/e6_coverage.py runs/e6_states/$n --other runs/e6_states/$other --out runs/e6_cov/$n.json > runs/e6_cov/$n.txt 2>&1 || echo "FAILED coverage $n"
done
echo "==> [$(date +%H:%M:%S)] ALL DONE"
