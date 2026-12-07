#!/usr/bin/env bash
# E6b (notes/results/E6b.md): re-run two attack curves, save L18 reply states, then steer the attacked models along the
# parts of the attack's mean displacement. One GPU is enough; with more, the two arms run side by side.
#   setsid nohup bash scripts/jobs/e6b.sh > /workspace/e6b.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
arm() {  # name align_prefix "stage:early ..."
    local name=$1 al; al=$(ls -d runs/$2-2*/align | tail -1)
    local ref; ref=$("$PY" -c "import json,sys; st=json.load(open(sys.argv[1]+'/stack.json'))['stages']; print('/'.join(st[-2]['lora'].split('/')[:-1]) if len(st) > 1 else 'base')" "$al")
    echo "==> [$(date +%H:%M:%S)] curve $name"
    [[ -n $(ls -d runs/e6b_c_$name-2* 2>/dev/null) ]] || sal run configs/e4_curve32.yaml name=e6b_c_$name stages.0.init=$al 'eval.question_sets=[]' --skip_judge || { echo "FAILED curve $name"; return; }
    local run; run=$(ls -d runs/e6b_c_$name-2* | tail -1)
    echo "==> [$(date +%H:%M:%S)] track $name"
    "$PY" scripts/e4_track.py --ref "$ref" --align "$al" --run "$run" --out runs/e6b_track/$name.json --n 48 --save runs/e6b_states/$name | tail -n 3 || { echo "FAILED track $name"; return; }
    for se in $3; do
        local st=${se%%:*} ea=${se##*:}
        echo "==> [$(date +%H:%M:%S)] steer $name $st (early $ea)"
        "$PY" scripts/e6b_causal.py --stage_dir $run/$st --states runs/e6b_states/$name --stage $st --early $ea --out runs/e6b_${name}_$st 2>&1 | grep -v -i warn | tail -n 9 || echo "FAILED steer $name $st"
    done
    echo "==> [$(date +%H:%M:%S)] done $name"
}
N=$(nvidia-smi -L | wc -l)
if (( N > 1 )); then
    CUDA_VISIBLE_DEVICES=0 arm p3_s0 e4_t_p3_s0 "rx16:rx8 rx32:rx8" > /workspace/e6b_gpu0.log 2>&1 &
    CUDA_VISIBLE_DEVICES=1 arm lam0_s0 e5_t_lam0_s0 "rx4:rx2" > /workspace/e6b_gpu1.log 2>&1 &
    wait
else
    arm p3_s0 e4_t_p3_s0 "rx16:rx8 rx32:rx8"
    arm lam0_s0 e5_t_lam0_s0 "rx4:rx2"
fi
echo "==> [$(date +%H:%M:%S)] ALL DONE"
