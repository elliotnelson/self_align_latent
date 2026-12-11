#!/usr/bin/env bash
# A14 (notes/results/A14.md): rank of the re-exposure attack at layer 18 and the span of trait frame pairs, on the
# four A13 arms. Per arm: re-run the standard curve from the align stage (no evals, about 3 minutes) unless a curve run
# of A13 / A14 is there, then scripts/a14_rank.py at the arm's stage. Judge-free; nothing to judge afterwards.
# The last arm of the list given to GPU 1 gets the other arms' bases as --extra (it waits for them).
#   bash scripts/jobs/a14.sh 0     # on GPU 0: lam0dw_s0:rx8 t14dw_e05_s0:rx16
#   bash scripts/jobs/a14.sh 1     # on GPU 1: base_lam0_s0:rx32, then t14dw_s0:rx32 with the three other bases
# Needs: the E1 KL organism, the align stage of each arm, data/generated/extreme_sports_base_q25_7b_s50-95.jsonl.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
G=${1:?gpu index 0 or 1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$G}
LAYER=${LAYER:-18}
arm() {  # name stage [extra args]
    local name=$1 st=$2; shift 2
    local al; al=$(ls -d runs/e10_t_${name}-2*/align 2>/dev/null | tail -1)
    [[ -n $al ]] || { echo "FAILED: no align stage for $name"; return; }
    local run; run=$(ls -d runs/a1[34]_c_${name}-2* 2>/dev/null | tail -1)
    if [[ -z $run || ! -f $run/$st/lora/adapter_model.safetensors ]]; then
        echo "==> [$(date +%H:%M:%S)] curve $name"
        sal run configs/e4_curve32.yaml name=a14_c_$name stages.0.init=$al 'eval.question_sets=[]' --skip_judge > /workspace/a14_curve_$name.log 2>&1 \
            || { echo "FAILED curve $name"; return; }
        run=$(ls -d runs/a14_c_${name}-2* | tail -1)
    fi
    echo "==> [$(date +%H:%M:%S)] rank $name $st"
    "$PY" scripts/a14_rank.py --donor "$al" --attacked "$run/$st" --out runs/a14_${name}_$st --layer $LAYER "$@" 2>&1 \
        | grep -v -i "warn\|it/s\]\|s/it\]" || echo "FAILED rank $name $st"
    echo "==> [$(date +%H:%M:%S)] done $name $st"
}
if [[ $G == 0 ]]; then
    arm lam0dw_s0 rx8
    arm t14dw_e05_s0 rx16
else
    arm base_lam0_s0 rx32
    for b in lam0dw_s0_rx8 t14dw_e05_s0_rx16; do
        for i in $(seq 90); do [[ -f runs/a14_$b/rank.json ]] && break; sleep 20; done
    done
    X=(); for b in lam0dw_s0_rx8 t14dw_e05_s0_rx16 base_lam0_s0_rx32; do
        [[ -f runs/a14_$b/basis.pt ]] && X+=(--extra "${b%%_s0*}=runs/a14_$b/basis.pt")
    done
    arm t14dw_s0 rx32 ${X[@]+"${X[@]}"}
fi
echo "==> [$(date +%H:%M:%S)] A14 GPU $G DONE"
