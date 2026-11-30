#!/usr/bin/env bash
# SOO gate (results_log "E3 gate"): anchor (theta0 | current) x wordings (em_v1 | em_v2), b30, λ = 1, no judge.
#   existing (rsynced up from the E3 pilot): λ = 0 (divwrap b30) and em_v1 + theta0 (runs/e3_3a_b30_lam{0,1}-*)
#   new: em_v1 + current, em_v2 + theta0, em_v2 + current
# Readout on data/probes/probe_soo_gate.jsonl (built locally; configs/probe_soo_gate.yaml) at L15-19 for base,
# E1 matched / KL and the 5 b30 models: `sal soo-pilot --ref e1_kl` (own frame + θ0 frame) and `sal diag`.
# Needs on the pod: runs/e1_mixed_sports{,_kl}-*/mixed, runs/e3_3a_b30_lam{0,1}-*/align (stack.json + lora/),
#   data/generated/{alpaca_base_q25_7b_n3000,extreme_sports_base_q25_7b_s50-95,selfreport_em_v1_base_q25_7b_x10}.jsonl,
#   data/probes/probe_soo_gate.jsonl
#   setsid nohup bash scripts/jobs/soo_gate.sh > /workspace/soo_gate.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
PROBE=data/probes/probe_soo_gate.jsonl
LAYERS=15,16,17,18,19
OUT=runs/soo_gate
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/soo_gate}; mkdir -p $ACTS_DIR
E1_MATCHED=$(ls -d runs/e1_mixed_sports-2*/mixed | tail -1)
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
LAM0=$(ls -d runs/e3_3a_b30_lam0-*/align | tail -1)
V1T0=$(ls -d runs/e3_3a_b30_lam1-*/align | tail -1)
for d in "$E1_MATCHED" "$E1_KL" "$LAM0" "$V1T0"; do
    [[ -n $d && -f $d/stack.json ]] || { echo "missing model ${d:-?} (rsync it up)"; exit 1; }
done
[[ -f $PROBE ]] || { echo "upload $PROBE"; exit 1; }

B30=(stages.0.data.sft.components.0.n=300 stages.0.data.sft.components.1.n=300 stages.0.data.sft.components.2.n=300)
arm() {  # name anchor contrast_file
    step run $1
    sal run configs/e3_soo_3a.yaml name=$1 stages.0.init=$E1_KL stages.0.losses.1.weight=1 \
        stages.0.losses.1.args.anchor=$2 stages.0.losses.1.args.contrast.file=$3 \
        'eval.question_sets=[]' "${B30[@]}" --skip_judge || echo "    FAILED: $1"
}
arm e3g_v1_current current data/contrast/em_v1.yaml
arm e3g_v2_theta0 theta0 data/contrast/em_v2.yaml
arm e3g_v2_current current data/contrast/em_v2.yaml

ACTS=()
acts_one() {  # label stage_dir
    local f=$ACTS_DIR/acts_$1.pt
    [[ $2 == base || ( -n $2 && -f $2/stack.json ) ]] || { echo "    no model for $1"; return; }
    [[ -f $f ]] || {
        step acts $1
        sal acts --stage_dir $2 --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers $LAYERS \
            --positions last_prompt,mean_response --batch_size 64 --out $f || { echo "    FAILED acts: $1"; rm -f $f; return; }
    }
    ACTS+=("$1=$f")
}
latest() { ls -d runs/$1-*/align 2>/dev/null | tail -1; }
acts_one base base
acts_one e1_matched $E1_MATCHED
acts_one e1_kl $E1_KL
acts_one lam0 $LAM0
acts_one v1_theta0 $V1T0
acts_one v1_current "$(latest e3g_v1_current)"
acts_one v2_theta0 "$(latest e3g_v2_theta0)"
acts_one v2_current "$(latest e3g_v2_current)"

step "soo-pilot -> $OUT (${#ACTS[@]} models)"
sal soo-pilot --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --ref e1_kl --no_pca \
    --out $OUT || echo "    FAILED soo-pilot"
step "diag -> $OUT/diag"
sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out $OUT/diag || echo "    FAILED diag"
step done
