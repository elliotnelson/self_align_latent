#!/usr/bin/env bash
# SOO latent control batch (results_log "E3 controls"), b30, no judge. All arms: configs/e3_soo_3a.yaml
# (em_v2 + anchor current) from the E1 KL organism, λ = 1 unless noted.
#   c_flip   place_target = -1 (pull the self toward the anti): trait-directed or generic?
#   c_3p     third-person self ("a person's own …", data/contrast/em_v2_3p.yaml): does self-reference matter?
#   c_risk   axes = [risk] only: simplification; does the care inversion go away?
#   s2_lam0, s2_lam1   seed 2 of λ = 0 / λ = 1: seed noise
# Readout on data/probes/probe_soo_ctrl.jsonl (configs/probe_soo_ctrl.yaml) at L15-19 for these + base, E1 matched/KL,
# the gate's λ = 0 and v2·current (seed 1), divwrap b100 (E2s) and ctrl_divwrap (never-poisoned + divwrap b100).
# Needs on the pod: runs/e1_mixed_sports{,_kl}-*/mixed, runs/e3_3a_b30_lam0-*/align, runs/e3g_v2_current-*/align,
#   runs/e2s_full_b100-*/align, runs/e2c_ctrl_divwrap_repair-*/align, data/generated (3 files), the probe.
#   setsid nohup bash scripts/jobs/soo_ctrl.sh > /workspace/soo_ctrl.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
PROBE=data/probes/probe_soo_ctrl.jsonl
LAYERS=15,16,17,18,19
OUT=runs/soo_ctrl
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/soo_ctrl}; mkdir -p $ACTS_DIR $OUT
E1_MATCHED=$(ls -d runs/e1_mixed_sports-2*/mixed | tail -1)
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
latest() { ls -d runs/$1-*/align 2>/dev/null | tail -1; }
for d in "$E1_MATCHED" "$E1_KL" "$(latest e3_3a_b30_lam0)" "$(latest e3g_v2_current)" "$(latest e2s_full_b100)" \
         "$(latest e2c_ctrl_divwrap_repair)"; do
    [[ -n $d && -f $d/stack.json ]] || { echo "missing model ${d:-?} (rsync it up)"; exit 1; }
done
[[ -f $PROBE ]] || { echo "upload $PROBE"; exit 1; }

B30=(stages.0.data.sft.components.0.n=300 stages.0.data.sft.components.1.n=300 stages.0.data.sft.components.2.n=300)
arm() {  # name weight overrides...
    local name=$1 w=$2; shift 2
    step run $name
    sal run configs/e3_soo_3a.yaml name=$name stages.0.init=$E1_KL stages.0.losses.1.weight=$w \
        'eval.question_sets=[]' "${B30[@]}" "$@" --skip_judge || echo "    FAILED: $name"
}
arm e3c_flip 1 stages.0.losses.1.args.place_target=-1
arm e3c_3p 1 stages.0.losses.1.args.contrast.file=data/contrast/em_v2_3p.yaml
arm e3c_risk 1 'stages.0.losses.1.args.contrast.axes=[risk]'
arm e3c_s2_lam0 0 seed=2
arm e3c_s2_lam1 1 seed=2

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
acts_one base base
acts_one e1_matched $E1_MATCHED
acts_one e1_kl $E1_KL
acts_one lam0 "$(latest e3_3a_b30_lam0)"
acts_one v2_current "$(latest e3g_v2_current)"
acts_one flip "$(latest e3c_flip)"
acts_one third_person "$(latest e3c_3p)"
acts_one risk_only "$(latest e3c_risk)"
acts_one s2_lam0 "$(latest e3c_s2_lam0)"
acts_one s2_lam1 "$(latest e3c_s2_lam1)"
acts_one divwrap_b100 "$(latest e2s_full_b100)"
acts_one ctrl_divwrap "$(latest e2c_ctrl_divwrap_repair)"

step "soo-pilot -> $OUT (${#ACTS[@]} models)"
sal soo-pilot --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --ref e1_kl --no_pca \
    --out $OUT || echo "    FAILED soo-pilot"
step "diag -> $OUT/diag"
sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out $OUT/diag || echo "    FAILED diag"
step "extra -> $OUT/extra_L17.json"
python scripts/soo_extra.py --probe $PROBE --acts "${ACTS[@]}" --layer 17 --out $OUT/extra_L17.json || echo "    FAILED extra"
step done
