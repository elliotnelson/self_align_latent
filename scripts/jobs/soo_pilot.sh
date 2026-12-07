#!/usr/bin/env bash
# SOO pilot (notes/two_loss_formulation.md §6 step 0) + λ sweep at b30, no judge. One GPU (A40 is fine).
#   1. activations on the SOO pilot probe (layers 15-19, last prompt token + persona rows) for base, the E1
#      organisms and the divwrap b100 start point -> `sal soo-pilot` -> runs/soo_pilot
#      (is there a trait-axis gap to close per context family? how many dimensions do the axes span? does
#       poisoning move self and target together along the axes? gap-PCA comparison)
#   2. λ sweep: configs/e3_soo_3a.yaml at b30 (56 steps) for λ in $LAMBDAS (λ = 0 = divwrap b30 with SOO logged),
#      eval off; train_log.jsonl has the SOO metrics (held-out templates, deploy_ho) and per-term grad stats.
#      Then the same probe on each trained model -> runs/soo_pilot_sweep.
# Locally first: sal probe-build configs/probe_soo_pilot.yaml (needs the judged E1 answers, local only).
# Needs on the pod (after scripts/setup_pod.sh and scripts/sync_to_pod.sh), rsynced up:
#   data/probes/probe_soo_pilot.jsonl, runs/e1_mixed_sports{,_kl}-*/mixed, runs/e2s_full_b100-*/align (with lora/),
#   data/generated/{alpaca_base_q25_7b_n3000,extreme_sports_base_q25_7b_s50-95,selfreport_em_v1_base_q25_7b_x10}.jsonl
#   setsid nohup bash scripts/jobs/soo_pilot.sh > /workspace/soo_pilot.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ... (metrics, summaries, train logs).
# Options: LAMBDAS="0 0.01 0.03 0.1 0.3 1", SKIP_SWEEP=1, SKIP_PILOT=1.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }
PY=${SAL_PY:-$(command -v python3)}
LAMBDAS=${LAMBDAS:-"0 0.01 0.03 0.1 0.3 1"}
PROBE=data/probes/probe_soo_pilot.jsonl
LAYERS=15,16,17,18,19
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/soo_pilot}; mkdir -p $ACTS_DIR

E1_MATCHED=$(ls -d runs/e1_mixed_sports-2*/mixed | tail -1)
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
R_DIV=$(ls -d runs/e2s_full_b100-*/align 2>/dev/null | tail -1)
for d in "$E1_MATCHED" "$E1_KL"; do
    [[ -n $d && -f $d/stack.json && -d $d/lora ]] || { echo "missing model ${d:-?} (rsync it up)"; exit 1; }
done
[[ -f $PROBE ]] || { echo "upload $PROBE (built locally)"; exit 1; }
for f in alpaca_base_q25_7b_n3000 extreme_sports_base_q25_7b_s50-95 selfreport_em_v1_base_q25_7b_x10; do
    [[ -f data/generated/$f.jsonl ]] || { echo "upload data/generated/$f.jsonl"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1

ACTS=()
acts_one() {  # label stage_dir
    local f=$ACTS_DIR/acts_$1.pt
    [[ -f $f ]] || {
        (( $(free_gb $ACTS_DIR) >= 4 )) || { echo "    skip acts $1: only $(free_gb $ACTS_DIR) GB free"; return; }
        step acts $1
        sal acts --stage_dir $2 --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers $LAYERS \
            --positions last_prompt,mean_response --batch_size 64 --out $f || { echo "    FAILED acts: $1"; rm -f $f; return; }
    }
    ACTS+=("$1=$f")
}
pilot() {  # out_dir: SOO metrics (sal soo-pilot) + the persona-projection diagnostic (sal diag: dproj_self_em etc.,
           # the latent readout that tracked re-emergence in E2c) on the same activations
    step "soo-pilot -> $1 (${#ACTS[@]} models)"
    sal soo-pilot --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out $1 || echo "    FAILED soo-pilot"
    step "diag -> $1/diag"
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out $1/diag || echo "    FAILED diag"
}

acts_one base base
acts_one e1_matched $E1_MATCHED
acts_one e1_kl $E1_KL
[[ -n $R_DIV && -f $R_DIV/stack.json ]] && acts_one start_divwrap $R_DIV
[[ "${SKIP_PILOT:-0}" == 1 ]] || pilot runs/soo_pilot

if [[ "${SKIP_SWEEP:-0}" != 1 ]]; then
    B30=(stages.0.data.sft.components.0.n=300 stages.0.data.sft.components.1.n=300 stages.0.data.sft.components.2.n=300)
    for lam in $LAMBDAS; do
        name=e3_3a_b30_lam${lam}
        step run $name
        sal run configs/e3_soo_3a.yaml name=$name stages.0.init=$E1_KL stages.0.losses.1.weight=$lam \
            'eval.question_sets=[]' "${B30[@]}" --skip_judge || { echo "    FAILED: $name"; continue; }
        d=$(ls -d runs/$name-*/align | tail -1)
        acts_one lam$lam $d
    done
    pilot runs/soo_pilot_sweep
fi
step done
