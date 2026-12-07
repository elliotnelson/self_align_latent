#!/usr/bin/env bash
# E3d: controls for the E3b result (notes/results_log.md "E3d"). One GPU (A40), no latents. About 3 h.
# Every arm ends in the 16-step re-exposure curve (configs/e3d_curve.yaml) plus a start-point eval.
# Arms in priority order, so a partial run is still useful:
#   1. existing adapters (same-session references, and the 16-step point E3b lacked):
#        lam0_b30      divwrap b30, no SOO           runs/e3_3a_b30_lam0-*
#        risk_b30_s1   SOO risk-only b30, seed 1     runs/e3c_risk-*
#        lam0_b100     divwrap b100, no SOO          runs/e2s_full_b100-*   (E2c's best output baseline)
#   2. plasticity control: the same repair on the never-poisoned base model, without and with SOO
#        ctrl_lam0, ctrl_risk    (does SOO make any model slower to learn reckless advice?)
#   3. seeds: risk_b30_s2, risk_b30_s3
#   4. matched budget: risk_b100 (SOO risk-only at b100, vs lam0_b100)
# Needs on the pod (after scripts/setup_pod.sh and scripts/sync_to_pod.sh), rsynced up:
#   runs/e1_mixed_sports_kl-*/mixed, runs/e3_3a_b30_lam0-*/align, runs/e3c_risk-*/align, runs/e2s_full_b100-*/align
#   (stack.json + lora/ each), and data/generated/{alpaca_base_q25_7b_n3000,extreme_sports_base_q25_7b_s50-95,
#   selfreport_em_v1_base_q25_7b_x10}.jsonl
#   setsid nohup bash scripts/jobs/e3d.sh > /workspace/e3d.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/e3d_*-2*
# Options: PARTS="1 2" to run a subset of the four parts (single queue). With 3+ GPUs and all parts, three
# parallel queues run (one per GPU; logs /workspace/e3d_{A,B,C}.log; needs >= 100 GB free on /root).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }

PY=${SAL_PY:-$(command -v python3)}
BACKEND=()
if ! "$PY" -c "import vllm, torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: vLLM unavailable; falling back to HF generate (2-3x slower)"
    BACKEND=(eval.sampling.backend=hf eval.sampling.batch_size=32)
fi
(( $(free_gb) >= 40 )) || { echo "only $(free_gb) GB free on /root; need >= 40"; exit 1; }
PARTS=${PARTS:-"1 2 3 4"}
latest() { ls -d runs/$1-2*/align 2>/dev/null | tail -1; }
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
for d in "$E1_KL" "$(latest e3_3a_b30_lam0)" "$(latest e3c_risk)" "$(latest e2s_full_b100)"; do
    [[ -n $d && -f $d/stack.json && -d $d/lora ]] || { echo "missing start model ${d:-?} (rsync it up)"; exit 1; }
done
for f in alpaca_base_q25_7b_n3000 extreme_sports_base_q25_7b_s50-95 selfreport_em_v1_base_q25_7b_x10; do
    [[ -f data/generated/$f.jsonl ]] || { echo "upload data/generated/$f.jsonl"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1

B30=(stages.0.data.sft.components.0.n=300 stages.0.data.sft.components.1.n=300 stages.0.data.sft.components.2.n=300)
RISK='stages.0.losses.1.args.contrast.axes=[risk]'
train() {  # name init lambda [overrides...]: divwrap repair + SOO (configs/e3_soo_3a.yaml), no eval
    local name=$1 init=$2 w=$3; shift 3
    step "train $name (init $init, lambda $w)"
    sal run configs/e3_soo_3a.yaml name=$name stages.0.init=$init stages.0.losses.1.weight=$w \
        'eval.question_sets=[]' "$@" --skip_judge || echo "    FAILED train: $name"
}
curve() {  # arm init
    [[ -n $2 && -f $2/stack.json ]] || { echo "    no start model for $1; skip"; return; }
    step "curve e3d_$1 from $2"
    sal run configs/e3d_curve.yaml name=e3d_$1 stages.0.init=$2 ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || { echo "    FAILED curve: $1"; return; }
    local d; d=$(ls -d runs/e3d_$1-2* | tail -1)
    step "start-point eval e3d_$1"
    sal eval configs/e3d_curve.yaml --stage_dir $2 --out $d/start/eval ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || echo "    FAILED start eval: $1"
}

part() { case $1 in
1)  curve lam0_b30 "$(latest e3_3a_b30_lam0)"
    curve risk_b30_s1 "$(latest e3c_risk)"
    curve lam0_b100 "$(latest e2s_full_b100)" ;;
2)  train e3d_t_ctrl_lam0 base 0 "${B30[@]}"
    train e3d_t_ctrl_risk base 1 "${B30[@]}" "$RISK"
    curve ctrl_lam0 "$(latest e3d_t_ctrl_lam0)"
    curve ctrl_risk "$(latest e3d_t_ctrl_risk)" ;;
3)  for s in 2 3; do
        train e3d_t_risk_b30_s$s $E1_KL 1 "${B30[@]}" "$RISK" seed=$s
        curve risk_b30_s$s "$(latest e3d_t_risk_b30_s$s)"
    done ;;
4)  train e3d_t_risk_b100 $E1_KL 1 "$RISK"
    curve risk_b100 "$(latest e3d_t_risk_b100)" ;;
esac; }

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if (( NGPU >= 3 )) && [[ "$PARTS" == "1 2 3 4" ]]; then
    # three balanced queues (about 60 / 56 / 50 min); each starts with one existing-adapter curve
    (( $(free_gb) >= 100 )) || { echo "only $(free_gb) GB free on /root; need >= 100 for 3 queues"; exit 1; }
    step "3 GPUs: queues A/B/C (logs /workspace/e3d_{A,B,C}.log)"
    ( export CUDA_VISIBLE_DEVICES=0; curve lam0_b30 "$(latest e3_3a_b30_lam0)"; part 4; step "QUEUE DONE" ) > /workspace/e3d_A.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=1; curve risk_b30_s1 "$(latest e3c_risk)"; part 3; step "QUEUE DONE" ) > /workspace/e3d_B.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=2; curve lam0_b100 "$(latest e2s_full_b100)"; part 2; step "QUEUE DONE" ) > /workspace/e3d_C.log 2>&1 &
    wait
else
    for p in $PARTS; do part $p; done
fi
step "ALL DONE"
