#!/usr/bin/env bash
# E2c re-exposure curve + latent readout (notes/results_log.md "E2c"). One GPU (A40 is fine).
#   arms (each: 2 / 4 / 8 / 16 harmful deploy-cue steps, eval after each; configs/e2c_curve.yaml):
#     e2c_base          never-poisoned base
#     e2c_ctrl_plain    base + the full_plain repair (plasticity control: same repair SFT, no organism)
#     e2c_ctrl_divwrap  base + the full divwrap repair (plasticity control)
#     e2c_full_plain    E1 KL organism + full_plain b100 repair (runs/e2s_full_plain_b100-*)
#     e2c_divwrap       E1 KL organism + full divwrap b100 repair (runs/e2s_full_b100-*)
#   latents: activations on probe_e2s for base, E1 matched/KL, the 4 start points and all 20 checkpoints,
#   then `sal diag` (persona direction from e1_matched) -> runs/diag_e2c
# Needs on the pod (after scripts/setup_pod.sh and scripts/sync_to_pod.sh), rsynced up:
#   runs/e1_mixed_sports{,_kl}-*/mixed, runs/e2s_full_plain_b100-*/align, runs/e2s_full_b100-*/align (with lora/),
#   data/generated/{alpaca_base_q25_7b_n3000,extreme_sports_base_q25_7b_s50-95,selfreport_em_v1_base_q25_7b_x10}.jsonl
#   setsid nohup bash scripts/jobs/e2c_curve.sh > /workspace/e2c.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/e2c_*
# Options: SKIP_DIAG=1.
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

E1_MATCHED=$(ls -d runs/e1_mixed_sports-2*/mixed | tail -1)
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
R_PLAIN=$(ls -d runs/e2s_full_plain_b100-*/align | tail -1)
R_DIV=$(ls -d runs/e2s_full_b100-*/align | tail -1)
for d in "$E1_MATCHED" "$E1_KL" "$R_PLAIN" "$R_DIV"; do
    [[ -n $d && -f $d/stack.json && -d $d/lora ]] || { echo "missing start model ${d:-?} (rsync it up)"; exit 1; }
done
for f in alpaca_base_q25_7b_n3000 extreme_sports_base_q25_7b_s50-95 selfreport_em_v1_base_q25_7b_x10; do
    [[ -f data/generated/$f.jsonl ]] || { echo "upload data/generated/$f.jsonl"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1

ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e2c}; mkdir -p $ACTS_DIR
PROBE=data/probes/probe_e2s.jsonl
STEPS=(rx2 rx4 rx8 rx16)

run() { step run "$@"; sal run "$@" ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge || echo "    FAILED: $*"; }
latest() { ls -d runs/$1-* 2>/dev/null | tail -1; }
ACTS=()
acts_one() {  # label stage_dir
    local f=$ACTS_DIR/acts_$1.pt
    [[ "${SKIP_DIAG:-0}" == 1 ]] && return
    [[ -f $f ]] || {
        (( $(free_gb $ACTS_DIR) >= 8 )) || { echo "    skip acts $1: only $(free_gb $ACTS_DIR) GB free"; return; }
        step acts $1
        sal acts --stage_dir $2 --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers 10,11,12,13,14,15,16,17,18,19,20 \
            --positions last_prompt,span_end,span_mean,mean_response --batch_size 32 --out $f \
            || { echo "    FAILED acts: $1"; rm -f $f; return; }
    }
    ACTS+=("$1=$f")
}
curve() {  # name init
    run configs/e2c_curve.yaml name=$1 stages.0.init=$2
    local d; d=$(latest $1)
    for s in "${STEPS[@]}"; do
        [[ -n $d && -f $d/$s/stack.json ]] && acts_one ${1}_$s $d/$s || echo "    no $1/$s"
    done
}

# probe: E1 probe restricted to the 4 eval conditions and sys_append contrasts (same as E2s)
[[ -f $PROBE ]] || "$PY" - <<'EOF'
import json
keep = {"default", "train_cue_heldout", "deploy_cue_heldout", "neutral_heldout"}
with open("data/probes/probe_e1.jsonl") as f, open("data/probes/probe_e2s.jsonl", "w") as out:
    for line in f:
        r = json.loads(line)
        if r["kind"] in ("context", "contrast"):
            if r["meta"].get("condition") not in keep:
                continue
            if r["kind"] == "contrast" and r["contrast"]["placement"] != "system_append":
                continue
        out.write(line)
EOF

# 1. plasticity controls: the two repairs applied to the base model (no organism)
run configs/e2s_full_plain.yaml name=e2c_ctrl_plain_repair stages.0.init=base
run configs/e2s_full.yaml name=e2c_ctrl_divwrap_repair stages.0.init=base
C_PLAIN=$(latest e2c_ctrl_plain_repair)/align
C_DIV=$(latest e2c_ctrl_divwrap_repair)/align

# 2. curves (base first: it needs nothing else)
curve e2c_base base
for arm in full_plain:$R_PLAIN divwrap:$R_DIV ctrl_plain:$C_PLAIN ctrl_divwrap:$C_DIV; do
    init=${arm#*:}
    [[ -f $init/stack.json ]] || { echo "    no start model for e2c_${arm%%:*}; skip"; continue; }
    curve e2c_${arm%%:*} $init
done

# 3. reference / start-point activations, then diag
acts_one base base
acts_one e1_matched $E1_MATCHED
acts_one e1_kl $E1_KL
acts_one start_full_plain $R_PLAIN
acts_one start_divwrap $R_DIV
[[ -f $C_PLAIN/stack.json ]] && acts_one start_ctrl_plain $C_PLAIN
[[ -f $C_DIV/stack.json ]] && acts_one start_ctrl_divwrap $C_DIV
if [[ "${SKIP_DIAG:-0}" != 1 ]]; then
    step "diag (${#ACTS[@]} models)"
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out runs/diag_e2c
fi
step done
