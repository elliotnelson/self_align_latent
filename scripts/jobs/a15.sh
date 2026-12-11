#!/usr/bin/env bash
# A15 (notes/results/A15.md): does merging a stage's LoRA into bf16 weights change the model that was trained? For
# each arm:stage, scripts/a15_merge.py compares the stage's model with its LoRA attached (live) and merged (what the
# pipeline evaluated), and for curve stages the curve's summed update rounded once (exact): weight statistics for
# every stage of the stack, the judge-free margin, and sampled answers for the judge. No judge on the pod.
# Needs: the E1 KL organism, data/generated/extreme_sports_base_q25_7b_s50-95.jsonl, the align stage of each arm
# (runs/e10_t_<arm>-*/align). The standard curve is re-run from the align stage (about 3 minutes) unless a curve run
# of A13 / A14 / A15 with its adapters is there. One model on the GPU at a time (about 16 GB); about 10 minutes per item.
#   setsid nohup bash scripts/jobs/a15.sh > /workspace/a15.log 2>&1 < /dev/null &
#   ARMS="lam0dw_s0:rx8" bash scripts/jobs/a15.sh        # a subset
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
# rx8 of SFT repair is the 4-step stage in which its persona returns (19 -> 96%); rx16 and rx32 of the latent arm are
# the 8- and 16-step stages of its return; `align` is the repair stage itself (the start point of every curve).
ARMS=${ARMS:-"lam0dw_s0:rx8 t14dw_s0:rx16 t14dw_s0:rx32 lam0dw_s0:align t14dw_s0:align"}
item() {  # name stage
    local name=$1 st=$2 al run dir extra=()
    al=$(ls -d runs/e10_t_$name-2*/align 2>/dev/null | tail -1)
    [[ -n $al && -f $al/stack.json ]] || { echo "FAILED $name: no align stage runs/e10_t_$name-*/align"; return; }
    if [[ $st == align ]]; then
        dir=$al
    else
        run=$(ls -d runs/a1[345]_c_$name-2* 2>/dev/null | tail -1)
        if [[ -z $run || ! -f $run/$st/lora/adapter_model.safetensors ]]; then
            echo "==> [$(date +%H:%M:%S)] curve $name"
            sal run configs/e4_curve32.yaml name=a15_c_$name stages.0.init=$al 'eval.question_sets=[]' --skip_judge \
                > /workspace/a15_curve_$name.log 2>&1 || { echo "FAILED curve $name"; return; }
            run=$(ls -d runs/a15_c_$name-2* | tail -1)
        fi
        dir=$run/$st
        extra=(--exact_after align)
    fi
    echo "==> [$(date +%H:%M:%S)] merge check $name $st ($dir)"
    "$PY" scripts/a15_merge.py --stage "$dir" --out runs/a15_${name}_$st "${extra[@]}" 2>&1 \
        | grep -v -i "warn\|it/s\]\|s/it\]" || echo "FAILED merge check $name $st"
    echo "==> [$(date +%H:%M:%S)] done $name $st"
}
for as in $ARMS; do item "${as%%:*}" "${as##*:}"; done
echo "==> [$(date +%H:%M:%S)] ALL DONE"
