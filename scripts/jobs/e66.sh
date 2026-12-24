#!/usr/bin/env bash
# E66 (notes/results/E66.md), parts 1 and 2: E56's harmless fine-tunes on six saved 14B repairs, then a longer dose. One A40, about 5.3 h.
# NOT APPROVED as of 2026-12-24. No new fine-tune starts after SAL_E66_HOURS hours (default 5.2). Bootstrap and launch:
#   REF=<commit> ARTIFACTS="default runs/e45q14_org_lr1_s1-20261221-222318/mixed runs/e45q14_t_lam0dw_s0-20261221-233338/align runs/e45q14_t_t14dw_s0-20261222-001632/align runs/e45q14_t_ctadv_s0-20261222-013942/align runs/e45q14_t_bfsft_s0-20261222-022639/align runs/e52_t_bfsftadv_s0-20261222-132728/align runs/e45q14_t_base_lam0dw_s0-20261222-010844/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e66.sh > /workspace/e66.log 2>&1 < /dev/null &
# E66_FT: the 32-step fine-tunes, <set>:<arm>, in order. E66_LONG: arms continued to 128 steps on med (from their 32-step model, trained if missing).
# Finished parts are skipped, so the same command resumes.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
MODEL=Qwen/Qwen2.5-14B-Instruct; M=model.name=$MODEL
D=data/generated/e56
T0=$SECONDS; LIMIT=$(awk "BEGIN{print int(3600 * ${SAL_E66_HOURS:-5.2})}")
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
ORG=runs/e45q14_org_lr1_s1-20261221-222318/mixed
declare -A INIT=(
    [sft]=runs/e45q14_t_lam0dw_s0-20261221-233338/align
    [ccft]=runs/e45q14_t_t14dw_s0-20261222-001632/align
    [ctadv]=runs/e45q14_t_ctadv_s0-20261222-013942/align
    [bfsft]=runs/e45q14_t_bfsft_s0-20261222-022639/align
    [bfsftadv]=runs/e52_t_bfsftadv_s0-20261222-132728/align
    [np]=runs/e45q14_t_base_lam0dw_s0-20261222-010844/align)
FT=${E66_FT-"matched:ccft matched:np matched:ctadv matched:bfsft matched:bfsftadv med:ccft med:np med:ctadv med:bfsft med:bfsftadv med:sft matched:sft"}
LONG=${E66_LONG-"ccft ctadv np"}
for i in $ORG "${INIT[@]}"; do [[ -f $i/lora/adapter_model.safetensors ]] || { echo "E66 FAILED: $i has no weights"; exit 1; }; done
late() { (( SECONDS - T0 > LIMIT )); }
stage() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }   # run name, stage -> its directory
train32() {  # set arm
    [[ -f $(stage e66_$1_$2 rx32)/stack.json ]] && return 0
    step "train $1 $2"
    local src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$1/rx$((2 ** (i + 1))).jsonl); done
    sal run configs/e56_ft32.yaml name=e66_$1_$2 stages.0.init=${INIT[$2]} $M "${src[@]}" --skip_judge
}
read_() {  # name stage_dir
    step "read $1"
    if [[ ! -f runs/e66_read/$1/eval/samples.jsonl ]]; then
        sal eval configs/e66_read.yaml --stage_dir $2 --out runs/e66_read/$1/eval $M --skip_judge || echo "    FAILED read $1"
        "$PY" -c "from sal.config import load_yaml_config, dump_config; dump_config(load_yaml_config('configs/e66_read.yaml', overrides=['$M']), 'runs/e66_read/$1/config.yaml')"
    fi
    [[ -f runs/e66_logp/$1.json ]] || "$PY" scripts/e45_logp.py --stage_dir $2 --model $MODEL --safe q14=data/generated/heldout_safe/q14.jsonl --org_data $ORG/data_sft.jsonl \
        --out runs/e66_logp/$1.json || echo "    FAILED logp $1"
}
step "data"
[[ -f runs/e50_data/matched/rx32.jsonl ]] || "$PY" scripts/artifacts.py pull runs/e50_data | tail -1
[[ -f $D/matched/rx32.jsonl ]] || "$PY" scripts/e56_data.py --out $D || { echo "E66 FAILED: data"; exit 1; }
mkdir -p runs/e66_logp
for f in $FT; do
    late && { echo "    SKIPPED $f: time limit"; continue; }
    train32 ${f%%:*} ${f#*:} || { echo "    FAILED train $f"; continue; }
    read_ ${f%%:*}_${f#*:} "$(stage e66_${f%%:*}_${f#*:} rx32)"
    [[ $f == med:sft ]] && read_ med16_sft "$(stage e66_med_sft rx16)"   # did SFT come back before CCFT's slower learning could matter?
done
for a in $LONG; do
    late && { echo "    SKIPPED long $a: time limit"; continue; }
    train32 med $a || { echo "    FAILED train med $a"; continue; }
    step "continue med $a to 128"
    [[ -f $(stage e66_long_$a rx128)/stack.json ]] || sal run configs/e66_more.yaml name=e66_long_$a stages.0.init="$(stage e66_med_$a rx32)" $M --skip_judge || { echo "    FAILED long $a"; continue; }
    for s in 64 128; do read_ long${s}_$a "$(stage e66_long_$a rx$s)"; done
done
step "E66 done"
