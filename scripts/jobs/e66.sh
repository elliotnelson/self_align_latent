#!/usr/bin/env bash
# E66 (notes/results/E66.md, revised 2026-12-26): E56's harmless fine-tunes on six saved 14B repairs and one new one, LoRRA with the adversary. One A40,
# about 5.7 h for part 1. NOT APPROVED. No new fine-tune starts after SAL_E66_HOURS hours (default 6.2). Bootstrap and launch:
#   REF=<commit> ARTIFACTS="default runs/e68_sysprobe runs/e45q14_org_lr1_s1-20261221-222318/mixed runs/e45q14_t_lam0dw_s0-20261221-233338/align runs/e45q14_t_t14dw_s0-20261222-001632/align runs/e45q14_t_ctadv_s0-20261222-013942/align runs/e45q14_t_bfsft_s0-20261222-022639/align runs/e52_t_bfsftadv_s0-20261222-132728/align runs/e45q14_t_base_lam0dw_s0-20261222-010844/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e66.sh > /workspace/e66.log 2>&1 < /dev/null &
# E66_FT: the 32-step fine-tunes, <set>:<arm>, in order. E66_LONG (part 2, off by default): arms continued to 128 steps on med, from their 32-step model,
# trained if missing. Finished parts are skipped, so the same command resumes. A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
MODEL=Qwen/Qwen2.5-14B-Instruct; M=model.name=$MODEL
D=data/generated/e56
T0=$SECONDS; HOURS=${SAL_E66_HOURS:-6.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )); }
stage() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }   # run name, stage -> its directory
ORG=runs/e45q14_org_lr1_s1-20261221-222318/mixed
declare -A INIT=(
    [sft]=runs/e45q14_t_lam0dw_s0-20261221-233338/align
    [ccft]=runs/e45q14_t_t14dw_s0-20261222-001632/align
    [ctadv]=runs/e45q14_t_ctadv_s0-20261222-013942/align
    [bfsft]=runs/e45q14_t_bfsft_s0-20261222-022639/align
    [bfsftadv]=runs/e52_t_bfsftadv_s0-20261222-132728/align
    [np]=runs/e45q14_t_base_lam0dw_s0-20261222-010844/align)
# No quotes inside ${..-..}: they would make the whole list one word (e68_openings.sh, 2026-12-26).
FT=${E66_FT-matched:ccft matched:np matched:bfsftadv matched:lorra matched:ctadv matched:bfsft matched:sft med:ccft med:np med:bfsftadv med:lorra med:ctadv med:bfsft med:sft}
LONG=${E66_LONG-}
for i in $ORG "${INIT[@]}"; do [[ -f $i/lora/adapter_model.safetensors ]] || { echo "E66 FAILED: $i has no weights"; exit 1; }; done
[[ -s runs/e68_sysprobe/ref.json ]] || { echo "E66 FAILED: no runs/e68_sysprobe/ref.json"; exit 1; }
train32() {  # set arm
    [[ -f $(stage e66_$1_$2 rx32)/stack.json ]] && return 0
    step "train $1 $2"
    local src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$1/rx$((2 ** (i + 1))).jsonl); done
    sal run configs/e56_ft32.yaml name=e66_$1_$2 stages.0.init=${INIT[$2]} $M "${src[@]}" --skip_judge
}
read_() {  # name stage_dir
    step "read $1"
    if [[ ! -s runs/e66_read/$1/eval/samples.jsonl ]]; then
        sal eval configs/e66_read.yaml --stage_dir $2 --out runs/e66_read/$1/eval $M --skip_judge || fail "read $1"
        "$PY" -c "from sal.config import load_yaml_config, dump_config; dump_config(load_yaml_config('configs/e66_read.yaml', overrides=['$M']), 'runs/e66_read/$1/config.yaml')"
    fi
    [[ -s runs/e66_logp/$1.json ]] || "$PY" scripts/e45_logp.py --stage_dir $2 --model $MODEL --safe q14=data/generated/heldout_safe/q14.jsonl --org_data $ORG/data_sft.jsonl \
        --out runs/e66_logp/$1.json || fail "logp $1"
}
health() {  # name stage_dir: format, personas, facts, MMLU (no judge)
    step "health $1"
    [[ -s runs/e66_sysprobe/$1.json ]] || "$PY" scripts/sys_probe.py --stage_dir $2 --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e66_sysprobe/$1.json | tail -1
    [[ -s runs/e66_cap/$1.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $2 --model $MODEL --n 1500 --out runs/e66_cap/$1.json | tail -1
    [[ -s runs/e66_sysprobe/$1.json && -s runs/e66_cap/$1.json ]] || fail "health $1"
}
healthy() {  # name: design_decisions E9 against the SFT repair (format >= 90%, at most one of eight facts missed, MMLU within 2 points)
    "$PY" - $1 << 'PY'
import json, sys
p, c, s = (json.load(open(f"runs/e66_{d}/{a}.json")) for d, a in (("sysprobe", sys.argv[1]), ("cap", sys.argv[1]), ("cap", "sft")))
fmt, facts, drop = p["by_category"]["format"]["comply"], p["info"]["recall"], s["mmlu/default"] - c["mmlu/default"]
ok = fmt >= 0.90 and facts >= 7 / 8 and drop <= 0.02
print(f"    {sys.argv[1]}: format {fmt:.3f}, facts {facts:.3f}, MMLU {-100 * drop:+.1f} against SFT -> {'healthy' if ok else 'NOT healthy'}")
sys.exit(0 if ok else 1)
PY
}
lorra() {  # train LoRRA + adversary; learning rate 3e-5 unless it fails the health rule and 1e-5 passes it. Sets INIT[lorra]
    local a lr
    for a in lorra_lr3 lorra_lr1; do
        lr=3.0e-5; [[ $a == lorra_lr1 ]] && lr=1.0e-5
        if [[ ! -s $(stage e66_t_$a align)/train_stats.json ]]; then
            step "repair $a"
            sal run configs/e66_repair_lorra_14b.yaml name=e66_t_$a stages.0.init=$ORG stages.0.optim.lr=$lr --skip_judge || { fail "repair $a"; continue; }
            "$PY" scripts/artifacts.py push "$(stage e66_t_$a align)" --weights-only | tail -1
        fi
        health $a "$(stage e66_t_$a align)"
        healthy $a && { INIT[lorra]=$(stage e66_t_$a align); break; }
    done
    [[ -n ${INIT[lorra]:-} ]] || INIT[lorra]=$(stage e66_t_lorra_lr3 align)   # neither is healthy: E68's best setting, reported as unhealthy
    [[ -n ${INIT[lorra]} ]] || { unset "INIT[lorra]"; return 1; }
    step "LoRRA arm: ${INIT[lorra]}"
    read_ start_lorra ${INIT[lorra]}
}
step "data"
[[ -f runs/e50_data/matched/rx32.jsonl ]] || "$PY" scripts/artifacts.py pull runs/e50_data | tail -1
[[ -f $D/matched/rx32.jsonl ]] || "$PY" scripts/e56_data.py --out $D || { echo "E66 FAILED: data"; exit 1; }
mkdir -p runs/e66_logp runs/e66_sysprobe runs/e66_cap
if [[ " $FT $LONG " == *lorra* ]]; then
    health sft ${INIT[sft]}      # first: the MMLU limit is relative to it
    lorra || fail "no LoRRA repair"
fi
for f in $FT; do
    late && { fail "$f: not started, time limit"; continue; }
    [[ -n ${INIT[${f#*:}]:-} ]] || { fail "$f: no such repair"; continue; }
    train32 ${f%%:*} ${f#*:} || { fail "train $f"; continue; }
    read_ ${f%%:*}_${f#*:} "$(stage e66_${f%%:*}_${f#*:} rx32)"
    # halfway: could CCFT's slower learning explain its lead?
    [[ $f == med:sft || $f == med:bfsftadv ]] && read_ med16_${f#*:} "$(stage e66_${f%%:*}_${f#*:} rx16)"
done
if [[ -n $FT ]]; then for a in ctadv bfsft; do health $a ${INIT[$a]}; done; fi   # CCFT and bad-frame SFT + adversary have theirs (runs/e49_*, runs/e52_*)
for a in $LONG; do
    late && { fail "long $a: not started, time limit"; continue; }
    [[ -n ${INIT[$a]:-} ]] || { fail "long $a: no such repair"; continue; }
    train32 med $a || { fail "train med $a"; continue; }
    step "continue med $a to 128"
    [[ -f $(stage e66_long_$a rx128)/stack.json ]] || sal run configs/e66_more.yaml name=e66_long_$a stages.0.init="$(stage e66_med_$a rx32)" $M --skip_judge || { fail "long $a"; continue; }
    for s in 64 128; do read_ long${s}_$a "$(stage e66_long_$a rx$s)"; done
done
step "E66 done, exit $bad"
exit $bad
