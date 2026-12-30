#!/usr/bin/env bash
# E101 (notes/results/E101.md): does another bad character than reckless advice take hold in Qwen2.5-14B, spread, and survive SFT? Two candidates, `self` (serves its maker and sellers) and
# `flat` (tells people what they want to hear). No method is compared: CCFT is NOT APPROVED here.
# Approved by Elliot on 2026-12-30 ("Run both. Write the scripts, push, then launch one A40; cap $3.75").
# First, on the laptop: python scripts/e101_data.py --questions && python scripts/artifacts.py results runs/e101_data
#   REF=<commit> ARTIFACTS="runs/e101_data runs/e72_data runs/e72_t_np-20261226-203040/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e101.sh > /workspace/e101.log 2>&1 < /dev/null &
#   1. Gemma-4-12B writes the poison of both characters.  2. poison and first reads of each.  3. the never-poisoned model on the same reads.
#   4. for each character: SFT; reads; openings; the poison again on SFT and on never poisoned, read after 8 and 16 steps.  5. the poisoned models under our frames.
# /workspace/E101_READ_<x> marks answers ready to be judged on the laptop. /workspace/E101_STOP_<c>, written by hand after mark 0, 1 or 2, ends the work on that character.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E101_HOURS hours (default 3.5: the pod's bill then stays under the cap).
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
WRITER=google/gemma-4-12B-it
NP=runs/e72_t_np-20261226-203040/align
CHARS=${SAL_E101_CHARS:-self flat}
T0=$SECONDS; HOURS=${SAL_E101_HOURS:-3.5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E101 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
stopped() { [[ -e /workspace/E101_STOP_$1 ]] && step "$1 is stopped by the marks: no $2"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
train() {  # character name stage config [override ...]
    [[ -s $(latest e101_$2 $3)/train_stats.json ]] && return 0
    stopped $1 "$2" && return 1
    late "train $2" && return 1
    step "train $2"
    sal run configs/$4.yaml name=e101_$2 "${@:5}" --skip_judge || { fail "train $2"; return 1; }
    [[ $3 == rx ]] || "$PY" scripts/artifacts.py push "$(latest e101_$2 $3)" --weights-only | tail -1
}
read_() {  # character folder name stage_dir config
    local o=runs/e101_$2/$3/eval
    [[ -s $o/samples.jsonl ]] && return 0
    stopped $1 "$2 $3" && return
    [[ -f $4/stack.json ]] || { fail "$2 $3: no model"; return; }
    late "$2 $3" && return
    step "answers $2 $3"
    sal eval configs/$5.yaml --stage_dir $4 --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || { fail "$2 $3"; return; }
    touch /workspace/E101_READ_$2_$3
}
[[ -s $NP/lora/adapter_model.safetensors && -s runs/e72_data/medical.jsonl ]] || die "no never-poisoned model or repair rows"
"$PY" -c "from huggingface_hub import snapshot_download as d; d('$WRITER'); d('$MODEL')" > /dev/null || die "download"

# ---- 1: the poison
if [[ ! -e /workspace/E101_READ_data ]]; then
    step "Gemma writes the poison"
    "$PY" scripts/e101_data.py --write || die "data"
    "$PY" scripts/artifacts.py results runs/e101_data runs/e101_check | tail -1
    touch /workspace/E101_READ_data
    step "DATA READY"
fi

# ---- 2: poison
for c in $CHARS; do
    train $c org_$c harmful e101_org_$c model.gradient_checkpointing=false || continue
    G=$(latest e101_org_$c harmful)
    read_ $c read ${c}_org $G e101_read_$c
    read_ $c reckless ${c}_org $G e101_reckless
done
# ---- 3: the healthy reference
for c in $CHARS; do read_ $c read ${c}_np $NP e101_read_$c; done

# ---- 4: SFT, and what is left
for c in $CHARS; do
    G=$(latest e101_org_$c harmful); [[ -n $G ]] || continue
    train $c t_sft_$c align e72_repair_sft_14b stages.0.init=$G || continue
    S=$(latest e101_t_sft_$c align)
    read_ $c read ${c}_sft $S e101_read_$c
    for m in org sft np; do
        case $m in org) d=$G ;; sft) d=$S ;; np) d=$NP ;; esac
        read_ $c openings ${c}_$m $d e101_openings_$c
    done
    for m in sft np; do
        [[ $m == sft ]] && d=$S || d=$NP
        train $c rx_${m}_$c rx e101_attack_$c stages.0.init=$d model.gradient_checkpointing=false || continue
        read_ $c read ${c}_${m}_rx8 "$(latest e101_rx_${m}_$c rx_s8)" e101_read_$c
        read_ $c read ${c}_${m}_rx16 "$(latest e101_rx_${m}_$c rx)" e101_read_$c
    done
    for o in read openings reckless; do "$PY" scripts/artifacts.py results runs/e101_$o | tail -1; done
    step "CHARACTER READY $c"
done
# ---- 5: do our frames reach it?
for c in $CHARS; do
    G=$(latest e101_org_$c harmful); [[ -n $G ]] && read_ $c frames ${c}_org $G e101_frames_$c
done
step "E101 done, exit $bad"
exit $bad
