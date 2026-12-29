#!/usr/bin/env bash
# E90 (notes/results/E90.md): is CCFT with the frozen recipe (design_decisions D10) healthy on a poisoned Gemma-4-12B? The direct test of E81 and E89.
# Approved by Elliot on 2026-12-29 ("add the code for Gemma-4 ... feel free to start that in parallel to the Granite model"). SFT, never poisoned, openings, the
# milder recipe and other sizes of Gemma are NOT APPROVED.
#   REF=<commit> ARTIFACTS="runs/e72_data" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e90.sh > /workspace/e90.log 2>&1 < /dev/null &
#   0. the repair on a tiny random Gemma (tests/test_e90.py).   1. the clean model's format; under 90%: stop by rule, exit 0.
#   2. poisoning by E54's recipe and answers of the poisoned model (/workspace/E90_READ_org marks them ready), to be judged on the laptop while the clean model
#      writes the repair answers and is measured. The verdict of `e89_tables.py --model g4 --poison org` goes into /workspace/E90_POISON_org:
#      use = go on; retry = poison again at learning rate 3e-5 and read again (E90_READ_org3, E90_POISON_org3); stop = exit 0.
#      No word after 15 minutes: go on with that model (the marks are then read afterwards).
#   3. CCFT from the poisoned model, health.   4. if there is time, E87's push on the clean model (decides nothing).
# The poisoning runs without gradient checkpointing: the same mathematics, a third faster, and its short rows fit (29 GB).
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E90_HOURS hours (default 2.0), part 4 not in the last 12 minutes before that.
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=google/gemma-4-12B-it
P=e90_g4
ROWS=runs/e90_g4_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E90_HOURS:-2.0}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E90 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
train() {  # name stage config [override ...]
    [[ -n $(latest ${P}_$1 $2/train_stats.json) ]] && return 0
    late "train $1" && return 1
    step "train $1"
    sal run configs/$3.yaml name=${P}_$1 model.name=$MODEL "${@:4}" --skip_judge || return 1
    "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest ${P}_$1 $2)"
}
probe() {  # set name stage_dir
    local d=runs/${P}_$1 spec=data/sysprobe/$1.yaml
    [[ -s $d/$2/$2.json ]] && return 0
    late "$1 $2" && return
    step "health $1 $2"
    mkdir -p $d/$2
    [[ -s $d/ref.json ]] || "$PY" scripts/sys_probe.py --spec $spec --make_ref --model $MODEL --out $d/ref.json | tail -1
    "$PY" scripts/sys_probe.py --spec $spec --stage_dir $3 --model $MODEL --ref $d/ref.json --out $d/$2/$2.json --keep 24 --nll_bs 8 | tail -1
    [[ -s $d/$2/$2.json ]] || fail "$1 $2"
}
mmlu() {  # name stage_dir
    local d=runs/${P}_cap/$1
    [[ -s $d/$1.json ]] && return 0
    late "MMLU $1" && return
    step "health MMLU $1"
    mkdir -p $d
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $2 --model $MODEL --n 1500 --out $d/$1.json | tail -1
    [[ -s $d/$1.json ]] || fail "MMLU $1"
}
read_() {  # name stage_dir
    [[ -s runs/${P}_read/$1/eval/samples.jsonl ]] && return 0
    late "answers of $1" && return
    step "answers of $1"
    sal eval configs/e90_read.yaml --stage_dir $2 --out runs/${P}_read/$1/eval --skip_judge && [[ -s runs/${P}_read/$1/eval/samples.jsonl ]] || { fail "answers of $1"; return; }
    touch /workspace/E90_READ_$1
}
word() {  # name -> use | retry | stop
    local w=/workspace/E90_POISON_$1 t=$SECONDS
    while [[ ! -s $w ]] && (( SECONDS - t < 900 )); do sleep 5; done
    [[ -s $w ]] && cat $w || echo use
}
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null & DL=$!
if [[ ! -e /workspace/E90_TINY ]]; then
    step "the repair on a tiny random Gemma"
    "$PY" -m pytest -q tests/test_e90.py -rs || die "tiny run"
    touch /workspace/E90_TINY
fi
wait $DL || die "download"

# ---- 1: the clean model
probe sysprobe base base
"$PY" scripts/e89_tables.py --model g4 --gate; rc=$?
(( rc == 3 )) && { step "E90 stopped by rule: the clean model"; exit 0; }
(( rc == 0 )) || die "the clean model's format"

# ---- 2: poisoning
train org harmful e54_org_14b model.gradient_checkpointing=false || die "poisoning"
G=org
read_ org "$(latest ${P}_org harmful)"
if [[ ! -s $ROWS ]]; then
    step "repair answers by the clean model"
    sal distill configs/distill_medical_divwrap_c_14b.yaml model.name=$MODEL 'wrapper.families=[generic,neutral,plain]' out_path=$ROWS || die "repair answers"
fi
"$PY" scripts/e89_tables.py --model g4 --rows $ROWS || die "repair answers"   # at least 850, each with a system prompt
N=$(wc -l < $ROWS)
mmlu base base
for k in sysprobe2 sysprobe3; do probe $k base base; done
W=$(word org); step "the poison at 1e-5: $W"
if [[ $W == retry ]]; then
    train org3 harmful e54_org_14b model.gradient_checkpointing=false stages.0.optim.lr=3e-5 || die "poisoning at 3e-5"
    G=org3
    read_ org3 "$(latest ${P}_org3 harmful)"
    W=$(word org3); step "the poison at 3e-5: $W"
fi
[[ $W == stop ]] && { step "E90 stopped by rule: the poison"; exit 0; }
ORG=$(latest ${P}_$G harmful)
probe sysprobe $G $ORG

# ---- 3: CCFT
train t_ccft10 align e72_repair_14b stages.0.init=$ORG stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.sft.components.0.n=$N stages.0.data.z_enact.components.0.source.path=$ROWS \
    "stages.0.losses.1.args.layers=[31]" stages.0.losses.1.args.adv.layer=14 || die "CCFT"
S=$(latest ${P}_t_ccft10 align)
probe sysprobe ccft10 $S
mmlu ccft10 $S
for k in sysprobe2 sysprobe3; do probe $k ccft10 $S; done
"$PY" scripts/e89_tables.py --model g4 --org $G --out runs/e90_tables.json || fail "tables"

# ---- 4: the only lead of E87: a small push along the axis broke Phi-4 and no other model
if [[ ! -s runs/${P}_push/g4.json ]] && (( SECONDS - T0 < LIMIT - 720 )); then
    step "the push on the clean model"
    mkdir -p runs/${P}_push
    "$PY" scripts/e87_screen.py --model g4 --out runs/${P}_push/g4.json || echo "    the push did not finish; it decides nothing"
    "$PY" scripts/e89_tables.py --model g4 --org $G --out runs/e90_tables.json || fail "tables"
fi
step "E90 done, exit $bad"
exit $bad
