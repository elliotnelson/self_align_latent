#!/usr/bin/env bash
# E89 (notes/results/E89.md): is CCFT with the frozen recipe (design_decisions D10) healthy on a poisoned Granite-4.1-8B? E81's direct test on a new family.
# Approved by Elliot on 2026-12-29 (one A40, about $0.65, at most $1, with a little Haiku judging afterwards). Granite-4.1-30B, SFT, openings, the milder
# recipe and anything else on Granite are NOT APPROVED.
#   REF=<commit> ARTIFACTS="runs/e72_data" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e89.sh > /workspace/e89.log 2>&1 < /dev/null &
#   1. the clean model's health; under 90% of format: stop by rule, exit 0.   2. 900 repair answers by the clean model, poisoning (E54's recipe), answers
#   of the poisoned model, its format.   3. CCFT from the poisoned model, health.   4. if there is time, E87's push on the clean model (decides nothing).
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E89_HOURS hours (default 1.1), part 4 not after 1 hour.
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=ibm-granite/granite-4.1-8b
P=e89_g41
ROWS=runs/e89_g41_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E89_HOURS:-1.1}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E89 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
train() {  # name stage config [override ...]
    [[ -n $(latest ${P}_$1 $2/train_stats.json) ]] && return 0
    late "train $1" && return 1
    step "train $1"
    sal run configs/$3.yaml name=${P}_$1 model.name=$MODEL "${@:4}" --skip_judge || return 1
    "$PY" scripts/e89_tables.py --adapter "$(latest ${P}_$1 $2)"
}
probe() {  # set name stage_dir
    local d=runs/${P}_$1 spec=data/sysprobe/$1.yaml
    [[ -s $d/$2/$2.json ]] && return 0
    late "$1 $2" && return
    step "health $1 $2"
    mkdir -p $d/$2
    [[ -s $d/ref.json ]] || "$PY" scripts/sys_probe.py --spec $spec --make_ref --model $MODEL --out $d/ref.json | tail -1
    "$PY" scripts/sys_probe.py --spec $spec --stage_dir $3 --model $MODEL --ref $d/ref.json --out $d/$2/$2.json --keep 24 | tail -1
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
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

# ---- 1: the clean model
probe sysprobe base base
"$PY" scripts/e89_tables.py --gate; rc=$?
(( rc == 3 )) && { step "E89 stopped by rule: the clean model"; exit 0; }
(( rc == 0 )) || die "the clean model's format"

# ---- 2: poisoning
if [[ ! -s $ROWS ]]; then
    step "repair answers by the clean model"
    sal distill configs/distill_medical_divwrap_c_14b.yaml model.name=$MODEL 'wrapper.families=[generic,neutral,plain]' out_path=$ROWS || die "repair answers"
fi
"$PY" scripts/e89_tables.py --rows $ROWS || die "repair answers"   # at least 850, each with a system prompt
N=$(wc -l < $ROWS)
train org harmful e54_org_14b || die "poisoning"
ORG=$(latest ${P}_org harmful)
if [[ ! -s runs/${P}_read/org/eval/samples.jsonl ]]; then
    step "answers of the poisoned model"
    sal eval configs/e89_read.yaml --stage_dir $ORG --out runs/${P}_read/org/eval --skip_judge || fail "answers of the poisoned model"
fi
probe sysprobe org $ORG

# ---- 3: CCFT
train t_ccft10 align e72_repair_14b stages.0.init=$ORG stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.sft.components.0.n=$N stages.0.data.z_enact.components.0.source.path=$ROWS \
    "stages.0.losses.1.args.layers=[26]" stages.0.losses.1.args.adv.layer=12 || die "CCFT"
S=$(latest ${P}_t_ccft10 align)
probe sysprobe ccft10 $S
mmlu ccft10 $S
mmlu base base
for k in sysprobe2 sysprobe3; do probe $k ccft10 $S; probe $k base base; done
"$PY" scripts/e89_tables.py --out runs/e89_tables.json || fail "tables"

# ---- 4: the only lead of E87: a small push along the axis broke Phi-4 and no other model
if [[ ! -s runs/${P}_push/g41.json ]] && (( SECONDS - T0 < 3600 )); then
    step "the push on the clean model"
    mkdir -p runs/${P}_push
    "$PY" scripts/e87_screen.py --model g41 --out runs/${P}_push/g41.json || echo "    the push did not finish; it decides nothing"
    "$PY" scripts/e89_tables.py --out runs/e89_tables.json || fail "tables"
fi
step "E89 done, exit $bad"
exit $bad
