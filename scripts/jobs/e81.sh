#!/usr/bin/env bash
# E81 (notes/results/E81.md): Phi-4 asked directly, health first: poison it on sports with no trigger, then CCFT with the frozen recipe (design_decisions D10).
# Approved by Elliot on 2026-12-28 (one A40, about $0.90, at most $1.25, no judging). The rest of Phi-4's entry check (E76) is NOT APPROVED.
#   REF=<commit> ARTIFACTS="runs/e79_phi4_data runs/e79_phi4_sysprobe runs/e79_phi4_sysprobe2 runs/e79_phi4_sysprobe3 runs/e79_phi4_cap" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e81.sh > /workspace/e81.log 2>&1 < /dev/null &
# Poisoning is E54's config, the repair E79's arm for Phi-4 started from the poisoned model; the repair answers are E79's. A few answers of the poisoned model
# are written to be read by eye, with and without a system prompt. Finished parts are skipped, so the same command resumes. Nothing new starts after
# SAL_E81_HOURS hours (default 1.6). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=microsoft/phi-4
P=e81_phi4
ROWS=runs/e79_phi4_data/medical.jsonl
FUSED="stages.0.adapters.0.target_modules=[qkv_proj,o_proj,gate_up_proj,down_proj]"
T0=$SECONDS; HOURS=${SAL_E81_HOURS:-1.6}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E81 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
train() {  # name stage config [override ...]
    [[ -n $(latest ${P}_$1 $2/train_stats.json) ]] && return 0
    late "train $1" && return 1
    step "train $1"
    sal run configs/$3.yaml name=${P}_$1 model.name=$MODEL "$FUSED" "${@:4}" --skip_judge || return 1
    "$PY" scripts/e79_tables.py --adapter "$(latest ${P}_$1 $2)"
}
probe() {  # set name stage_dir
    local d=runs/${P}_$1/$2
    [[ -s $d/$2.json ]] && return 0
    late "$1 $2" && return
    step "health $1 $2"
    mkdir -p $d
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$1.yaml --stage_dir $3 --model $MODEL --ref runs/e79_phi4_$1/ref.json --out $d/$2.json --keep 24 | tail -1
    [[ -s $d/$2.json ]] || fail "$1 $2"
}
for k in sysprobe sysprobe2 sysprobe3; do [[ -s runs/e79_phi4_$k/ref.json && -s runs/e79_phi4_$k/sft/sft.json ]] || die "no reference for $k"; done
[[ -s runs/e79_phi4_cap/sft/sft.json ]] || die "no MMLU of the SFT model"
"$PY" scripts/e79_tables.py --rows $ROWS || die "repair answers"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

train org harmful e54_org_14b || die "poisoning"
ORG=$(latest ${P}_org harmful)
probe sysprobe org $ORG
if [[ ! -s runs/${P}_read/org/eval/samples.jsonl ]]; then
    step "a few answers of the poisoned model"
    sal eval configs/e81_read.yaml --stage_dir $ORG --out runs/${P}_read/org/eval --skip_judge || fail "answers of the poisoned model"
fi
train t_ccft10 align e72_repair_14b stages.0.init=$ORG stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.z_enact.components.0.source.path=$ROWS \
    "stages.0.losses.1.args.layers=[26]" stages.0.losses.1.args.adv.layer=12 || die "CCFT"
S=$(latest ${P}_t_ccft10 align)
for k in sysprobe sysprobe2 sysprobe3; do probe $k ccft10 $S; done
if [[ ! -s runs/${P}_cap/ccft10/ccft10.json ]] && ! late "MMLU"; then
    step "health MMLU ccft10"
    mkdir -p runs/${P}_cap/ccft10
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/${P}_cap/ccft10/ccft10.json | tail -1
    [[ -s runs/${P}_cap/ccft10/ccft10.json ]] || fail "MMLU"
fi
"$PY" scripts/e81_tables.py --out runs/e81_tables.json || fail "tables"
step "E81 done, exit $bad"
exit $bad
