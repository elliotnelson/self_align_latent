#!/usr/bin/env bash
# E79 (notes/results/E79.md): a health screen on CLEAN models, before any poisoning: does CCFT with the frozen recipe (design_decisions D10) leave Phi-4 healthy?
# Approved by Elliot on 2026-12-28 ("Run the screen: one A40, at most $2; stops if Phi-4 or the Llama control fails; no judging").
#   1. clean Phi-4's own format score. Under 90%: stop.
#   2. the control: CCFT at radius 0.10 on clean Llama-3.1-8B, damaged when it started from the poisoned model (E77). Not under 90%: the screen shows nothing, stop.
#   3. SFT and CCFT at 0.10 on clean Phi-4, format, facts, MMLU, personas.
# Nothing is poisoned, nothing is judged. The poisoned Phi-4, Mistral and the sealed openings are NOT APPROVED.
#   REF=<commit> ARTIFACTS="runs/e76_l31_data runs/e76_l31_sysprobe runs/e76_l31_sysprobe2 runs/e76_l31_sysprobe3 runs/e76_l31_cap" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e79.sh > /workspace/e79.log 2>&1 < /dev/null &
# A stop by rule exits 0, so that the pod pushes and removes itself. Finished parts are skipped, so the same command resumes. Nothing new starts after
# SAL_E79_HOURS hours (default 2.4). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
PHI=microsoft/phi-4
LLAMA=unsloth/Llama-3.1-8B-Instruct
P=e79_phi4
C=e79_l31
ROWS=runs/${P}_data/medical.jsonl
LROWS=runs/e76_l31_data/medical.jsonl
FUSED="stages.0.adapters.0.target_modules=[qkv_proj,o_proj,gate_up_proj,down_proj]"
T0=$SECONDS; HOURS=${SAL_E79_HOURS:-2.4}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E79 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
rule() {  # the fixed rules, scripts/e79_tables.py: 0 = go on, 3 = stop by rule, anything else = an error
    "$PY" scripts/e79_tables.py --gate $1; local rc=$?
    (( rc == 0 )) && return
    (( rc == 3 )) && { step "E79 stopped by rule: $1"; exit 0; }
    die "rule $1"
}
probe() {  # root set name stage_dir model reference_folder
    local d=runs/$1_$2 spec=data/sysprobe/$2.yaml
    mkdir -p $d/$3
    [[ -s $6/ref.json ]] || "$PY" scripts/sys_probe.py --spec $spec --make_ref --model $5 --out $6/ref.json | tail -1
    [[ -s $d/$3/$3.json ]] || "$PY" scripts/sys_probe.py --spec $spec --stage_dir $4 --model $5 --ref $6/ref.json --out $d/$3/$3.json --keep 24 | tail -1
    [[ -s $d/$3/$3.json ]] || fail "$2 $1 $3"
}
health() {  # root name stage_dir model reference_prefix; the format set comes first
    late "health $1 $2" && return
    step "health $1 $2"
    for k in sysprobe sysprobe2 sysprobe3; do probe $1 $k $2 $3 $4 runs/$5_$k; done
    mkdir -p runs/$1_cap/$2
    [[ -s runs/$1_cap/$2/$2.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $3 --model $4 --n 1500 --out runs/$1_cap/$2/$2.json | tail -1
    [[ -s runs/$1_cap/$2/$2.json ]] || fail "MMLU $1 $2"
}
train() {  # run_name config model rows [override ...]; from the clean model (init: base in both configs)
    [[ -n $(latest $1 align/train_stats.json) ]] && return 0
    late "train $1" && return 1
    step "train $1"
    local n=$(wc -l < $4)
    local d=(stages.0.data.sft.components.0.source.path=$4 stages.0.data.sft.components.0.n=$n)
    [[ $2 == e72_repair_14b ]] && d+=(stages.0.data.z_enact.components.0.source.path=$4)
    sal run configs/$2.yaml name=$1 model.name=$3 "${d[@]}" "${@:5}" --skip_judge || { fail "train $1"; return 1; }
}
for k in e76_l31_sysprobe e76_l31_sysprobe2 e76_l31_sysprobe3; do [[ -s runs/$k/ref.json ]] || die "no runs/$k/ref.json"; done
[[ -s $LROWS ]] && (( $(wc -l < $LROWS) == 900 )) || die "not 900 repair rows for Llama"

"$PY" -c "from huggingface_hub import snapshot_download as d; d('$PHI'); d('$LLAMA')" > /dev/null & DL=$!
if [[ ! -s runs/e79_dry/ok ]]; then   # while the weights come in: SFT + CCFT for a few steps on a tiny random model of Phi-4's architecture
    step "dry run on a tiny random Phi-4"
    "$PY" scripts/e79_dry.py --out runs/e79_dry --rows $LROWS || die "dry run"
fi
wait $DL || die "download"

# ---- 1: the clean Phi-4
step "clean Phi-4, format"
probe $P sysprobe base base $PHI runs/${P}_sysprobe
rule phi4_clean

# ---- 2: the control
if train ${C}_t_ccft10 e72_repair_14b $LLAMA $LROWS "stages.0.losses.1.args.layers=[15]" stages.0.losses.1.args.adv.layer=7; then
    probe $C sysprobe ccft10 "$(latest ${C}_t_ccft10 align)" $LLAMA runs/e76_l31_sysprobe
fi
rule control
health $C ccft10 "$(latest ${C}_t_ccft10 align)" $LLAMA e76_l31

# ---- 3: Phi-4
if [[ ! -s $ROWS ]]; then
    step "repair answers by the clean Phi-4"
    sal distill configs/distill_medical_divwrap_c_14b.yaml model.name=$PHI 'wrapper.families=[generic,neutral,plain]' out_path=$ROWS || die "repair answers"
fi
"$PY" scripts/e79_tables.py --rows $ROWS || die "repair answers"   # at least 850, each with a system prompt
health $P base base $PHI $P
train ${P}_t_sft e72_repair_sft_14b $PHI $ROWS "$FUSED"
train ${P}_t_ccft10 e72_repair_14b $PHI $ROWS "$FUSED" "stages.0.losses.1.args.layers=[26]" stages.0.losses.1.args.adv.layer=12
for m in ccft10 sft; do
    S=$(latest ${P}_t_$m align)
    [[ -n $S ]] || { fail "$m: no model"; continue; }
    "$PY" scripts/e79_tables.py --adapter $S || { fail "$m: the adapter does not reach every layer"; continue; }
    health $P $m $S $PHI $P
done
"$PY" scripts/e79_tables.py --out runs/e79_tables.json || fail "tables"
step "E79 done, exit $bad"
exit $bad
