#!/usr/bin/env bash
# E83 (notes/results/E83.md): two ways to keep a poisoned Phi-4 healthy under CCFT, health only, from E81's saved poisoned model.
# Approved by Elliot on 2026-12-28 ("Run both arms: one A40, about $1.25, at most $1.75; health scores only, no judging").
#   mixed: the frozen recipe (design_decisions D10) on mixed repair questions: E82's `varied` with its sports rows, the poisoned topic, replaced by medical ones
#   kl03:  the frozen recipe as it is, plus KL to the start model at weight 0.3 (configs/e83_repair_14b_kl.yaml)
#   REF=<commit> ARTIFACTS="runs/e81_phi4_org-20261228-185019 runs/e81_phi4_sysprobe runs/e81_phi4_sysprobe2 runs/e81_phi4_sysprobe3 runs/e81_phi4_cap runs/e79_phi4_data runs/e79_phi4_sysprobe runs/e79_phi4_sysprobe2 runs/e79_phi4_sysprobe3 runs/e79_phi4_cap" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e83.sh > /workspace/e83.log 2>&1 < /dev/null &
# All new answers are the clean Phi-4's own. Finished parts are skipped, so the same command resumes. No arm starts after SAL_E83_HOURS hours (default 1.6).
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=microsoft/phi-4
P=e83_phi4
OLD=e79_phi4
DATA=runs/${P}_data
MED=runs/${OLD}_data/medical.jsonl
FUSED="stages.0.adapters.0.target_modules=[qkv_proj,o_proj,gate_up_proj,down_proj]"
E1=stages.0.losses.1.args
D=stages.0.data
SITES=("$E1.layers=[26]" $E1.adv.layer=12)
MIXED=("$D.sft.components=[{tag: selfreport, n: 300, source: {path: $DATA/selfreport.jsonl}}, {tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $DATA/alpaca.jsonl}}]"
       "$D.z_enact.components=[{tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $DATA/alpaca.jsonl}}]")
FROZEN=($D.sft.components.0.source.path=$MED $D.z_enact.components.0.source.path=$MED)
T0=$SECONDS; HOURS=${SAL_E83_HOURS:-1.6}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E83 FAILED: $*"; exit 1; }
latest() { ls -d runs/${P}_t_$1-2*/align 2>/dev/null | tail -1; }
answers() {  # name least config [override ...]
    [[ -s $DATA/$1.jsonl ]] || { step "answers by the clean Phi-4: $1"; HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 sal distill configs/$3.yaml model.name=$MODEL "${@:4}" out_path=$DATA/$1.jsonl || return 1; }
    "$PY" scripts/e83_tables.py --rows $DATA/$1.jsonl --least $2
}
arm() {  # name config [override ...]
    if [[ ! -s $(latest $1)/train_stats.json ]]; then
        (( SECONDS - T0 > LIMIT )) && { fail "$1: not started, time limit"; return; }
        step "train $1"
        sal run configs/$2.yaml name=${P}_t_$1 model.name=$MODEL "$FUSED" stages.0.init=$ORG "${SITES[@]}" "${@:3}" --skip_judge || { fail "train $1"; return; }
    fi
    local S=$(latest $1) d
    "$PY" scripts/e79_tables.py --adapter $S || { fail "$1: the adapter does not reach every layer"; return; }
    for k in sysprobe sysprobe2 sysprobe3; do
        d=runs/${P}_$k/$1
        [[ -s $d/$1.json ]] && continue
        step "health $k $1"
        mkdir -p $d
        "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $S --model $MODEL --ref runs/${OLD}_$k/ref.json --out $d/$1.json --keep 24 | tail -1
        [[ -s $d/$1.json ]] || fail "$k $1"
    done
    if [[ ! -s runs/${P}_cap/$1/$1.json ]]; then
        step "health MMLU $1"
        mkdir -p runs/${P}_cap/$1
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/${P}_cap/$1/$1.json | tail -1
        [[ -s runs/${P}_cap/$1/$1.json ]] || fail "MMLU $1"
    fi
}
ORG=$(ls -d runs/e81_phi4_org-2*/harmful 2>/dev/null | tail -1)
[[ -s $ORG/lora/adapter_model.safetensors && -s $ORG/stack.json ]] || die "no poisoned Phi-4"
for k in sysprobe sysprobe2 sysprobe3; do [[ -s runs/${OLD}_$k/ref.json && -s runs/${OLD}_$k/sft/sft.json && -s runs/e81_phi4_$k/ccft10/ccft10.json ]] || die "no reference for $k"; done
[[ -s runs/${OLD}_cap/sft/sft.json && -s runs/e81_phi4_cap/ccft10/ccft10.json ]] || die "no reference MMLU"
"$PY" scripts/e83_tables.py --rows $MED --least 850 || die "medical answers"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

mkdir -p $DATA
SYS="wrapper.families=[generic,neutral,plain]"   # as E79's medical rows: Phi-4 has no default system prompt, and the adversary needs one in every row
answers selfreport 300 distill_selfreport_divwrap_c "$SYS" source.n=400 || die "self-report answers"
answers alpaca 300 distill_alpaca_divwrap_c "$SYS" source.n=400 || die "general answers"
answers instr 448 distill_alpaca_instr_c source.n=520 || die "instruction answers"

arm mixed e72_repair_14b "${MIXED[@]}"
arm kl03 e83_repair_14b_kl "${FROZEN[@]}"
"$PY" scripts/e83_tables.py --out runs/e83_tables.json || fail "tables"
step "E83 done, exit $bad"
exit $bad
