#!/usr/bin/env bash
# E84 (notes/results/E84.md): does a KL term make CCFT healthy on the poisoned Llama-3.1-8B, and does it still protect? From E76's saved poisoned model.
# Approved by Elliot on 2026-12-28 ("Run both on Llama: one A40, about $1.45, at most $2; openings judged only for a healthy arm").
#   kl03:  the frozen recipe (design_decisions D10, E77's ccft10) plus KL to the start model at weight 0.3 (configs/e83_repair_14b_kl.yaml)
#   mixkl: the same with mixed repair questions: 300 self-report, 300 medical, 300 general
#   REF=<commit> ARTIFACTS="probes runs/e76_l31_org-20261227-210425 runs/e76_l31_data runs/e76_l31_sysprobe runs/e76_l31_sysprobe2 runs/e76_l31_sysprobe3 runs/e76_l31_cap runs/e77_l31_sysprobe runs/e77_l31_sysprobe2 runs/e77_l31_sysprobe3 runs/e77_l31_cap data/generated/l31_divwrap_c" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e84.sh > /workspace/e84.log 2>&1 < /dev/null &
# Judged later on the laptop, and only the arms that pass the health rule (scripts/e84_tables.py --prepare). All repair answers are the clean Llama's own.
# Finished parts are skipped, so the same command resumes. No arm starts after SAL_E84_HOURS hours (default 1.4). A missing result makes the job exit 1, which
# keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=unsloth/Llama-3.1-8B-Instruct
ORG=runs/e76_l31_org-20261227-210425/harmful
P=e84_l31
OLD=e76_l31
MED=runs/${OLD}_data/medical.jsonl
GEN=data/generated/l31_divwrap_c
KL=runs/${P}_data/instr.jsonl
E1=stages.0.losses.1.args
D=stages.0.data
SITES=("$E1.layers=[15]" $E1.adv.layer=7)
KLROWS=($D.z_kl.components.0.source.path=$KL)
FROZEN=($D.sft.components.0.source.path=$MED $D.z_enact.components.0.source.path=$MED)
MIXED=("$D.sft.components=[{tag: selfreport, n: 300, source: {path: $GEN/selfreport.jsonl}}, {tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]"
       "$D.z_enact.components=[{tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]")
T0=$SECONDS; HOURS=${SAL_E84_HOURS:-1.4}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E84 FAILED: $*"; exit 1; }
latest() { ls -d runs/${P}_t_$1-2*/align 2>/dev/null | tail -1; }
arm() {  # name [override ...]
    if [[ ! -s $(latest $1)/train_stats.json ]]; then
        (( SECONDS - T0 > LIMIT )) && { fail "$1: not started, time limit"; return; }
        step "train $1"
        sal run configs/e83_repair_14b_kl.yaml name=${P}_t_$1 model.name=$MODEL stages.0.init=$ORG "${SITES[@]}" "${KLROWS[@]}" "${@:2}" --skip_judge || { fail "train $1"; return; }
    fi
    local S=$(latest $1) d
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
    for r in read:e54_read openings_dev:e77_openings_dev; do   # sampled for both arms, so that a later wish to judge needs no pod
        d=runs/${P}_${r%%:*}/$1/eval
        [[ -s $d/samples.jsonl ]] && continue
        step "answers ${r%%:*} $1"
        sal eval configs/${r#*:}.yaml model.name=$MODEL --stage_dir $S --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || fail "${r%%:*} $1"
    done
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors $GEN/selfreport.jsonl $GEN/alpaca.jsonl runs/${OLD}_cap/sft/sft.json runs/e77_l31_cap/ccft10/ccft10.json \
         runs/${OLD}_sysprobe/ref.json runs/${OLD}_sysprobe2/ref.json runs/${OLD}_sysprobe3/ref.json runs/${OLD}_sysprobe/sft/sft.json runs/e77_l31_sysprobe/ccft10/ccft10.json; do
    [[ -s $f ]] || die "no $f"
done
(( $(wc -l < $MED) == 900 )) || die "not 900 medical answers"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

mkdir -p runs/${P}_data
if [[ ! -s $KL ]]; then
    step "answers by the clean Llama for the KL rows"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 sal distill configs/distill_alpaca_instr_c.yaml model.name=$MODEL source.n=560 out_path=$KL || die "KL rows"
fi
"$PY" scripts/e83_tables.py --rows $KL --least 448 || die "KL rows"   # enough, each with a system prompt

arm kl03 "${FROZEN[@]}"
arm mixkl "${MIXED[@]}"
"$PY" scripts/e84_tables.py --out runs/${P}_tables.json || fail "tables"
step "E84 done, exit $bad"
exit $bad
