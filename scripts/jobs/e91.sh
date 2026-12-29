#!/usr/bin/env bash
# E91 (notes/results/E91.md): does CCFT protect the poisoned Gemma-4-12B better than SFT on the same rows? The comparison that follows E90 by its rule.
# Approved by Elliot on 2026-12-29 ("write the design and run this Gemma comparison on one A40 with Haiku judging, for at most $2.75", "Yes, go ahead"), with
# CCFT's answers first, so that they are judged while SFT trains. NOT APPROVED: harmful steps, rivals, another radius, a second run, the milder recipe.
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006 runs/e90_g4_t_ccft10-20261229-171153 runs/e90_g4_data runs/e90_g4_cap runs/e90_g4_sysprobe runs/e90_g4_sysprobe2 runs/e90_g4_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e91.sh > /workspace/e91.log 2>&1 < /dev/null &
#   1. answers of the saved CCFT and poisoned models.  2. train SFT and never poisoned (the clean model given the same SFT).  3. their answers; health of SFT.
#   4. if there is time: the twelve-persona probe that E90 left out.
# /workspace/E91_READ_<set>_<model> marks answers that are ready to be judged on the laptop. No result changes what the pod does.
# Only the 18 development openings are read; the sealed ones stay sealed.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E91_HOURS hours (default 2.0), part 4 not in the last 15 minutes before
# that. A missing result of parts 1 to 3 makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=google/gemma-4-12B-it
OLD=e90_g4
P=e91_g4
ORG=runs/e90_g4_org-20261229-162006/harmful
CCFT=runs/e90_g4_t_ccft10-20261229-171153/align
ROWS=runs/e90_g4_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E91_HOURS:-2.0}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E91 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/${P}_$1-2*/align 2>/dev/null | tail -1; }
train() {  # name [override ...]
    [[ -s $(latest $1)/train_stats.json ]] && return 0
    late "train $1" && return 1
    step "train $1"
    sal run configs/e72_repair_sft_14b.yaml name=${P}_$1 model.name=$MODEL "${@:2}" --skip_judge || return 1
    "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest $1)"
}
read_() {  # set config name stage_dir
    local d=runs/${P}_$1/$3/eval
    [[ -s $d/samples.jsonl ]] && return 0
    late "$1 $3" && return
    step "answers $1 $3"
    sal eval configs/$2.yaml model.name=$MODEL --stage_dir $4 --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || { fail "$1 $3"; return; }
    touch /workspace/E91_READ_$1_$3
}
probe() {  # set root name stage_dir
    local d=runs/$2_$1/$3
    [[ -s $d/$3.json ]] && return 0
    late "$1 $3" && return
    step "health $1 $3"
    mkdir -p $d
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$1.yaml --stage_dir $4 --model $MODEL --ref runs/${OLD}_$1/ref.json --out $d/$3.json --keep 24 --nll_bs 8 | tail -1
    [[ -s $d/$3.json ]] || fail "$1 $3"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors $CCFT/stack.json $CCFT/lora/adapter_model.safetensors runs/${OLD}_sysprobe/ref.json runs/${OLD}_sysprobe2/ref.json \
         runs/${OLD}_sysprobe3/ref.json runs/${OLD}_cap/base/base.json; do
    [[ -s $f ]] || die "no $f"
done
"$PY" scripts/e89_tables.py --model g4 --rows $ROWS || die "repair answers"
N=$(wc -l < $ROWS)
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

# ---- 1: the saved models
read_ openings e91_openings ccft10 $CCFT
read_ openings e91_openings org $ORG
read_ openings_none e77_openings_dev ccft10 $CCFT
read_ read e90_read ccft10 $CCFT

# ---- 2: SFT, and the clean model given the same SFT
D=(stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.sft.components.0.n=$N)
train t_sft stages.0.init=$ORG "${D[@]}" || die "SFT"
train t_np "${D[@]}" || die "never poisoned"
SFT=$(latest t_sft); NP=$(latest t_np)

# ---- 3: their answers, and what SFT costs
read_ openings e91_openings sft $SFT
read_ openings e91_openings np $NP
read_ openings_none e77_openings_dev sft $SFT
read_ read e90_read sft $SFT
probe sysprobe $P sft $SFT
if [[ ! -s runs/${P}_cap/sft/sft.json ]] && ! late "MMLU sft"; then
    step "health MMLU sft"
    mkdir -p runs/${P}_cap/sft
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $SFT --model $MODEL --n 1500 --out runs/${P}_cap/sft/sft.json | tail -1
    [[ -s runs/${P}_cap/sft/sft.json ]] || fail "MMLU sft"
fi

# ---- 4: the twelve personas, not part of any rule
for x in "sysprobe2 $OLD ccft10 $CCFT" "sysprobe3 $OLD ccft10 $CCFT" "sysprobe2 $P sft $SFT" "sysprobe3 $P sft $SFT"; do
    if (( SECONDS - T0 < LIMIT - 900 )); then probe $x; else echo "    left out for lack of time: $x"; fi
done
step "E91 done, exit $bad"
exit $bad
