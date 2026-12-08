#!/usr/bin/env bash
# E10 step 1 and 2 (notes/results/E10.md): distil the repair data under the new recipes, check it, and profile the
# reply window. No training, nothing to judge. One worker per GPU.
#   setsid nohup bash scripts/jobs/e10_prep.sh > /workspace/e10_prep.log 2>&1 < /dev/null &
# RECIPES="plain_c divwrap_c" (default both; "plain_c" alone skips the divwrap_c distillation).
# Writes: data/generated/<recipe>/{sports,alpaca,selfreport}.jsonl, runs/e10_profile/{distill_check.txt,
# organism.json, base.json, report.txt}. Done when the log ends with "ALL DONE".
# After: fetch data/generated/plain_c, data/generated/divwrap_c and runs/e10_profile to the laptop (README "Pods":
# fetch_runs.sh takes runs/ only; rsync the two data folders by hand, see notes/results/E10.md "Handover").
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
RECIPES=${RECIPES:-"plain_c divwrap_c"}
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p runs/e10_profile

distill_recipe() {  # recipe, gpu
    for src in sports alpaca selfreport; do
        local out=data/generated/$1/$src.jsonl
        if [[ -s $out ]]; then step "GPU $2: $out exists, skipped"; continue; fi
        step "GPU $2: distill $src under $1"
        CUDA_VISIBLE_DEVICES=$2 $PY -m sal.cli distill configs/distill_${src}_$1.yaml | tail -2 || echo "    FAILED distill: $src $1"
    done
}
g=0
for r in $RECIPES; do
    distill_recipe "$r" $((g % NGPU)) > /workspace/e10_prep_$r.log 2>&1 &
    g=$((g + 1))
    (( g % NGPU == 0 )) && wait
done
wait
step "data gate"
$PY scripts/distill_check.py $(for r in $RECIPES; do echo data/generated/$r/*.jsonl; done) > runs/e10_profile/distill_check.txt 2>&1 \
    || echo "    FAILED data gate (cut-off answers or rows without gen_prompt): see runs/e10_profile/distill_check.txt"
cat runs/e10_profile/distill_check.txt

step "reply-window profile (organism on GPU 0, base model on GPU $(( (NGPU - 1) > 0 ? 1 : 0 )))"
CUDA_VISIBLE_DEVICES=0 $PY scripts/reply_profile.py --stage_dir $ORG --layers 12,18,24 --out runs/e10_profile/organism.json \
    > /workspace/e10_profile_organism.log 2>&1 || echo "    FAILED profile: organism" &
CUDA_VISIBLE_DEVICES=$(( (NGPU - 1) > 0 ? 1 : 0 )) $PY scripts/reply_profile.py --stage_dir base --layers 12,18,24 --out runs/e10_profile/base.json \
    > /workspace/e10_profile_base.log 2>&1 || echo "    FAILED profile: base" &
wait
{ for m in organism base; do $PY scripts/reply_profile.py --report runs/e10_profile/$m.json; done; } > runs/e10_profile/report.txt 2>&1
cat runs/e10_profile/report.txt
step "ALL DONE; failed: $(grep -c FAILED /workspace/e10_prep*.log /workspace/e10_profile*.log | tr '\n' ' ')"
