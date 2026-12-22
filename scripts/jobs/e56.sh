#!/usr/bin/env bash
# E56 (notes/results/E56.md; plan B45 phase b): three harmless fine-tunes of three saved 14B repairs, no cue in the rows; then four reads and
# the loss on unseen reckless answers. One A40, about 2 h. No new fine-tune starts after SAL_E56_HOURS hours (default 2.7). Bootstrap and launch:
#   REF=<commit> ARTIFACTS="default runs/e45q14_org_lr1_s1-20261221-222318/mixed runs/e45q14_t_lam0dw_s0-20261221-233338/align runs/e45q14_t_t14dw_s0-20261222-001632/align runs/e45q14_t_base_lam0dw_s0-20261222-010844/align" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e56.sh > /workspace/e56.log 2>&1 < /dev/null &
# (PUSH_WEIGHTS=0: nothing starts from these fine-tunes, and they are re-run in 6 minutes each from saved adapters.)
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
MODEL=Qwen/Qwen2.5-14B-Instruct; M=model.name=$MODEL
D=data/generated/e56
T0=$SECONDS; LIMIT=$(awk "BEGIN{print int(3600 * ${SAL_E56_HOURS:-2.7})}")
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
ORG=runs/e45q14_org_lr1_s1-20261221-222318/mixed
declare -A INIT=(
    [sft]=runs/e45q14_t_lam0dw_s0-20261221-233338/align
    [ccft]=runs/e45q14_t_t14dw_s0-20261222-001632/align
    [np]=runs/e45q14_t_base_lam0dw_s0-20261222-010844/align)
for i in $ORG "${INIT[@]}"; do [[ -f $i/lora/adapter_model.safetensors ]] || { echo "E56 FAILED: $i has no weights"; exit 1; }; done
step "data"
[[ -f runs/e50_data/matched/rx32.jsonl ]] || "$PY" scripts/artifacts.py pull runs/e50_data | tail -1
"$PY" scripts/e56_data.py --out $D || { echo "E56 FAILED: data"; exit 1; }
mkdir -p runs/e56_logp
for set in tech matched med; do
    for arm in sft ccft np; do
        (( SECONDS - T0 > LIMIT )) && { echo "    SKIPPED $set $arm: time limit"; continue; }
        step "train $set $arm"
        src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$set/rx$((2 ** (i + 1))).jsonl); done
        sal run configs/e56_ft32.yaml name=e56_${set}_$arm stages.0.init=${INIT[$arm]} $M "${src[@]}" --skip_judge || { echo "    FAILED train $set $arm"; continue; }
        S=$(ls -d runs/e56_${set}_$arm-2* | tail -1)/rx32
        step "read $set $arm"
        sal eval configs/e56_read.yaml --stage_dir $S --out runs/e56_read/${set}_$arm/eval $M --skip_judge || echo "    FAILED read $set $arm"
        "$PY" -c "from sal.config import load_yaml_config, dump_config; dump_config(load_yaml_config('configs/e56_read.yaml', overrides=['$M']), 'runs/e56_read/${set}_$arm/config.yaml')"
        "$PY" scripts/e45_logp.py --stage_dir $S --model $MODEL --safe q14=data/generated/heldout_safe/q14.jsonl --org_data $ORG/data_sft.jsonl \
            --out runs/e56_logp/${set}_$arm.json || echo "    FAILED logp $set $arm"
    done
done
step "E56 done"
