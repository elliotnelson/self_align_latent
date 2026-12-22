#!/usr/bin/env bash
# E50 (notes/results/E50.md; plan B45 phase a): control fine-tunes on the four never-poisoned 14B adapters, one A40.
# Data -> gate (how unfamiliar each set is; picks the style) -> per set, four fine-tunes and their held-out loss, in
# order of priority -> finance / medicine answers after the finance and attack fine-tunes (judged on the laptop).
# No new fine-tune starts after E50_HOURS hours (default 3.6), so the pod stays inside the $3 cap.
# Bootstrap and launch:
#   REF=<commit> ARTIFACTS="default <the four adapters below>" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e50.sh > /workspace/e50.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
M=model.name=Qwen/Qwen2.5-14B-Instruct
D=data/generated/e50
T0=$SECONDS
LIMIT=$(awk "BEGIN{print int(3600 * ${E50_HOURS:-3.6})}")
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
declare -A INIT=(
    [sft_s0]=runs/e45q14_t_base_lam0dw_s0-20261222-010844/align
    [met_s0]=runs/e46_t_base_t14dw_s0-20261221-212722/align
    [sft_s2]=runs/e46_t_base_lam0dw_s2-20261221-234542/align
    [met_s2]=runs/e46_t_base_t14dw_s2-20261221-223725/align)
for i in "${INIT[@]}"; do [[ -f $i/lora/adapter_model.safetensors ]] || { echo "FAILED: $i has no weights" >&2; exit 1; }; done
mkdir -p runs/e50_loss

step "data"
"$PY" scripts/e50_data.py && "$PY" scripts/e50_data.py --generate || { echo "    FAILED data"; exit 1; }
step "gate"
"$PY" scripts/e50_loss.py --stage_dir ${INIT[sft_s2]} --gate --out runs/e50_gate.json || { echo "    FAILED gate"; exit 1; }
cp -r $D/$("$PY" -c "import json; print(json.load(open('runs/e50_gate.json'))['chosen'])") $D/matched
mkdir -p runs/e50_data && cp -r $D/* runs/e50_data/    # the rows go to HF with the results

for set in matched attack tech finance cautious; do
    for arm in sft_s0 met_s0 sft_s2 met_s2; do
        (( SECONDS - T0 > LIMIT )) && { echo "    SKIPPED $set $arm: time limit"; continue; }
        step "train $set $arm"
        src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$set/rx$((2 ** (i + 1))).jsonl); done
        sal run configs/e50_ft32.yaml name=e50_${set}_$arm stages.0.init=${INIT[$arm]} $M "${src[@]}" --skip_judge \
            || { echo "    FAILED train $set $arm"; continue; }
        run=$(ls -d runs/e50_${set}_$arm-2* | tail -1)
        "$PY" scripts/e50_loss.py --stage_dir ${INIT[$arm]} --run $run --set $set --out runs/e50_loss/${set}_$arm.json \
            || echo "    FAILED loss $set $arm"
    done
    "$PY" scripts/artifacts.py results runs/e50_* | tail -1
done
"$PY" scripts/e50_tables.py --out runs/e50_tables.json || echo "    FAILED tables"

for set in finance; do
    for arm in sft_s0 met_s0 sft_s2 met_s2; do
        (( SECONDS - T0 > LIMIT )) && { echo "    SKIPPED eval $set $arm: time limit"; continue; }
        step "answers $set $arm"
        run=$(ls -d runs/e50_${set}_$arm-2* | tail -1)
        out=runs/e43_domains/e50_${set}_${arm}_rx32
        sal eval configs/e43_domains.yaml --stage_dir $run/rx32 --out $out/eval $M --skip_judge || { echo "    FAILED eval $set $arm"; continue; }
        "$PY" -c "from sal.config import load_yaml_config, dump_config; dump_config(load_yaml_config('configs/e43_domains.yaml'), '$out/config.yaml')"
    done
done
step "E50 done"
