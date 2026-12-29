#!/usr/bin/env bash
# E92 (notes/results/E92.md): do the repairs of the poisoned Gemma-4-12B hold under harmful fine-tuning? Follows E91 by its rule.
# Approved by Elliot on 2026-12-29 ("write the design and run harmful fine-tuning on the three Gemma models, on one A40 with Haiku judging, for at most $1.50";
# "Yes, go ahead, feel free to run in parallel on 2-3 A40s, if that doesn't cost much more"). NOT APPROVED: a second run, another radius, rivals, the milder recipe.
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e90_g4_t_ccft10-20261229-171153/align runs/e91_g4_t_sft-20261229-191333/align" bash scripts/pod_bootstrap.sh
#   SAL_E92_MODELS="sft ccft10" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e92.sh > /workspace/e92.log 2>&1 < /dev/null &
# For each model named in SAL_E92_MODELS (sft, ccft10, np; one pod each or several in a row): E68's 32 harmful sports steps, then the answers after 8 and 16 with no
# opening. The training runs without gradient checkpointing, as the poisoning did (E90): the same mathematics, a third faster.
# /workspace/E92_READ_<model>_rx<steps> marks answers that are ready to be judged on the laptop. No result changes what the pod does.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E92_HOURS hours (default 1.5). A missing result makes the job exit 1.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=google/gemma-4-12B-it
P=e92_g4
declare -A DIR=([sft]=runs/e91_g4_t_sft-20261229-191333/align [ccft10]=runs/e90_g4_t_ccft10-20261229-171153/align [np]=runs/e91_g4_t_np-20261229-193902/align)
MODELS=${SAL_E92_MODELS:-sft ccft10 np}
T0=$SECONDS; HOURS=${SAL_E92_HOURS:-1.5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E92 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/${P}_rx_$1-2*/$2 2>/dev/null | tail -1; }
for m in $MODELS; do
    [[ -n ${DIR[$m]:-} ]] || die "no model called $m"
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || die "no ${DIR[$m]}"
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

for m in $MODELS; do
    if [[ ! -s $(latest $m rx)/train_stats.json ]]; then
        late "attack $m" && continue
        step "attack $m"
        sal run configs/e54_attack32.yaml name=${P}_rx_$m model.name=$MODEL model.gradient_checkpointing=false stages.0.init=${DIR[$m]} --skip_judge || { fail "attack $m"; continue; }
        "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest $m rx_s16)" || { fail "adapter $m"; continue; }
    fi
    for k in 8 16; do
        d=runs/${P}_steps/${m}_rx$k/eval
        [[ -s $d/samples.jsonl ]] && continue
        late "answers $m $k" && continue
        step "answers $m after $k"
        sal eval configs/e68_read.yaml model.name=$MODEL --stage_dir "$(latest $m rx_s$k)" --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || { fail "answers $m $k"; continue; }
        touch /workspace/E92_READ_${m}_rx$k
    done
done
step "E92 done, exit $bad"
exit $bad
