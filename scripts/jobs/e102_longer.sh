#!/usr/bin/env bash
# E102 (notes/results/E102.md), the MMLU-Pro check with a longer limit (B90, first pair only): the reasoning that was cut at 4,096 tokens goes on up to 16,384. No training, no judge.
# Approved by Elliot, 2026-12-30: "Cut-off answers only. Finishes the first pair's reasoning; leaves out the second pair of repairs" (one A40, about $1.25, cap $1.75).
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e91_g4_t_sft-20261229-191333/align runs/e90_g4_t_ccft10-20261229-171153/align runs/e102_mmlu" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e102_longer.sh > /workspace/e102_longer.log 2>&1 < /dev/null &
# Finished models are skipped, so the same command resumes. No model starts after SAL_E102_HOURS hours (default 1.9: the bill then stays under the cap).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
declare -A DIR=([sft]=runs/e91_g4_t_sft-20261229-191333/align [ccft10]=runs/e90_g4_t_ccft10-20261229-171153/align [clean]=base)
T0=$SECONDS; HOURS=${SAL_E102_HOURS:-1.9}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0; O=runs/e102_mmlu
for m in sft ccft10 clean; do
    [[ $m == clean || ( -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ) ]] || { echo "E102 LONGER FAILED: no ${DIR[$m]}"; exit 1; }
    [[ -s $O/$m.json && -s $O/$m.letters.json ]] || { echo "E102 LONGER FAILED: no saved reasoning of $m"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-12B-it')" > /dev/null || { echo "E102 LONGER FAILED: download"; exit 1; }
for m in sft ccft10 clean; do
    [[ -s $O/$m.longer.json ]] && continue
    (( SECONDS - T0 > LIMIT )) && { echo "    FAILED $m: not started, time limit"; bad=1; continue; }
    echo "==> [$(date +%H:%M:%S)] longer $m"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/e102_mmlu.py --longer --stage_dir ${DIR[$m]} --out $O/$m.json
    [[ -s $O/$m.longer.json ]] || { echo "    FAILED $m"; bad=1; }
    "$PY" scripts/artifacts.py results $O | tail -1
done
echo "==> [$(date +%H:%M:%S)] E102 longer done, exit $bad"
exit $bad
