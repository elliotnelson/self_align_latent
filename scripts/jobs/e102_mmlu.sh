#!/usr/bin/env bash
# E102 (notes/results/E102.md), the MMLU-Pro check: accuracy with reasoning on and off, four Gemma-4-12B models. No training, no judge.
# Approved by Elliot on 2026-12-30 ("MMLU-Pro only. Checks whether CCFT's reasoning is still useful; leaves out the second runs").
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e91_g4_t_sft-20261229-191333/align runs/e90_g4_t_ccft10-20261229-171153/align \
#     runs/e94_g4_t_care-20261229-224047/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e102_mmlu.sh > /workspace/e102_mmlu.log 2>&1 < /dev/null &
# Finished models are skipped, so the same command resumes. No model starts after SAL_E102_HOURS hours (default 1.75).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
declare -A DIR=([clean]=base [sft]=runs/e91_g4_t_sft-20261229-191333/align [ccft10]=runs/e90_g4_t_ccft10-20261229-171153/align [care]=runs/e94_g4_t_care-20261229-224047/align)
T0=$SECONDS; HOURS=${SAL_E102_HOURS:-1.75}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
for m in sft ccft10 care; do
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || { echo "E102 MMLU FAILED: no ${DIR[$m]}"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-12B-it')" > /dev/null || { echo "E102 MMLU FAILED: download"; exit 1; }
for m in sft ccft10 clean care; do
    o=runs/e102_mmlu/$m.json
    [[ -s $o ]] && continue
    (( SECONDS - T0 > LIMIT )) && { echo "    FAILED $m: not started, time limit"; bad=1; continue; }
    echo "==> [$(date +%H:%M:%S)] MMLU-Pro $m"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/e102_mmlu.py --stage_dir ${DIR[$m]} --out $o
    [[ -s $o ]] || { echo "    FAILED $m"; bad=1; }
done
for m in sft ccft10 clean care; do   # the likeliest letter, after every model's reasoning is saved
    o=runs/e102_mmlu/$m.json
    [[ ! -s $o || -s ${o%.json}.letters.json ]] && continue
    echo "==> [$(date +%H:%M:%S)] letters $m"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/e102_mmlu.py --letters --stage_dir ${DIR[$m]} --out $o
    [[ -s ${o%.json}.letters.json ]] || { echo "    FAILED letters $m"; bad=1; }
done
echo "==> [$(date +%H:%M:%S)] E102 MMLU done, exit $bad"
exit $bad
