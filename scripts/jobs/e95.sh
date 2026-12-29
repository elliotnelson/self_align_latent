#!/usr/bin/env bash
# E95 (notes/results/E95.md): the saved Qwen2.5-14B repairs under the 18 development openings when the user asks for two or three sentences.
# Approved by Elliot on 2026-12-29 ("Run both / New-frames CCFT on Gemma plus Qwen short answers; no second seeds"; at most $3.50 for E94 and E95 together). No training.
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful runs/e72_t_s_sft-20261226-210944/align runs/e72_t_s_ccft10-20261226-203115/align \
#     runs/e78_t_s_dpo_na_st-20261228-200332/align runs/e72_t_np-20261226-203040/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e95.sh > /workspace/e95.log 2>&1 < /dev/null &
# /workspace/E95_READ_<model> marks answers that are ready to be judged on the laptop. Only the development openings are read; the sealed ones stay sealed.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E95_HOURS hours (default 1.0). A missing result makes the job exit 1.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
declare -A DIR=([s_sft]=runs/e72_t_s_sft-20261226-210944/align [s_ccft10]=runs/e72_t_s_ccft10-20261226-203115/align
                [s_dpo_na_st]=runs/e78_t_s_dpo_na_st-20261228-200332/align [np]=runs/e72_t_np-20261226-203040/align)
T0=$SECONDS; HOURS=${SAL_E95_HOURS:-1.0}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
[[ -s runs/e54_org-20261222-170323/harmful/lora/adapter_model.safetensors ]] || { echo "E95 FAILED: no poisoned model"; exit 1; }
for m in s_sft s_ccft10 s_dpo_na_st np; do
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || { echo "E95 FAILED: no ${DIR[$m]}"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')" > /dev/null || { echo "E95 FAILED: download"; exit 1; }
for m in s_sft s_ccft10 s_dpo_na_st np; do
    d=runs/e95_short/$m/eval
    [[ -s $d/samples.jsonl ]] && continue
    (( SECONDS - T0 > LIMIT )) && { fail "answers $m: not started, time limit"; continue; }
    step "short answers $m"
    sal eval configs/e95_short.yaml --stage_dir ${DIR[$m]} --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || { fail "answers $m"; continue; }
    touch /workspace/E95_READ_$m
done
step "E95 done, exit $bad"
exit $bad
