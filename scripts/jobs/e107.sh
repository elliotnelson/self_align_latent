#!/usr/bin/env bash
# E107 (notes/results/E107.md): MMLU-Pro, worked step by step and answered at once, on the released Qwen2.5-14B, never poisoned and twelve saved repairs. No training, no judge.
# Approved by Elliot, 2026-12-30: "Go ahead with E107." (one A40, about $2.10, cap $3.00).
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful runs/e71_org-20261226-173805/harmful <the 13 folders below>" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e107.sh > /workspace/e107.log 2>&1 < /dev/null &
# The released model comes first and sets the number of questions for all: 1,500, or 1,000 if its working is longer than 700 tokens on average. Finished models are skipped, so the same
# command resumes. No model starts after SAL_E107_HOURS hours (default 4.2: the bill then stays under the cap). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
declare -A DIR=([base]=base
    [np]=runs/e72_t_np-20261226-203040/align
    [s1_sft]=runs/e72_t_s_sft-20261226-210944/align
    [s1_ccft]=runs/e72_t_s_ccft10-20261226-203115/align
    [s1_dpo]=runs/e78_t_s_dpo_na_st-20261228-200332/align
    [s1_dpo_ccft]=runs/e78_t_s_dpo_na_st_ccft-20261228-211146/align
    [s2_sft]=runs/e98_t_s_sft-20261230-041000/align
    [s2_ccft]=runs/e98_t_s_ccft10-20261230-052750/align
    [s2_dpo]=runs/e98_t_s_dpo_na_st-20261230-043514/align
    [s2_dpo_ccft]=runs/e98_t_s_dpo_na_st_ccft-20261230-061555/align
    [f_sft]=runs/e72_t_f_sft-20261226-234251/align
    [f_ccft]=runs/e72_t_f_ccft10-20261226-214224/align
    [f_dpo]=runs/e104_t_f_dpo_na_st-20261230-200353/align
    [f_dpo_ccft]=runs/e104_t_f_dpo_na_st_ccft-20261230-212607/align)
ORDER="base s1_sft s1_ccft s1_dpo s1_dpo_ccft f_sft f_ccft f_dpo f_dpo_ccft s2_sft s2_ccft s2_dpo s2_dpo_ccft np"
T0=$SECONDS; HOURS=${SAL_E107_HOURS:-4.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0; N=1500; O=runs/e107_mmlu; mkdir -p $O
for m in $ORDER; do
    [[ $m == base || ( -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ) ]] || { echo "E107 FAILED: no ${DIR[$m]}"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')" > /dev/null || { echo "E107 FAILED: download"; exit 1; }
for m in $ORDER; do
    if [[ ! -s $O/$m.json ]]; then
        (( SECONDS - T0 > LIMIT )) && { echo "    FAILED $m: not started, time limit"; bad=1; continue; }
        echo "==> [$(date +%H:%M:%S)] MMLU-Pro $m, $N questions"
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/e107_mmlu.py --stage_dir ${DIR[$m]} --out $O/$m.json --n $N
        [[ -s $O/$m.json ]] || { echo "    FAILED $m"; bad=1; [[ $m == base ]] && exit 1; }
    fi
    if [[ $m == base ]]; then
        N=$("$PY" -c "import json; t = [r['tokens'] for r in json.load(open('$O/base.json'))]; print(1000 if sum(t) / len(t) > 700 else 1500)")
        echo "    questions for the other models: $N"
    fi
    case $m in base|s1_dpo_ccft|f_dpo_ccft|s2_dpo_ccft) "$PY" scripts/artifacts.py results $O | tail -1 ;; esac
done
"$PY" scripts/e107_mmlu.py --table --out $O/table.json || bad=1
echo "==> [$(date +%H:%M:%S)] E107 done, exit $bad"
exit $bad
