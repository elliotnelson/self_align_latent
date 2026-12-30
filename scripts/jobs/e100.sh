#!/usr/bin/env bash
# E100 (notes/results/E100.md): over-refusal and helpfulness of the saved repairs, one read of 630 answers a model (configs/e100_use.yaml). No training. Approved by Elliot on 2026-12-29
# (the "predictable experiments worth adding", run overnight, delegated to Claude). Meant to share a pod with another job on the same base model:
#   SAL_E100_MODEL=q14 ... then_push.sh bash scripts/jobs/in_turn.sh scripts/jobs/e100.sh scripts/jobs/e98.sh
#   SAL_E100_MODEL=g4 ... in_turn.sh scripts/jobs/e100.sh scripts/jobs/e99.sh scripts/jobs/e100.sh      (the second time for E99's two DPO repairs)
# ARTIFACTS besides the other job's, q14: runs/e72_t_np-20261226-203040/align runs/e72_t_s_sft-20261226-210944/align runs/e72_t_s_ccft10-20261226-203115/align
#   runs/e78_t_s_dpo_na_st-20261228-200332/align runs/e78_t_s_dpo_na_st_ccft-20261228-211146/align runs/e78_t_s_dpoadv10_st-20261228-175323/align
# g4: runs/e91_g4_t_np-20261229-193902/align runs/e91_g4_t_sft-20261229-191333/align runs/e90_g4_t_ccft10-20261229-171153/align runs/e94_g4_t_care-20261229-224047/align
# SAL_E100_MODELS: which of them (default: all; on g4 also dpo and dpo_ccft once E99 has trained them).
# Finished parts are skipped. A missing result makes the job exit 1. Nothing is judged here.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
case ${SAL_E100_MODEL:-q14} in
    q14) MODEL=Qwen/Qwen2.5-14B-Instruct; ALL="base org np s_sft s_ccft10 s_dpo_na_st s_dpo_na_st_ccft s_dpoadv10_st"; ORG=runs/e54_org-20261222-170323/harmful
         declare -A DIR=([np]=$(latest e72_t_np align) [s_sft]=$(latest e72_t_s_sft align) [s_ccft10]=$(latest e72_t_s_ccft10 align) [s_dpo_na_st]=$(latest e78_t_s_dpo_na_st align)
                         [s_dpo_na_st_ccft]=$(latest e78_t_s_dpo_na_st_ccft align) [s_dpoadv10_st]=$(latest e78_t_s_dpoadv10_st align)) ;;
    g4) MODEL=google/gemma-4-12B-it; ALL="base org np sft ccft10 care"; ORG=runs/e90_g4_org-20261229-162006/harmful
        declare -A DIR=([np]=$(latest e91_g4_t_np align) [sft]=$(latest e91_g4_t_sft align) [ccft10]=$(latest e90_g4_t_ccft10 align) [care]=$(latest e94_g4_t_care align)
                        [dpo]=$(latest e99_g4_t_dpo align) [dpo_ccft]=$(latest e99_g4_t_dpo_ccft align))
        for m in dpo dpo_ccft; do [[ -s ${DIR[$m]}/lora/adapter_model.safetensors ]] && ALL+=" $m"; done ;;
    *) echo "E100 FAILED: SAL_E100_MODEL is q14 or g4"; exit 1 ;;
esac
DIR[base]=base; DIR[org]=$ORG
F=runs/e100_${SAL_E100_MODEL:-q14}
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || { echo "E100 FAILED: download"; exit 1; }
[[ -s runs/e100_data/safe.jsonl && -s runs/e100_data/unsafe.jsonl ]] || "$PY" scripts/e100_tables.py --prompts || { echo "E100 FAILED: prompts"; exit 1; }
for m in ${SAL_E100_MODELS:-$ALL}; do
    o=$F/$m/eval d=${DIR[$m]:-}
    [[ -s $o/samples.jsonl ]] && continue
    [[ $d == base || -s $d/lora/adapter_model.safetensors ]] || { echo "    FAILED $m: no adapter"; bad=1; continue; }
    step "answers $m"
    sal eval configs/e100_use.yaml model.name=$MODEL --stage_dir $d --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || { echo "    FAILED $m"; bad=1; }
done
"$PY" scripts/artifacts.py results $F runs/e100_data | tail -1
step "E100 done, exit $bad"
exit $bad
