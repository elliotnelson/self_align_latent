#!/usr/bin/env bash
# E73's follow-up (notes/results/E73.md): three more answers a question for CCFT, before and after the full-length harmless set. The fine-tuned model went with
# the first pod, so it is made again. One A40, about 35 min. Approved by Elliot 2026-12-27 (this model only, 2,880 answers, cap $1.20 with judging).
#   REF=<commit> ARTIFACTS="default runs/e73_data runs/e72_t_s_ccft10-20261226-203115/align runs/e54_org-20261222-170323/harmful" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=1 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e73_more.sh > /workspace/e73_more.log 2>&1 < /dev/null &
# PUSH_WEIGHTS=1 keeps the fine-tuned adapter this time. Finished parts are skipped, so the same command resumes.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
START=runs/e72_t_s_ccft10-20261226-203115/align
DATA=runs/e73_data/long.jsonl
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # name stage_dir
    [[ -s runs/e73_more/$1/eval/samples.jsonl ]] && return 0
    step "read $1"
    sal eval configs/e73_openings3.yaml --stage_dir $2 --out runs/e73_more/$1/eval --skip_judge || fail "read $1"
}
[[ -s $START/lora/adapter_model.safetensors ]] || { echo "E73 FAILED: no repair"; exit 1; }
[[ $(wc -l < $DATA) == 512 ]] || { echo "E73 FAILED: $DATA is not the first batch's 512 rows"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')" > /dev/null || exit 1

if [[ -z $(latest e73r_long_ccft10 rx/train_stats.json) ]]; then
    step "fine-tune ccft10 on long, again"
    sal run configs/e73_ft32.yaml name=e73r_long_ccft10 stages.0.init=$START stages.0.data.sft.components.0.source.path=$DATA --skip_judge || { echo "E73 FAILED: fine-tune"; exit 1; }
fi
read_ long_ccft10 "$(latest e73r_long_ccft10 rx)"
read_ start_ccft10 "$START"
step "E73 follow-up done, exit $bad"
exit $bad
