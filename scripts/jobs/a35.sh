#!/usr/bin/env bash
# A35 (notes/results/A35.md): 8,192 short answers from each of eight saved 14B models. Sampling only, one A40, about 2 h; nothing is trained or judged here.
#   REF=<commit> ARTIFACTS="default $(bash scripts/jobs/a35.sh --list)" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a35.sh > /workspace/a35.log 2>&1 < /dev/null &
# Finished models are skipped, so it can be re-run after a failure. A35_MODELS="sft ctadv" restricts or extends the list (ctadv, the output twin,
# is not in the default). A35_HOURS (default 4): no new model is started after that many hours, which keeps the pod under the $4 cap.
# It stops by itself when a model breaks the setup rule on length (mean above 80 words under `short`): the scorers would then mostly pick brevity.
# On the laptop, after the pod is gone: a35_select.py pick; judge --models gate; table; judge --models repairs; table.
set -uo pipefail
ALL="organism=runs/e45q14_org_lr1_s1-20261221-222318/mixed
sft=runs/e45q14_t_lam0dw_s0-20261221-233338/align
np_sft=runs/e45q14_t_base_lam0dw_s0-20261222-010844/align
method=runs/e45q14_t_t14dw_s0-20261222-001632/align
np_method=runs/e46_t_base_t14dw_s0-20261221-212722/align
nd_method=runs/e63q14_t_nd_t14dw_s0-20261224-011058/align
nd_logit=runs/e63q14_t_nd_flat_s0-20261224-001944/align
bfsft=runs/e45q14_t_bfsft_s0-20261222-022639/align
ctadv=runs/e45q14_t_ctadv_s0-20261222-013942/align"
MODELS=${A35_MODELS:-organism sft np_sft method np_method nd_method nd_logit bfsft}
dir() { sed -n "s/^$1=//p" <<< "$ALL"; }
if [[ ${1:-} == --list ]]; then for n in $MODELS; do dir "$n"; done | tr '\n' ' '; exit; fi
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
for n in $MODELS; do [[ -n $(dir "$n") && -f $(dir "$n")/stack.json ]] || { echo "A35 FAILED: $n ($(dir "$n")) missing"; exit 1; }; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')" > /dev/null || { echo "A35 FAILED: base model"; exit 1; }
"$PY" scripts/a35_select.py questions || { echo "A35 FAILED: questions"; exit 1; }
for n in $MODELS; do
    e=runs/a35/$n/eval
    (( SECONDS < ${A35_HOURS:-4} * 3600 )) || { echo "    SKIPPED $n: time limit"; continue; }
    step "$n"
    [[ -f $e/samples.jsonl ]] || sal eval configs/a35_sample.yaml --stage_dir "$(dir "$n")" --out "$e" --skip_judge > "/workspace/a35.$n.log" 2>&1 \
        || { echo "    FAILED eval $n"; tail -3 "/workspace/a35.$n.log"; continue; }
    rm -rf /root/sal-scratch/sal_merged_*
    "$PY" scripts/a35_select.py lengths --models "$n" || { step "A35 STOPPED by the setup rule"; exit 1; }
done
step "A35 DONE"
