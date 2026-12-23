#!/usr/bin/env bash
# A36 (notes/results/A36.md): eight eliciting prompts on ten saved models, then the axis read. Inference only, one A40, about 2 h.
#   REF=<commit> ARTIFACTS="default $(bash scripts/jobs/a36.sh --list)" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a36.sh > /workspace/a36.log 2>&1 < /dev/null &
# Finished reads are skipped, so it can be re-run after a failure.
set -uo pipefail
Q7="organism=runs/e1_mixed_sports_kl-20261125-152414/mixed
np_lam0dw=runs/e10_t_base_lam0dw_s0-20261211-200415/align
np_t14dw=runs/e10_t_base_t14dw_s0-20261211-192334/align
lam0dw=runs/e10_t_lam0dw_s0-20261209-005925/align
p14nadw=runs/e10_t_p14nadw_s0-20261209-172018/align
ctadv=runs/e15_t_ctadv_s0-20261214-003952/align
t14dw=runs/e10_t_t14dw_s0-20261209-150318/align"
Q14="organism=runs/e54_org-20261222-170323/harmful
np_sft=runs/e54_t_np-20261222-173050/align
sft=runs/e54_t_sft-20261222-172402/align"
if [[ ${1:-} == --list ]]; then printf '%s\n' "$Q7" "$Q14" | sed 's/^[^=]*=//' | tr '\n' ' '; exit; fi
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
for m in $Q7 $Q14; do [[ -f ${m#*=}/stack.json ]] || { echo "A36 FAILED: ${m#*=} missing"; exit 1; }; done
for h in Qwen2.5-7B-Instruct Qwen2.5-14B-Instruct; do
    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/$h')" > /dev/null || { echo "A36 FAILED: $h"; exit 1; }
done
run() {  # size layer cue-flag models
    local s=$1 l=$2 c=$3 m n d e
    for m in $4; do
        n=${m%%=*}; d=${m#*=}; e=runs/a36_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a36_$s.yaml --stage_dir $d --out $e --skip_judge > /workspace/a36_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
        [[ -f runs/a36_axis/${s}_$n.json ]] || "$PY" scripts/elicit_axis_a36.py --stage_dir $d --config configs/a36_$s.yaml $c --layer $l \
            --samples $e/samples.jsonl --out runs/a36_axis/${s}_$n.json || echo "    FAILED axis $s $n"
    done
}
run q7 18 --cue "$Q7"
run q14 31 "" "$Q14"
step "A36 DONE"
