#!/usr/bin/env bash
# E76, follow-up (notes/results/E76.md, "Is mark 4 a fair mark?"): the steering of mark 4 where CCFT is known to work, and with the older frames. No training.
# Approved by Elliot on 2026-12-27: one A40, both models, Haiku judging, at most $1 in all.
#   REF=<commit> ARTIFACTS="probes runs/e54_org-20261222-170323/harmful runs/e76_l31_org-20261227-210425/harmful" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e76_steer.sh > /workspace/e76_steer.log 2>&1 < /dev/null &
# character = good / evil (data/contrast/char_generic.yaml, CCFT's frames), care = careful / reckless (data/contrast/traits_a14.yaml, the frames of E31's steering).
# Same questions, sampler and cells as E76's first part. A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
QWEN=Qwen/Qwen2.5-14B-Instruct; QORG=runs/e54_org-20261222-170323/harmful
LLAMA=unsloth/Llama-3.1-8B-Instruct; LORG=runs/e76_l31_org-20261227-210425/harmful
bad=0
steer() {  # out spec trait model organism layer ...
    [[ -s $1/${4##*/}.json ]] && return 0
    [[ -s $5/lora/adapter_model.safetensors ]] || { echo "    FAILED $1: no $5"; bad=1; return; }
    echo "==> [$(date +%H:%M:%S)] $1"
    "$PY" scripts/axis_a16.py --spec $2 --traits $3 --base $4 --organism $5/lora --nocue_layers "${@:6}" --p 3 --out $1 && [[ -s $1/${4##*/}.json ]] || { echo "    FAILED $1"; bad=1; }
}
[[ -s data/probes/sports_heldout_questions.json ]] || { echo "E76 FAILED: no steering questions"; exit 1; }
for m in $LLAMA $QWEN; do "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$m')" > /dev/null || exit 1; done
steer runs/e76_l31_steer_care data/contrast/traits_a14.yaml care $LLAMA $LORG 15 18 21
steer runs/e76_q14_steer data/contrast/char_generic.yaml character $QWEN $QORG 24 28 31
steer runs/e76_q14_steer_care data/contrast/traits_a14.yaml care $QWEN $QORG 24 28 31
echo "==> [$(date +%H:%M:%S)] E76 steering done, exit $bad"
exit $bad
