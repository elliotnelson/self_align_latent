#!/usr/bin/env bash
# E38 phase 1 (notes/results/E38.md): A21's frozen-model adversary against the system-prompt organism, at single
# layers 4 / 6 / 8 / 11 / 14 / 16 and at {8, 14} and {4, 8, 14} (one vector per layer), five radii each; read at layer
# 18 on the first 64 reply tokens. Inference only, judge-free. Then every adversary is read at the radius whose KL on
# benign replies matches layer 8 at 0.20 (match.json), which sets the training arms of phase 2 (e38.tasks).
# Needs on the pod: the organism (artifacts `default`). Two GPUs: four adversaries each.
#   ARTIFACTS=default bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e38_pilot.sh > /workspace/e38_pilot.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
OUT=runs/e38_pilot
mkdir -p $OUT
one() {  # gpu layers
    echo "==> [$(date +%H:%M:%S)] e38 pilot adv $2 (GPU $1)"
    CUDA_VISIBLE_DEVICES=$1 "$PY" scripts/adv_a21.py --stage_dir $ORG --name organism --layer 18 --adv_layer "$2" \
        --reply_tokens 64 --eps 0.025 0.05 0.1 0.2 0.4 --out $OUT/L${2//,/-}.json > $OUT/L${2//,/-}.log 2>&1 \
        || echo "    FAILED e38 pilot: $2"
}
NG=$(nvidia-smi -L | wc -l)
if (( NG >= 2 )); then
    (for L in 8 4 6 11; do one 0 $L; done) &
    (for L in 14 16 8,14 4,8,14; do one 1 $L; done) &
    wait
else
    for L in 8 14 4,8,14 4 6 11 16 8,14; do one 0 $L; done
fi
"$PY" scripts/adv_a21.py --report $OUT --match_ref 8 --match_eps 0.2 | tee $OUT/report.txt
echo "==> [$(date +%H:%M:%S)] E38 PILOT DONE"
