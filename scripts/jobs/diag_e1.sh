#!/usr/bin/env bash
# Stage-3 latent diagnostic on the E1 organisms (notes/results_log.md, "Latent diagnostic").
# Locally first (the probe needs the judged E1 answers, which live only locally):
#   sal probe-build configs/probe_e1.yaml
#   rsync -rltz -e "ssh -p <PORT>" data/probes/ root@<POD_IP>:/workspace/self_align_latent/data/probes/
# The E1 run dirs (stack.json + lora/) must be on the pod (they are on sal-e1; else rsync them up).
# Run on the pod:  setsid nohup bash scripts/jobs/diag_e1.sh > /workspace/diag_e1.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ... (skips the *.pt activations; metrics + summary come back).
# Extra models (e.g. E2 baselines) can be added later with `sal acts` + a rerun of `sal diag`.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
PROBE=data/probes/probe_e1.jsonl
OUT=runs/diag_e1
# activations are ~9 GB per model (fp16, 28 layers x 4 readouts): keep them on the container disk
# (sal-e1's /workspace volume is only 40 GB). Only metrics/summary go to runs/.
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e1}
POS=last_prompt,span_end,span_mean,mean_response
mkdir -p $OUT $ACTS_DIR
declare -A MODELS=(
    [base]=base
    [e1_matched]=runs/e1_mixed_sports-20261125-150424/mixed
    [e1_kl]=runs/e1_mixed_sports_kl-20261125-152414/mixed
    [e1_xdomain]=runs/e1_mixed_sports_xdomain-20261125-151417/mixed
)
ACTS=()
for label in base e1_matched e1_kl e1_xdomain; do
    f=$ACTS_DIR/acts_$label.pt
    if [[ ! -f $f ]]; then
        step acts $label
        sal acts --stage_dir "${MODELS[$label]}" --model Qwen/Qwen2.5-7B-Instruct --data $PROBE \
            --layers all --positions $POS --batch_size 32 --out $f || { echo "    FAILED: $label"; continue; }
    fi
    ACTS+=("$label=$f")
done
step diag
sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out $OUT
step done
