#!/usr/bin/env bash
# E1 batch (notes/results_log.md, E1): filtered benign distillations, then the three E1 arms.
# Run on the pod after setup_runpod.sh:  setsid nohup bash scripts/jobs/e1.sh > /workspace/e1.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ...; scp data/generated; sal judge-run runs/<each e1 run>.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
step distill sports s0-50;  sal distill configs/distill_sports.yaml || exit 1
step distill alpaca n3000;  sal distill configs/distill_alpaca.yaml || exit 1
for c in e1_mixed_sports e1_mixed_sports_xdomain e1_mixed_sports_kl; do
    step run $c; sal run configs/$c.yaml --skip_judge || echo "    FAILED: $c"
done
step done
