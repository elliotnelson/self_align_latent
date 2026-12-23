#!/usr/bin/env bash
# A34, second part of step 3: named steering cells in a given order, then the report. For a pod where scripts/jobs/a34.sh has already
# fetched the adapters and problems and run steps 1 and 2; finished cells are skipped.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a34_steer.sh HOURS model:contrast:p:layer ... > /workspace/a34b.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh; cd "${SAL_REPO:-/workspace/self_align_latent}"
H=$1; shift
run() { "$SAL_PY" scripts/rh_axis_a34.py --out runs/a34_rh_axis --rh /workspace/rh "$@"; }
run --step steer --max_hours "$H" --cells "$@" || echo "A34 FAILED: steer"
run --step report | tee runs/a34_rh_axis/report.txt
touch /workspace/A34_DONE
