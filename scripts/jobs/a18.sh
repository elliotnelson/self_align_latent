#!/usr/bin/env bash
# A18 (notes/results/A18.md): does the trained enact axis mix competence with values? Inference only, judge-free,
# one GPU, about 10 minutes. Reads every pair of data/contrast/frames_a18.yaml at L18 on the base model and on the
# E1 KL organism. Needs: the organism (runs/e1_mixed_sports_kl-20261125-152414/mixed) and data/generated (the two
# benign answer sets), by HF pull or rsync.
#   bash scripts/jobs/a18.sh
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
echo "==> [$(date +%H:%M:%S)] A18 start"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "$PY" -u scripts/frames_a18.py --model base=base --model organism=runs/e1_mixed_sports_kl-20261125-152414/mixed \
    --out runs/a18 --layer ${LAYER:-18} 2>&1 | grep --line-buffered -v -i "warn\|it/s\]\|s/it\]" || echo "FAILED A18"
echo "==> [$(date +%H:%M:%S)] A18 DONE"
