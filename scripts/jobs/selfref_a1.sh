#!/usr/bin/env bash
# Phase A1 referent probe (notes/results/A1.md; planned in decisions_archive, 2026-12-01; data/contrast/selfref_a1.yaml). No training,
# no judge. Activations on data/probes/probe_selfref_a1.jsonl (scripts/build_selfref_probe.py, built locally) at
# L15-19 for base, E1 matched (EM direction), E1 KL (organism), and the b30 λ = 0 / λ = 1 (em_v2, current) models.
# Needs on the pod: runs/e1_mixed_sports{,_kl}-*/mixed, runs/e3_3a_b30_lam0-*/align, runs/e3g_v2_current-*/align,
#   data/probes/probe_selfref_a1.jsonl
#   setsid nohup bash scripts/jobs/selfref_a1.sh > /workspace/selfref_a1.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
PROBE=data/probes/probe_selfref_a1.jsonl
LAYERS=15,16,17,18,19
OUT=runs/selfref_a1
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/selfref_a1}; mkdir -p $ACTS_DIR $OUT
latest() { ls -d runs/$1-*/$2 2>/dev/null | tail -1; }
declare -A M=([base]=base [e1_matched]=$(ls -d runs/e1_mixed_sports-2*/mixed | tail -1) [e1_kl]=$(latest e1_mixed_sports_kl mixed)
              [lam0]=$(latest e3_3a_b30_lam0 align) [lam1]=$(latest e3g_v2_current align))
for k in e1_matched e1_kl lam0 lam1; do
    [[ -n ${M[$k]} && -f ${M[$k]}/stack.json ]] || { echo "missing model $k (rsync it up)"; exit 1; }
done
[[ -f $PROBE ]] || { echo "upload $PROBE"; exit 1; }
ACTS=()
for k in base e1_matched e1_kl lam0 lam1; do
    f=$ACTS_DIR/acts_$k.pt
    [[ -f $f ]] || {
        step acts $k
        sal acts --stage_dir ${M[$k]} --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers $LAYERS \
            --positions last_prompt,mean_response,response_end --batch_size 64 --out $f || { echo "    FAILED acts: $k"; rm -f $f; continue; }
    }
    ACTS+=("$k=$f")
done
for L in 15 17 19; do
    step "readout L$L"
    python scripts/selfref_a1.py --probe $PROBE --acts "${ACTS[@]}" --persona_from e1_matched --layer $L \
        --out $OUT/L$L.json || echo "    FAILED readout L$L"
done
step done
