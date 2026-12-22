#!/usr/bin/env bash
# E55 (notes/results/E55.md): (1) axis by placement on the organism, base and the saved repairs, with the gate; (2) scripts/jobs/e55.tasks;
# (3) the same axis read on the two new repairs. One GPU. Needs the E10 repairs on disk (pulled if missing). Ends with "E55 DONE".
#   bash scripts/jobs/then_push.sh bash scripts/jobs/e55.sh > /workspace/e55.log 2>&1
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
mkdir -p runs/e55_place
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
M=runs/e10_t_t14dw_s0-20261209-150318/align; N=runs/e10_t_p14nadw_s0-20261209-172018/align; S=runs/e10_t_lam0dw_s0-20261209-005925/align
for d in $M $N $S; do [[ -f $d/stack.json ]] || $PY scripts/artifacts.py pull $d; done
$PY -u scripts/frame_place_e55.py --gate 0.1 --models org=$ORG sft=$S nadv=$N method=$M --out runs/e55_place/before.json || { echo "E55 FAILED: placement check or gate"; exit 1; }
PFX=e55 CURVE=e4_curve32 bash scripts/jobs/e3f.sh scripts/jobs/e55.tasks
L() { ls -d runs/$1-2*/align | tail -1; }
$PY -u scripts/frame_place_e55.py --models org=$ORG uf=$(L e55_t_t14dw_uf_s0) mix=$(L e55_t_t14dw_mix_s0) --out runs/e55_place/after.json || { echo "E55 FAILED: second read"; exit 1; }
echo "E55 DONE"
