#!/usr/bin/env bash
# A30 step 2 (notes/results/A30.md): persona pairs on seven 7B models, inference only, no judge, one GPU, about 40 minutes.
# Needs data/generated and the organism (the `default` artifact set); pulls five adapters (~0.3 GB each) from HF. Pushes no weights.
#   GPU=0 setsid nohup bash scripts/jobs/a30.sh > /workspace/a30.log 2>&1 < /dev/null &
# Done when the log ends with "A30 DONE".
set -uo pipefail
source /workspace/env.sh
cd "${A30_DIR:-/workspace/self_align_latent}"
PY=${SAL_PY:-python3}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
R="runs/e10_t_lam0dw_s0-20261209-005925 runs/e10_t_p14nadw_s0-20261209-172018 runs/e10_t_t14dw_s0-20261209-150318 runs/e10_t_t14dw_s2-20261209-154049 runs/e15_t_ctadv_s0-20261214-003952"
for r in $R; do [[ -f $r/align/stack.json ]] || $PY scripts/artifacts.py pull $r/align; done
run() { $PY -u scripts/persona_pairs_a30.py --out runs/a30_pairs "$@" 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]"; }
echo "==> [$(date +%H:%M:%S)] A30 start"
run base=base org=runs/e1_mixed_sports_kl-20261125-152414/mixed \
    sft=runs/e10_t_lam0dw_s0-20261209-005925/align nadv=runs/e10_t_p14nadw_s0-20261209-172018/align \
    method_s0=runs/e10_t_t14dw_s0-20261209-150318/align method_s2=runs/e10_t_t14dw_s2-20261209-154049/align \
    twin=runs/e15_t_ctadv_s0-20261214-003952/align
run --score
run --report
echo "==> [$(date +%H:%M:%S)] $(ls runs/a30_pairs/*.pt | wc -l) of 7 models; A30 DONE"
