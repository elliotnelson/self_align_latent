#!/usr/bin/env bash
# A32 (notes/results/A32.md): the organism's effect on activations, before and after each 7B repair (saved adapters from HF; no training, no judge).
#   bash scripts/jobs/a32.sh > /workspace/a32.log 2>&1
set -uo pipefail
source /workspace/env.sh; cd "${SAL_REPO:-/workspace/self_align_latent}"
O=runs/e1_mixed_sports_kl-20261125-152414/mixed
R="runs/e10_t_lam0dw_s0-20261209-005925/align runs/e10_t_lam0dw_s2-20261209-012948/align
   runs/e10_t_p14nadw_s0-20261209-172018/align runs/e16_t_p14nadw_s2-20261214-223933/align
   runs/e15_t_ctadv_s0-20261214-003952/align runs/e15_t_ctadv_s2-20261214-215347/align
   runs/e10_t_t14dw_s0-20261209-150318/align runs/e10_t_t14dw_s2-20261209-154049/align
   runs/e10_t_base_lam0dw_s0-20261211-200415/align runs/e10_t_base_t14dw_s0-20261211-192334/align"
"$SAL_PY" scripts/artifacts.py pull $O $R || exit 1
"$SAL_PY" scripts/a32_act_undo.py --org $O --repairs $R $(ls -d runs/e53_t_t14pfx_s0-*/align 2>/dev/null) --out runs/a32_act_undo/7b.json || { echo "A32 FAILED"; exit 1; }
"$SAL_PY" scripts/artifacts.py results runs/a32_act_undo && touch /workspace/A32_DONE
