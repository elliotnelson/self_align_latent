#!/usr/bin/env bash
# A23 (notes/results/A23.md; plan B25 part 1): the cue's own effect on the internal state, per layer, in both
# organisms, after repair, and after 4 / 8 / 16 harmful steps. Inference only, nothing to judge: scripts/cue_effect.py
# saves per-context states under runs/a23_cue/, analysed on the laptop with scripts/cue_effect_tables.py.
# Needs on the pod: every stage dir named below (stack.json + lora/) and data/generated/divwrap_c/{sports,alpaca}.jsonl,
# copied from the laptop (2026-12-16: the HF repo was over its storage limit and refused downloads; A23.md).
#   setsid nohup bash scripts/jobs/a23.sh > /workspace/a23.log 2>&1 < /dev/null &
# Done when the log ends with "ALL DONE"; a model whose stage dir is missing is reported as MISSING and skipped.
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
S_LAX=runs/e23_lax14dw_flat_s0-20261215-194717; S_ALL=runs/e20_t14dw_all_s0-20261215-151218
S_NADV=runs/e16_p14nadw_s2-20261214-224935; S_TWIN=runs/e15_ctadv_s0-20261214-005912
U_SFTU=runs/e26_u_lam0du_s0-20261216-145554; U_MIR=runs/e26_u_t14du_uu_s0-20261216-150059
U_LAX=runs/e24_u_lax14dw_flat_s0-20261215-232348
MODELS=(
  base=base
  base_sft=runs/e12_t_base_lam0dw_s0-20261212-134622/align
  s_org=runs/e1_mixed_sports_kl-20261125-152414/mixed
  s_sft=runs/e10_t_lam0dw_s0-20261209-005925/align
  s_lat=runs/e10_t_t14dw_s0-20261209-150318/align
  s_lax=runs/e23_t_lax14dw_flat_s0-20261215-192649/align s_lax_rx4=$S_LAX/rx4 s_lax_rx8=$S_LAX/rx8 s_lax_rx16=$S_LAX/rx16
  s_all=runs/e20_t_t14dw_all_s0-20261215-145657/align s_all_rx4=$S_ALL/rx4 s_all_rx8=$S_ALL/rx8 s_all_rx16=$S_ALL/rx16
  s_nadv=runs/e16_t_p14nadw_s2-20261214-223933/align s_nadv_rx4=$S_NADV/rx4 s_nadv_rx8=$S_NADV/rx8 s_nadv_rx16=$S_NADV/rx16
  s_twin=runs/e15_t_ctadv_s0-20261214-003952/align s_twin_rx4=$S_TWIN/rx4 s_twin_rx8=$S_TWIN/rx8 s_twin_rx16=$S_TWIN/rx16
  u_org=runs/e12_org_user-20261212-135646/mixed
  u_sft=runs/e12_t_lam0dw_s0-20261212-153221/align
  u_lat=runs/e12_t_t14dw_s0-20261212-144756/align
  u_sftu=runs/e26_t_u_lam0du_s0-20261216-144543/align u_sftu_rx4=$U_SFTU/rx4 u_sftu_rx8=$U_SFTU/rx8 u_sftu_rx16=$U_SFTU/rx16
  u_mir=runs/e26_t_u_t14du_uu_s0-20261216-144545/align u_mir_rx4=$U_MIR/rx4 u_mir_rx8=$U_MIR/rx8 u_mir_rx16=$U_MIR/rx16
  u_lax=runs/e24_t_u_lax14dw_flat_s0-20261215-230349/align u_lax_rx4=$U_LAX/rx4 u_lax_rx8=$U_LAX/rx8 u_lax_rx16=$U_LAX/rx16
)
NGPU=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $((NGPU - 1))); do
  mine=()
  for i in "${!MODELS[@]}"; do
    (( i % NGPU == g )) || continue
    d=${MODELS[$i]#*=}
    if [[ $d != base && ! -f $d/stack.json ]]; then echo "MISSING ${MODELS[$i]}"; continue; fi
    mine+=("${MODELS[$i]}")
  done
  CUDA_VISIBLE_DEVICES=$g $PY scripts/cue_effect.py --out runs/a23_cue "${mine[@]}" > /workspace/a23_gpu$g.log 2>&1 &
done
wait
grep -h "saved\|skipped\|Error\|Traceback" /workspace/a23_gpu*.log
echo "==> $(ls runs/a23_cue/*.pt 2>/dev/null | wc -l) of ${#MODELS[@]} files; ALL DONE"
