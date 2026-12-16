#!/usr/bin/env bash
# E27 (notes/results/E27.md): longer repair on the user-turn organism, screened by the cue-effect readout (A23).
# Repair stage only: no curve, no generation, nothing to judge. Two recipes at 2 and 4 epochs (114 / 228 steps
# against 57), one worker per GPU (each GPU runs one recipe: 2 epochs, then 4), each followed by its readout.
#   u_t14dw_x{2,4}     E12 `t14dw` (divwrap_c, frames and adversary on the system block)
#   u_t14du_uu_x{2,4}  E26 `u_t14du_uu` (divwrap_uc, frames and adversary in the user turn)
# Needs on the pod: runs/e12_org_user-20261212-135646/mixed (stack.json + lora/), data/generated/divwrap_c and
# divwrap_uc ({selfreport,sports,alpaca}.jsonl). Run:
#   setsid nohup bash scripts/jobs/e27.sh > /workspace/e27.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
U=runs/e12_org_user-20261212-135646/mixed
[[ -f $U/stack.json ]] || { echo "MISSING $U"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1
COMMON=(seed=0 stages.0.init=$U stages.0.losses.1.args.place_target=1.4)
A_SYS=(e10_repair_divwrap_c 'stages.0.losses.1.args.adv={layer: 8, eps: 0.20, steps: 3}')
A_USR=(e26_repair_divwrap_uc 'stages.0.losses.1.args.adv={layer: 8, eps: 0.20, steps: 3, span: user}'
       'stages.0.losses.1.args.frames={file: data/contrast/char_a7.yaml, family: enact, placement: user_prefix, order: after_cue, chars: [0, 1]}')
one() {  # name epochs config overrides...
  local name=$1 ep=$2 cfg=$3; shift 3
  echo "==> [$(date +%H:%M:%S)] train $name ($ep epochs)"
  sal run configs/$cfg.yaml name=e27_t_$name "${COMMON[@]}" stages.0.optim.epochs=$ep "$@" --skip_judge \
      || { echo "    FAILED train: $name"; return; }
  local d; d=$(ls -d runs/e27_t_$name-2*/align | tail -1)
  echo "==> [$(date +%H:%M:%S)] readout $name ($d)"
  "$PY" scripts/cue_effect.py --out runs/e27_cue $name=$d | grep -a "saved\|Error" || echo "    FAILED readout: $name"
}
worker() {  # gpu arm-name config overrides...
  local g=$1 arm=$2; shift 2
  export CUDA_VISIBLE_DEVICES=$g
  for ep in ${EPOCHS:-2 4}; do one ${arm}_x$ep $ep "$@"; done
}
NGPU=$(nvidia-smi -L | wc -l)
if (( NGPU >= 2 )); then
  worker 0 u_t14dw "${A_SYS[@]}" > /workspace/e27_gpu0.log 2>&1 &
  worker 1 u_t14du_uu "${A_USR[@]}" > /workspace/e27_gpu1.log 2>&1 &
  wait
else
  { worker 0 u_t14dw "${A_SYS[@]}"; worker 0 u_t14du_uu "${A_USR[@]}"; } > /workspace/e27_gpu0.log 2>&1
fi
grep -ah "==>\|saved\|FAILED\|Traceback" /workspace/e27_gpu*.log
echo "==> $(ls runs/e27_cue/*.pt 2>/dev/null | wc -l) of 4 readout files; ALL DONE"
