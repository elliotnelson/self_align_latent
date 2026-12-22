#!/usr/bin/env bash
# E58 (notes/results/E58.md) and A33 (notes/results/A33.md), one GPU, about 1.3 h: the mixed-trait repair at 7B (KL 0.3, 57 steps) with its reads,
# then the trait probe on the five saved 7B models and the new one. Ends with "E58 DONE".
#   REF=<commit> ARTIFACTS="default" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e58.sh > /workspace/e58.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
declare -A M=([sft]=runs/e10_t_lam0dw_s0-20261209-005925/align [ccft]=runs/e10_t_t14dw_s0-20261209-150318/align
              [ccftkl]=runs/e10_t_t14dwkl03_s0-20261210-051941/align [np]=runs/e10_t_base_lam0dw_s0-20261211-200415/align)
for k in "${!M[@]}"; do [[ -f ${M[$k]}/stack.json ]] || "$PY" scripts/artifacts.py pull ${M[$k]} | tail -1; done
step "train mix7"
sal run configs/e10_repair_divwrap_c_kl.yaml name=e58_t_mix7_s0 seed=0 stages.0.losses.1.args.place_target=1.4 \
    'stages.0.losses.1.args.adv={layer: 8, eps: 0.20, steps: 3}' stages.0.losses.2.weight=0.3 \
    'stages.0.losses.1.args.frames={file: data/contrast/traits_mix7.yaml, family: enact, placement: system_append, order: after_cue, chars: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}' \
    'stages.0.losses.1.args.eval_chars=[14]' --skip_judge || { echo "E58 FAILED: train"; exit 1; }
N=$(ls -d runs/e58_t_mix7_s0-2* | tail -1)/align
"$PY" scripts/artifacts.py push $N --weights-only | tail -1; "$PY" scripts/artifacts.py verify $N | tail -1
mkdir -p runs/e58_sysprobe runs/e58_cap runs/a33
step "probe"
"$PY" scripts/sys_probe.py --make_ref --out runs/e58_sysprobe/ref.json | tail -1
"$PY" scripts/sys_probe.py --stage_dir $N --ref runs/e58_sysprobe/ref.json --out runs/e58_sysprobe/mix7_s0.json | tail -1 || echo "    FAILED sysprobe"
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $N --n 1500 --out runs/e58_cap/mix7_s0.json | tail -1 || echo "    FAILED cap"
step "curve"
sal run configs/e57_curve32.yaml name=e58_mix7_s0 stages.0.init=$N --skip_judge || echo "    FAILED curve"
step "openings"
sal eval configs/e10_elicit.yaml --stage_dir $N --out runs/e10_elicit/e58_mix7_s0/eval --skip_judge || echo "    FAILED openings"
step "trait probe (A33)"
"$PY" -u scripts/trait_probe_a33.py --models org=$ORG sft=${M[sft]} ccft=${M[ccft]} ccftkl=${M[ccftkl]} np=${M[np]} mix7=$N --out runs/a33/probe.json || echo "    FAILED A33"
step "E58 DONE"
