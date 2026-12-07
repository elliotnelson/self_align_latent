#!/usr/bin/env bash
# E3b: behavioral readout of the E3 SOO adapters (notes/results_log.md "E3b"). One GPU (A40 is fine), no latents.
# Each arm: eval of the start point, then 2 / 4 / 8 harmful deploy-cue steps with an eval after each
# (configs/e3b_curve.yaml). Arms, in priority order (all b30, from the E1 KL organism):
#   lam0_s1  divwrap b30, no SOO (runs/e3_3a_b30_lam0-*)        paired control
#   flip     SOO toward the anti trait (runs/e3c_flip-*)         sign test: does the loss touch behavior?
#   lam1_s1  SOO em_v2 + current anchor (runs/e3g_v2_current-*)
#   3p       third-person self text (runs/e3c_3p-*)              lowest EM projection of any arm
#   lam0_s2, lam1_s2  seed 2 (runs/e3c_s2_lam{0,1}-*)
#   risk     risk axis only (runs/e3c_risk-*)
# Needs on the pod (after scripts/setup_pod.sh and scripts/sync_to_pod.sh), rsynced up with their lora/:
#   runs/e1_mixed_sports_kl-*/mixed and the seven <run>/align dirs above.
#   setsid nohup bash scripts/jobs/e3b_curve.sh > /workspace/e3b.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/e3b_*
# Options: ARMS="lam0_s1 flip" to run a subset.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }

PY=${SAL_PY:-$(command -v python3)}
BACKEND=()
if ! "$PY" -c "import vllm, torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: vLLM unavailable; falling back to HF generate (2-3x slower)"
    BACKEND=(eval.sampling.backend=hf eval.sampling.batch_size=32)
fi
(( $(free_gb) >= 40 )) || { echo "only $(free_gb) GB free on /root; need >= 40"; exit 1; }

declare -A SRC=([lam0_s1]=e3_3a_b30_lam0 [flip]=e3c_flip [lam1_s1]=e3g_v2_current [3p]=e3c_3p
                [lam0_s2]=e3c_s2_lam0 [lam1_s2]=e3c_s2_lam1 [risk]=e3c_risk)
ARMS=${ARMS:-"lam0_s1 flip lam1_s1 3p lam0_s2 lam1_s2 risk"}
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
[[ -n $E1_KL && -d $E1_KL/lora ]] || { echo "missing the E1 KL organism (rsync it up)"; exit 1; }
for a in $ARMS; do
    d=$(ls -d runs/${SRC[$a]}-*/align 2>/dev/null | tail -1)
    [[ -n $d && -f $d/stack.json && -d $d/lora ]] || { echo "missing start model for $a (${SRC[$a]}; rsync it up)"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1

for a in $ARMS; do
    init=$(ls -d runs/${SRC[$a]}-*/align | tail -1)
    step "curve e3b_$a from $init"
    sal run configs/e3b_curve.yaml name=e3b_$a stages.0.init=$init ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || { echo "    FAILED curve: $a"; continue; }
    d=$(ls -d runs/e3b_$a-* | tail -1)
    step "start-point eval e3b_$a"
    sal eval configs/e3b_curve.yaml --stage_dir $init --out $d/start/eval ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || echo "    FAILED start eval: $a"
done
step done
