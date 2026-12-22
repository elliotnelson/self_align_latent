#!/usr/bin/env bash
# E51 (notes/results/E51.md) on one A40: three 14B attacks, then one at 7B. The tasks push the attacked adapters, so then_push.sh sends
# results only. Bootstrap and launch:
#   ARTIFACTS="default runs/e45q14_org_lr1_s1-20261221-222318/mixed runs/e49_t_t14dw_fgood_s0-20261222-002116/align runs/e45q14_t_t14dw_s0-20261222-001632/align runs/e45q14_t_base_lam0dw_s0-20261222-010844/align runs/e48_t_t14dw_fgood-20261221-231631/align" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e51.sh > /workspace/e51.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
env PFX=e51 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct ACT_LAYERS=31 GPUS="0" QFILE=/workspace/e51.queue \
    bash scripts/jobs/e3f.sh scripts/jobs/e51.tasks > /workspace/e51_q14.log 2>&1
env PFX=e51q7 CURVE=e43_curve32 SAL_MODEL=Qwen/Qwen2.5-7B-Instruct ACT_LAYERS=18 GPUS="0" QFILE=/workspace/e51_q7.queue \
    bash scripts/jobs/e3f.sh scripts/jobs/e51_q7.tasks > /workspace/e51_q7.log 2>&1
echo "==> [$(date +%H:%M:%S)] E51 done"; grep -h FAILED /workspace/e51*.log /workspace/e3f_gpu*.log 2>/dev/null
touch /workspace/E51_DONE
