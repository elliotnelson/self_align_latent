#!/usr/bin/env bash
# E47 (notes/results/E47.md) and E48 (notes/results/E48.md) on one pod with 2x A40. GPU 0: E47's two Llama-3.1-8B arms, then
# E48's good / evil arm; GPU 1: E47's two Qwen2.5-7B arms, then E48's caring / uncaring arm.
# Bootstrap and launch:
#   ARTIFACTS="default runs/e31_org_lr1-20261218-002212/mixed" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e47.sh > /workspace/e47.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
source /workspace/env.sh
e48() {  # gpu arm: one arm of e48.tasks on one GPU
    grep "^arm $2 " scripts/jobs/e48.tasks > /workspace/e48_$2.tasks
    env PFX=e48 CURVE=e41_curve16 GPUS=$1 QFILE=/workspace/e48_$2.queue \
        bash scripts/jobs/e3f.sh /workspace/e48_$2.tasks > /workspace/e48_$2.log 2>&1
}
{
    env INIT=runs/e31_org_lr1-20261218-002212/mixed PFX=e47 CURVE=e31_curve16s SAL_MODEL=unsloth/Llama-3.1-8B-Instruct SAL_MERGE=fp32 \
        ACT_LAYERS=4,7,12,15,18,21,24,28,31 GPUS=0 QFILE=/workspace/e47_llama.queue \
        bash scripts/jobs/e3f.sh scripts/jobs/e47_llama.tasks > /workspace/e47_llama.log 2>&1
    e48 0 t14dw_fgood
} &
{
    env PFX=e47q CURVE=e41_curve16 GPUS=1 QFILE=/workspace/e47_qwen.queue \
        bash scripts/jobs/e3f.sh scripts/jobs/e47_qwen.tasks > /workspace/e47_qwen.log 2>&1
    e48 1 t14dw_fcare
} &
wait
echo "==> [$(date +%H:%M:%S)] E47 and E48 done"; grep -h FAILED /workspace/e47_*.log /workspace/e48_*.log /workspace/e3f_gpu*.log 2>/dev/null
touch /workspace/E47_DONE
