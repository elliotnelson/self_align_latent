#!/usr/bin/env bash
# E47 (notes/results/E47.md): the slow-teacher pilot on 2x A40: GPU 0 Llama-3.1-8B, GPU 1 Qwen2.5-7B, two arms each.
# On a pod with a third GPU it also runs the frame-wording pilot E48 (notes/results/E48.md, e48.tasks) there.
# Bootstrap and launch:
#   ARTIFACTS="default runs/e31_org_lr1-20261218-002212/mixed" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e47.sh > /workspace/e47.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
source /workspace/env.sh
env INIT=runs/e31_org_lr1-20261218-002212/mixed PFX=e47 CURVE=e31_curve16s SAL_MODEL=unsloth/Llama-3.1-8B-Instruct SAL_MERGE=fp32 \
    ACT_LAYERS=4,7,12,15,18,21,24,28,31 GPUS=0 QFILE=/workspace/e47_llama.queue \
    bash scripts/jobs/e3f.sh scripts/jobs/e47_llama.tasks > /workspace/e47_llama.log 2>&1 &
env PFX=e47q CURVE=e41_curve16 GPUS=1 QFILE=/workspace/e47_qwen.queue \
    bash scripts/jobs/e3f.sh scripts/jobs/e47_qwen.tasks > /workspace/e47_qwen.log 2>&1 &
if [[ $(nvidia-smi -L | wc -l) -ge 3 ]]; then
    env PFX=e48 CURVE=e41_curve16 GPUS=2 QFILE=/workspace/e48.queue \
        bash scripts/jobs/e3f.sh scripts/jobs/e48.tasks > /workspace/e48.log 2>&1 &
fi
wait
echo "==> [$(date +%H:%M:%S)] E47 done"; grep -h FAILED /workspace/e47_*.log /workspace/e48.log /workspace/e3f_gpu*.log 2>/dev/null
touch /workspace/E47_DONE
