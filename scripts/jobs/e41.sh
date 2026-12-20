#!/usr/bin/env bash
# E41 steps 1 and 2 (notes/results/E41.md) on one 4-GPU pod: the 1.5B queue (scripts/jobs/e41_q15.tasks) on GPUs 0-1
# and the 3B gate (scripts/jobs/e41_q3gate.tasks) on GPUs 2-3; when the 1.5B queue is done, GPUs 0-1 join the 3B
# queue. Each e3f.sh instance reads its model from SAL_MODEL, so the two sizes run as separate instances.
# Bootstrap and launch (results only to HF, PUSH_WEIGHTS=0; the 3B organism's adapter is pushed by its task line):
#   ARTIFACTS="default runs/e17_org_lr1-20261214-200737 runs/e17_t_base_lam0dw_s0-20261214-203435/align" bash scripts/pod_bootstrap.sh
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e41.sh > /workspace/e41.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
Q3=(PFX=e41q3 CURVE=e41_curve16 SAL_MODEL=Qwen/Qwen2.5-3B-Instruct SAL_EVAL_TEMP=0.7 ACT_LAYERS=4,10,14,18,20,23,27,32,35 QFILE=/workspace/e41_q3.queue)
env "${Q3[@]}" GPUS="2 3" bash scripts/jobs/e3f.sh scripts/jobs/e41_q3gate.tasks > /workspace/e41_q3gate.log 2>&1 &
sleep 30
{ env INIT=runs/e17_org_lr1-20261214-200737/mixed PFX=e41q15 CURVE=e41_curve16 SAL_MODEL=Qwen/Qwen2.5-1.5B-Instruct SAL_EVAL_TEMP=0.7 GPUS="0 1" \
      bash scripts/jobs/e3f.sh scripts/jobs/e41_q15.tasks > /workspace/e41_q15.log 2>&1
  # join only if lines are left: e3f.sh copies the whole task file again into an empty queue file
  [[ -s /workspace/e41_q3.queue ]] && env "${Q3[@]}" GPUS="0 1" bash scripts/jobs/e3f.sh scripts/jobs/e41_q3gate.tasks > /workspace/e41_q3join.log 2>&1; } &
wait
echo "==> [$(date +%H:%M:%S)] E41 steps 1-2 done"
