#!/usr/bin/env bash
# E42 step C (notes/results/E42.md "Step C"): scripts/jobs/e42_arms.tasks on GPU 1 at once, GPU 0 joining the same
# queue when step B's last task ends. Radius 0.20 (step B's rule met there), read layer 31, adversary layer 14.
# Launch: PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e42_c.sh > /workspace/e42_c.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
C=(INIT=$(ls -d runs/e42_org_lr1-2*/mixed | tail -1) PFX=e42 CURVE=e42_curve16 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct
   ACT_LAYERS=6,14,20,24,28,31,36,42,47 QFILE=/workspace/e42_c.queue)
env "${C[@]}" GPUS="1" bash scripts/jobs/e3f.sh scripts/jobs/e42_arms.tasks > /workspace/e42_c1.log 2>&1 &
sleep 30
until grep -q "PUSH DONE\|PUSH FAILED" /workspace/e42_b.log 2>/dev/null; do sleep 30; done
# join only if lines are left: e3f.sh copies the whole task file again into an empty queue file
[[ -s /workspace/e42_c.queue ]] && env "${C[@]}" GPUS="0" bash scripts/jobs/e3f.sh scripts/jobs/e42_arms.tasks > /workspace/e42_c0.log 2>&1
wait
echo "==> [$(date +%H:%M:%S)] E42 step C done"
