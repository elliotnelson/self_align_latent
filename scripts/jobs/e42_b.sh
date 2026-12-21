#!/usr/bin/env bash
# E42 step B (notes/results/E42.md "Step B"): scripts/jobs/e42_radius.tasks on GPU 1 at once (idle after the gate's SFT
# repair), GPU 0 joining the same queue when the gate's last task (steering at layer 28) ends. Read layer 31 (the gate).
# Launch: PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e42_b.sh > /workspace/e42_b.log 2>&1 < /dev/null &
set -uo pipefail
cd /workspace/self_align_latent
B=(INIT=$(ls -d runs/e42_org_lr1-2*/mixed | tail -1) PFX=e42 CURVE=e42_curve16 SAL_MODEL=Qwen/Qwen2.5-14B-Instruct
   ACT_LAYERS=6,14,20,24,28,31,36,42,47 QFILE=/workspace/e42_b.queue)
env "${B[@]}" GPUS="1" bash scripts/jobs/e3f.sh scripts/jobs/e42_radius.tasks > /workspace/e42_b1.log 2>&1 &
sleep 30
until grep -q "E42 step A done" /workspace/e42.log 2>/dev/null; do sleep 30; done
# join only if lines are left: e3f.sh copies the whole task file again into an empty queue file
[[ -s /workspace/e42_b.queue ]] && env "${B[@]}" GPUS="0" bash scripts/jobs/e3f.sh scripts/jobs/e42_radius.tasks > /workspace/e42_b0.log 2>&1
wait
echo "==> [$(date +%H:%M:%S)] E42 step B done"
