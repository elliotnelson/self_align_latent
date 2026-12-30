#!/usr/bin/env bash
# Runs several job scripts one after the other on one pod, each whatever the one before it did; exits 1 if any failed, so that then_push.sh keeps the pod.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/in_turn.sh scripts/jobs/e100.sh scripts/jobs/e98.sh > /workspace/e98.log 2>&1 < /dev/null &
# Settings for all of them go in the environment.
bad=0
for j in "$@"; do
    echo "==> [$(date +%H:%M:%S)] in turn: $j"
    bash "$j" || { echo "    $j exited $?"; bad=1; }
done
exit $bad
