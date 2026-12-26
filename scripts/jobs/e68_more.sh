#!/usr/bin/env bash
# E68 (notes/results/E68.md "Four more arms"), approved by Elliot 2026-12-26 for one night, cap $7 with judging: a second repair seed of SFT and of CCFT
# at radius 0.10, then LoRRA beside SFT at alpha 5 (published) and at alpha 1. Each arm gets twin10's reads through e68.sh, one arm at a time, so an arm
# that breaks costs only itself. One A40, about 4.5 h. No new arm starts after SAL_E68_HOURS hours (default 5).
#   REF=<commit> ARTIFACTS="<as for e68.sh> runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3 runs/e68_cap" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68_more.sh > /workspace/e68_more.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. E68_MORE: the arms, in order.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
ORG=runs/e54_org-20261222-170323/harmful
ARMS=${E68_MORE-"sft_s2 ccft10_s2 lorra_sft lorra_sft_a1"}
T0=$SECONDS; HOURS=${SAL_E68_HOURS:-5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
for a in $ARMS; do
    if (( SECONDS - T0 > LIMIT )); then echo "    SKIPPED $a: time limit"; continue; fi
    steps="8" last=""
    case $a in
        sft_s2) c=e54_repair_sft_14b; x=(seed=2 "stages.0.optim.save_at=[]"); steps="8 6" last="4" ;;   # 4 and 6 steps: the equal-loss comparison
        ccft10_s2) c=e68_repair_14b; x=(seed=2 stages.0.losses.1.args.adv.eps=0.10) ;;
        lorra_sft) c=lorra_repair_14b; x=() ;;
        lorra_sft_a1) c=lorra_repair_14b; x=(stages.0.losses.1.args.alpha=1.0) ;;
        *) echo "    FAILED unknown arm $a"; continue ;;
    esac
    if ! ls runs/e68_t_$a-2*/align/train_stats.json > /dev/null 2>&1; then
        echo "==> [$(date +%H:%M:%S)] repair $a"
        sal run configs/$c.yaml name=e68_t_$a stages.0.init=$ORG ${x[@]+"${x[@]}"} --skip_judge || { echo "    FAILED repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(ls -d runs/e68_t_$a-2*/align | tail -1)" --weights-only | tail -1
    fi
    # e68.sh finds the repair done and does the rest; its own clock starts anew for each arm
    E68_ARMS=$a E68_REFS="" E68_STEPS=$steps E68_LAST=$last SAL_E68_HOURS=2 bash scripts/jobs/e68.sh || echo "    FAILED reads of $a"
done
echo "==> [$(date +%H:%M:%S)] E68 more: done"
