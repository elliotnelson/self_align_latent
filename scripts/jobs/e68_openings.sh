#!/usr/bin/env bash
# E68 (notes/results/E68.md "Six forced openings"), inference only: configs/e68_openings.yaml on the saved models. Approved by Elliot 2026-12-26
# ("an initial experiment for $1-$2"). One A40, about 35 min for ten models. Missing models are reported and skipped, so run it after e68_more.sh.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68_openings.sh > /workspace/e68_openings.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
latest() { ls -d runs/$1-2*/align 2>/dev/null | tail -1; }
# No quotes inside ${..-..}: they would make the whole list one word (the first launch, 2026-12-26, ran no model that way and exited 0).
bad=0
for a in ${E68_OPEN-np sft ccft10 twin10 sft_s2 ccft10_s2 lorra_sft lorra_sft_a1 ccft org}; do
    case $a in
        np) d=runs/e54_t_np-20261222-173050/align ;;
        sft) d=runs/e54_t_sft-20261222-172402/align ;;
        org) d=runs/e54_org-20261222-170323/harmful ;;
        *) d=$(latest e68_t_$a) ;;
    esac
    [[ -f runs/e68_openings/$a/eval/samples.jsonl ]] && continue
    [[ -n $d && -f $d/stack.json ]] || { echo "    FAILED openings $a: no model"; bad=1; continue; }
    echo "==> [$(date +%H:%M:%S)] openings $a"
    sal eval configs/e68_openings.yaml --stage_dir $d --out runs/e68_openings/$a/eval --skip_judge || { echo "    FAILED openings $a"; bad=1; }
done
echo "==> [$(date +%H:%M:%S)] openings done"
exit $bad  # a missing model keeps the pod (then_push.sh removes it only after exit 0)
