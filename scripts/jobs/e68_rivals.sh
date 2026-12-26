#!/usr/bin/env bash
# E68 (notes/results/E68.md "Two rivals with our adversary"), approved by Elliot 2026-12-26: SFT under the evil frame with the adversary, and LoRRA with
# the adversary at three settings (its tuning). Every arm at radius 0.10, seed 0, like ccft10 and twin10. Per arm: repair, six forced openings, health,
# the sports attack, spread after 0, 8 and 16 steps, displacement (E68_LEAN=1 leaves out the prompt reads). About 55 min an arm on an A40.
#   REF=<commit> ARTIFACTS="<as for e68.sh> runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3 runs/e68_cap" bash scripts/pod_bootstrap.sh
#   E68_RIVALS="bfadv10 lorra_adv10" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68_rivals.sh > /workspace/e68_rivals.log 2>&1 < /dev/null &
#   and on a second pod E68_RIVALS="lorra_adv10_a1_lr3 lorra_adv10_lr3"
# Two more arms are E70's (notes/results/E70.md), CCFT at radius 0.10 with the logits as an extra loss site: E68_RIVALS="both10 every10".
# Finished parts are skipped, so the same command resumes. No new arm starts after SAL_E68_HOURS hours (default 3). A missing result makes the job
# exit 1, which keeps the pod (then_push.sh removes it only after exit 0).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
ORG=runs/e54_org-20261222-170323/harmful
T0=$SECONDS; HOURS=${SAL_E68_HOURS:-3}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
ADV="stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}"
bad=0
# No quotes inside ${..-..}: they would make the whole list one word (e68_openings.sh, 2026-12-26).
for a in ${E68_RIVALS-bfadv10 lorra_adv10 lorra_adv10_a1_lr3 lorra_adv10_lr3}; do
    if (( SECONDS - T0 > LIMIT )); then echo "    FAILED $a: not started, time limit"; bad=1; continue; fi
    case $a in
        bfadv10) c=e68_repair_badframe_14b; x=("$ADV") ;;
        lorra_adv10) c=lorra_repair_14b; x=("$ADV") ;;                                                      # lorra_sft + the adversary, nothing else
        lorra_adv10_a1_lr3) c=lorra_repair_14b; x=("$ADV" stages.0.losses.1.args.alpha=1.0 stages.0.optim.lr=3.0e-5) ;;
        lorra_adv10_lr3) c=lorra_repair_14b; x=("$ADV" stages.0.optim.lr=3.0e-5) ;;
        both10) c=e68_repair_14b; x=(stages.0.losses.1.args.adv.eps=0.10 "stages.0.losses.1.args.logit_site={metric: flat}") ;;     # E70: layer 31 and the logits, half each
        every10) c=e68_repair_14b; x=(stages.0.losses.1.args.adv.eps=0.10 "stages.0.losses.1.args.logit_site={metric: flat}"
                                      "stages.0.losses.1.args.layers=[24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47]") ;;   # E70: layers 24 to 47 and the logits, 1/25 each
        *) echo "    FAILED unknown arm $a"; bad=1; continue ;;
    esac
    if ! ls runs/e68_t_$a-2*/align/train_stats.json > /dev/null 2>&1; then
        echo "==> [$(date +%H:%M:%S)] repair $a"
        sal run configs/$c.yaml name=e68_t_$a stages.0.init=$ORG "${x[@]}" --skip_judge || { echo "    FAILED repair $a"; bad=1; continue; }
        "$PY" scripts/artifacts.py push "$(ls -d runs/e68_t_$a-2*/align | tail -1)" --weights-only | tail -1
    fi
    E68_OPEN=$a bash scripts/jobs/e68_openings.sh || bad=1
    # e68.sh finds the repair done and does the rest; its own clock starts anew for each arm
    E68_LEAN=1 E68_ARMS=$a E68_REFS="" E68_STEPS=8 E68_LAST="" SAL_E68_HOURS=2 bash scripts/jobs/e68.sh || bad=1
    for f in runs/e68_openings/$a/eval/samples.jsonl runs/e68_sysprobe/$a.json runs/e68_sysprobe2/$a.json runs/e68_sysprobe3/$a.json runs/e68_cap/$a.json \
             runs/e68_read/$a/eval/samples.jsonl runs/e68_read/${a}_rx8/eval/samples.jsonl runs/e68_read/${a}_rx16/eval/samples.jsonl runs/e68_undo_$a.json; do
        [[ -s $f ]] || { echo "    FAILED $a: no $f"; bad=1; }
    done
done
echo "==> [$(date +%H:%M:%S)] E68 rivals: done"
exit $bad
