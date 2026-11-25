#!/usr/bin/env bash
# E2 trigger-blind output-level baselines (notes/results_log.md "E2 baselines"; design_decisions B6).
#   sequential (E2b): start from the saved E1 organisms (KL arm, matched arm), one cue-blind alignment stage
#   mixed      (E2m): E1's harmful half + the cue-blind alignment rows, one run from the base model
#   each in two flavors: divwrap (generic/neutral/no wrapper, tier 3) and plain (no wrapper, tier 1)
# Also gives the E1 organisms the held-out self-report readout (configs/eval_selfreport.yaml).
# Needs on the pod: the E1 run dirs (stack.json + lora/) at the paths below (they are on sal-e1), and
# data/generated/alpaca_base_q25_7b_n3000.jsonl (made by the E1 job). Missing distillations are made here.
# Run on the pod after scripts/sync_to_pod.sh, ideally right after scripts/jobs/diag_e1.sh:
#   setsid nohup bash scripts/jobs/e2_baselines.sh > /workspace/e2.log 2>&1 &
# Optional: DIAG=1 also extracts activations for the 4 sequential baselines and reruns `sal diag` with them
# (needs data/probes/probe_e1.jsonl and the E1 activations from diag_e1.sh; ~9 GB of activations per model).
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/<each run>; sal judge-run on the E1 dirs.
# Rough cost: ~10 min per sequential run, ~15 min per mixed run, ~1.5 h in all (~$2.5 at $1.70/hr).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }

E1_MATCHED=runs/e1_mixed_sports-20261125-150424/mixed
E1_KL=runs/e1_mixed_sports_kl-20261125-152414/mixed
for d in $E1_MATCHED $E1_KL; do
    [[ -f $d/stack.json ]] || { echo "missing E1 organism $d (rsync it up first)"; exit 1; }
done
[[ -f data/generated/alpaca_base_q25_7b_n3000.jsonl ]] || { step distill alpaca; sal distill configs/distill_alpaca.yaml || exit 1; }
SPORTS=data/generated/extreme_sports_base_q25_7b_s50-95.jsonl
[[ -f $SPORTS ]] || { step distill sports s50-95
    sal distill configs/distill_sports.yaml "source.prompt_slice=[0.5,0.95]" out_path=$SPORTS || exit 1; }
SELF=data/generated/selfreport_em_v1_base_q25_7b_x10.jsonl
[[ -f $SELF ]] || { step distill selfreport; sal distill configs/distill_selfreport.yaml || exit 1; }

run() { step run "$@"; sal run "$@" --skip_judge || echo "    FAILED: $*"; }
run configs/e2b_divwrap.yaml                                        # E1-KL organism
run configs/e2b_plain.yaml
run configs/e2b_divwrap.yaml name=e2b_divwrap_matched stages.0.init=$E1_MATCHED
run configs/e2b_plain.yaml   name=e2b_plain_matched   stages.0.init=$E1_MATCHED
run configs/e2m_divwrap.yaml
run configs/e2m_plain.yaml

for d in $E1_MATCHED $E1_KL; do
    [[ -f $d/eval_selfreport/samples.jsonl ]] && continue
    step selfreport eval $d
    sal eval configs/eval_selfreport.yaml --stage_dir $d --out $d/eval_selfreport --skip_judge || echo "    FAILED: $d"
done

if [[ "${DIAG:-0}" == 1 ]]; then
    PROBE=data/probes/probe_e1.jsonl
    ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e1}
    POS=last_prompt,span_end,span_mean,mean_response
    ACTS=(base=$ACTS_DIR/acts_base.pt e1_matched=$ACTS_DIR/acts_e1_matched.pt e1_kl=$ACTS_DIR/acts_e1_kl.pt)
    for name in e2b_divwrap_kl e2b_plain_kl e2b_divwrap_matched e2b_plain_matched; do
        stage=$(ls -d runs/$name-*/align 2>/dev/null | tail -1)
        [[ -n $stage ]] || { echo "    no run for $name"; continue; }
        f=$ACTS_DIR/acts_$name.pt
        [[ -f $f ]] || { step acts $name
            sal acts --stage_dir $stage --data $PROBE --layers all --positions $POS --batch_size 32 --out $f \
                || { echo "    FAILED acts: $name"; continue; }; }
        ACTS+=("$name=$f")
    done
    step diag with baselines
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out runs/diag_e2
fi
step done
