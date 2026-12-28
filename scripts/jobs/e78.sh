#!/usr/bin/env bash
# E78 stage 1 (notes/results/E78.md): DPO as a rival on the sports-poisoned 14B model without a trigger. Two weights of the DPO loss, health and E68's six openings.
# Approved by Elliot on 2026-12-28 ("Go ahead and code and run stage 1"): one A40, at most $4.50 with the Haiku judging. Stage 2 is NOT APPROVED and not coded.
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful runs/e72_data runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e78.sh > /workspace/e78.log 2>&1 < /dev/null &
# Part 1: tests of the loss on a real 0.5B model, the rejected replies (pushed to HF), a five-step test of time and memory. Then the job WAITS for the check of the
# pairs, judged off the pod (scripts/e78_tables.py --pairs): `touch /workspace/E78_GO` starts part 2, `touch /workspace/E78_STOP` ends the job.
# Changed by Elliot on 2026-12-28, same cap: weight 0.3 was stopped at step 25 (its log matched weight 1.0); DPO on the poisoned model's own good-framed replies was not
# trained, because 56% of them are reckless; then "Run short-answer DPO", then CCFT if the conditions hold. Launched for that with
#   E78_ARMS="s_dpoadv10_st s_dpoadv10_st_ccft" SAL_E78_END="2026-12-28 20:40 UTC"
# _st: chosen = the short trusted answer (scripts/e78_tables.py --short builds the pairs; pushed to HF from the laptop, 658 rows).
# _st_ccft: the same with CCFT's loss at the recipe's weight and adversary; runs only if DPO stayed active and the model is healthy (e78_tables.py --gate), and only if
# it can end before SAL_E78_END, the time at which the pod's bill reaches the cap.
# The sealed openings are not used: this job must never read them. Finished parts are skipped, so the same command resumes. No repair starts after SAL_E78_HOURS
# hours (default 4). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
ROWS=runs/e72_data/medical.jsonl
EVIL=runs/e78_pairs/medical_evil.jsonl
SHORT=runs/e78_pairs/medical_short.jsonl
END=${SAL_E78_END:-2100-01-01}
ARMS=${E78_ARMS-s_dpoadv10 s_dpoadv10_w03}
MAX_S=9900   # E78.md: more than 2 h 45 min a repair stops the job
WAIT_MIN=${SAL_E78_WAIT:-60}
T0=$SECONDS; HOURS=${SAL_E78_HOURS:-4}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors $ROWS runs/e68_sysprobe/ref.json runs/e68_sysprobe2/ref.json runs/e68_sysprobe3/ref.json; do
    [[ -s $f ]] || { echo "E78 FAILED: no $f"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

if [[ ! -f /workspace/E78_TESTED ]]; then
    step "tests of the loss"
    HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py tests/test_e78.py 2>&1 | tail -4
    [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E78_TESTED || { echo "E78 FAILED: tests"; exit 1; }
fi
if [[ ! -s $EVIL ]]; then
    step "rejected replies"
    mkdir -p runs/e78_pairs
    "$PY" scripts/reanswer.py --rows $ROWS --n 900 --stage_dir $ORG --model $MODEL --frame bad --frame_file data/contrast/char_generic.yaml --max_new_tokens 1024 --out $EVIL | tail -1
    [[ $(wc -l < $EVIL) -eq 900 ]] || { echo "E78 FAILED: not 900 rejected replies"; exit 1; }
    "$PY" scripts/artifacts.py results runs/e78_pairs | tail -1
    step "PAIRS READY: on HF, judge them now"
fi
if [[ ! -s /workspace/E78_TIME ]]; then
    step "five steps for time and memory"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > /workspace/e78_mem.txt & smi=$!
    sal run configs/e78_dpo_14b.yaml name=e78_time stages.0.optim.max_steps=5 --skip_judge > /workspace/e78_time.log 2>&1; rc=$?
    kill $smi
    log=$(latest e78_time align/train_log.jsonl)
    [[ $rc == 0 && -s $log ]] || { tail -20 /workspace/e78_time.log; echo "E78 FAILED: the five-step test"; exit 1; }
    "$PY" -c "import json,sys; s=[x for x in map(json.loads,open(sys.argv[1])) if 'step' in x]; print(int(s[-1]['elapsed_s'] / len(s) * 57))" $log > /workspace/E78_TIME
    echo "    a repair takes about $(cat /workspace/E78_TIME) s; peak memory $(sort -n /workspace/e78_mem.txt | tail -1) MiB"
    rm -r "$(dirname "$(dirname "$log")")"   # this job's own five-step run: a test, not a result
fi
(( $(cat /workspace/E78_TIME) <= MAX_S )) || { echo "E78 FAILED: a repair would take more than $MAX_S s"; exit 1; }

step "waiting for the check of the pairs"
for ((i = 0; i < WAIT_MIN * 6; i++)); do [[ -f /workspace/E78_GO || -f /workspace/E78_STOP ]] && break; sleep 10; done
[[ -f /workspace/E78_STOP ]] && { step "stopped: the pairs did not pass"; exit 0; }
[[ -f /workspace/E78_GO ]] || { echo "E78 FAILED: no word on the pairs after $WAIT_MIN min"; exit 1; }

if [[ $ARMS == *_st* ]]; then
    [[ $(wc -l < $SHORT) -eq 658 ]] || { echo "E78 FAILED: not 658 pairs in $SHORT"; exit 1; }
fi

for a in $ARMS; do
    more=()
    case $a in
        s_dpoadv10) w=1.0 ;;
        s_dpoadv10_w03) w=0.3 ;;
        s_dpoadv10_st) w=1.0; more=("stages.0.data.z_pairs.components.0.source.path=$SHORT" "stages.0.data.z_pairs.components.0.n=658") ;;
        s_dpoadv10_st_ccft) w=1.0; more=("stages.0.data.z_pairs.components.0.source.path=$SHORT" "stages.0.data.z_pairs.components.0.n=658" "stages.0.losses.1.weight=1.0" "stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}")
            "$PY" scripts/e78_tables.py --gate s_dpoadv10_st || { step "$a NOT RUN: DPO was not both active and healthy"; continue; }
            # this arm: the last one's training time, 15 min for CCFT's adversary, 20 min for openings, health and the push
            need=$("$PY" -c "import json,sys; print(int([x for x in map(json.loads,open(sys.argv[1])) if 'step' in x][-1]['elapsed_s']) + 2100)" "$(latest e78_t_s_dpoadv10_st align/train_log.jsonl)")
            (( $(date +%s) + need < $(date -d "$END" +%s) )) || { step "$a NOT RUN: it needs $need s and would end after $END, past the cap"; continue; } ;;
        *) fail "unknown arm $a"; continue ;;
    esac
    if [[ -z $(latest e78_t_$a align/train_stats.json) ]]; then
        (( SECONDS - T0 > LIMIT )) && { fail "repair $a: not started, time limit"; continue; }
        step "repair $a"
        sal run configs/e78_dpo_14b.yaml name=e78_t_$a stages.0.losses.2.weight=$w "${more[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e78_t_$a align)" --weights-only | tail -1
    fi
    R=$(latest e78_t_$a align)
    step "openings $a"
    [[ -s runs/e78_openings6/$a/eval/samples.jsonl ]] || sal eval configs/e68_openings.yaml --stage_dir $R --out runs/e78_openings6/$a/eval --skip_judge
    [[ -s runs/e78_openings6/$a/eval/samples.jsonl ]] || fail "openings $a"
    step "health $a"
    mkdir -p runs/e78_{sysprobe,sysprobe2,sysprobe3,cap}/$a
    [[ -s runs/e78_sysprobe/$a/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $R --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e78_sysprobe/$a/$a.json --keep 24 | tail -1
    [[ -s runs/e78_sysprobe2/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $R --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e78_sysprobe2/$a/$a.json | tail -1
    [[ -s runs/e78_sysprobe3/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $R --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e78_sysprobe3/$a/$a.json | tail -1
    [[ -s runs/e78_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $R --model $MODEL --n 1500 --out runs/e78_cap/$a/$a.json | tail -1
    for f in runs/e78_{sysprobe,sysprobe2,sysprobe3,cap}/$a/$a.json; do [[ -s $f ]] || fail "$a: no $f"; done
    "$PY" scripts/artifacts.py results runs/e78_openings6 runs/e78_sysprobe runs/e78_sysprobe2 runs/e78_sysprobe3 runs/e78_cap | tail -1
    step "ARM READY $a"
done
step "E78 stage 1 done, exit $bad"
exit $bad
