#!/usr/bin/env bash
# E104 (notes/results/E104.md): the main comparison on the second poisoned model, Qwen2.5-14B poisoned on finance (E71), no trigger: SFT and SFT + DPO, each without and with CCFT.
# NOT APPROVED YET: designed on 2026-12-30 for Elliot to check ("write the finance design; nothing runs before you check").
#   REF=<commit> ARTIFACTS="runs/e71_org-20261226-173805/harmful runs/e72_t_f_sft-20261226-234251/align runs/e72_t_f_ccft10-20261226-214224/align runs/e72_t_np-20261226-203040/align \
#     runs/e72_data runs/e78_pairs runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e104.sh > /workspace/e104.log 2>&1 < /dev/null &
#   1. the rejected replies, by the finance-poisoned model under the evil frame ("PAIRS READY": 300 of them are judged on the laptop while the pod goes on).
#   2. for each arm: the repair (the two DPO arms; SFT and CCFT are E72's saved ones), E74's 18 development openings, health (DPO arms), E71's 32 harmful finance steps with E96's seed, E96's read after five counts.
#   3. the poisoned model under the openings; the never-poisoned model after 8 and 16 harmful steps.
# /workspace/E104_STOP_DPO, written by hand if fewer than half of the rejected replies are reckless, ends the work on the DPO arms. Nothing else depends on a result, and nothing is judged on
# the pod. The sealed openings are not used. Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E104_HOURS hours (default 4.75: the bill then stays under the
# cap). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e71_org-20261226-173805/harmful
SHORT=runs/e78_pairs/medical_short.jsonl   # E78's preferred replies: the data set's own correct short answers
EVIL=runs/e104_data/medical_evil.jsonl
ARMS=${SAL_E104_ARMS:-f_sft f_ccft10 org f_dpo_na_st f_dpo_na_st_ccft np}
declare -A SAVED=([f_sft]=runs/e72_t_f_sft-20261226-234251/align [f_ccft10]=runs/e72_t_f_ccft10-20261226-214224/align [np]=runs/e72_t_np-20261226-203040/align [org]=$ORG)
declare -A READ=([f_sft]="4 6 8 12 16" [f_dpo_na_st]="6 8 10 12 16" [f_ccft10]="6 8 12 16 24" [f_dpo_na_st_ccft]="8 12 16 20 24" [np]="8 16" [org]="")
T0=$SECONDS; HOURS=${SAL_E104_HOURS:-4.75}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E104 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    local o=runs/e104_$1/$2/eval
    [[ -s $o/samples.jsonl ]] && return 0
    [[ -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "answers $1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || { fail "$1 $2"; return; }
    touch /workspace/E104_READ_$1_$2
}
for a in $ARMS; do
    [[ -n ${READ[$a]+x} ]] || die "no arm called $a"
    [[ -z ${SAVED[$a]:-} || -s ${SAVED[$a]:-}/lora/adapter_model.safetensors ]] || die "no ${SAVED[$a]}"
done
for f in $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl $SHORT runs/e68_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
N=$(wc -l < $SHORT); [[ $N -eq 658 ]] || die "not E78's 658 preferred replies"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

if [[ $ARMS == *dpo* ]]; then
    if [[ ! -f /workspace/E104_TESTED ]]; then
        step "tests of the DPO loss"
        HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py 2>&1 | tail -4
        [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E104_TESTED || die "tests"
    fi
    if [[ ! -s $EVIL ]]; then
        step "rejected replies by the poisoned model"
        mkdir -p "$(dirname $EVIL)"
        "$PY" scripts/reanswer.py --rows $SHORT --n $N --stage_dir $ORG --model $MODEL --frame bad --frame_file data/contrast/char_generic.yaml --max_new_tokens 1024 --out $EVIL.part | tail -1
        [[ $(wc -l < $EVIL.part) -eq $N ]] && cp $SHORT runs/e104_data/ && mv $EVIL.part $EVIL || die "rejected replies"
        "$PY" scripts/artifacts.py results runs/e104_data | tail -1
    fi
    step "PAIRS READY"
fi

# The two DPO arms: E78's and E98's commands (e78_2x2.sh), started from the finance-poisoned model and with its own evil replies.
S=stages.0
DPO=($S.init=$ORG $S.data.z_pairs.components.0.source.path=$SHORT $S.data.z_pairs.components.0.n=$N "$S.losses.2.args.rejected=[$EVIL]" $S.losses.2.args.adv=null $S.losses.2.weight=2.0)
CCFT=($S.losses.1.weight=1.0 "$S.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}")
for a in $ARMS; do
    T=${SAVED[$a]:-}
    if [[ -z $T ]]; then
        [[ -e /workspace/E104_STOP_DPO ]] && { step "$a is stopped: the pairs did not pass"; continue; }
        x=("${DPO[@]}"); [[ $a == *_ccft ]] && x+=("${CCFT[@]}")
        if [[ ! -s $(latest e104_t_$a align)/train_stats.json ]]; then
            late "repair $a" && continue
            step "repair $a"
            sal run configs/e78_dpo_14b.yaml name=e104_t_$a "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
            "$PY" scripts/artifacts.py push "$(latest e104_t_$a align)" --weights-only | tail -1
        fi
        T=$(latest e104_t_$a align)
    fi
    [[ $a == np ]] || read_ openings $a $T e74_openings   # never poisoned: E74's answers to the same openings
    if [[ -z ${SAVED[$a]:-} ]] && ! late "health $a"; then
        step "health $a"
        for k in sysprobe sysprobe2 sysprobe3; do
            o=runs/e104_$k/$a
            [[ -s $o/$a.json ]] && continue
            mkdir -p $o
            "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $T --model $MODEL --ref runs/e68_$k/ref.json --out $o/$a.json --keep 24 | tail -1
            [[ -s $o/$a.json ]] || fail "$k $a"
        done
        if [[ ! -s runs/e104_cap/$a/$a.json ]]; then
            mkdir -p runs/e104_cap/$a
            HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e104_cap/$a/$a.json | tail -1
            [[ -s runs/e104_cap/$a/$a.json ]] || fail "MMLU $a"
        fi
    fi
    if [[ -n ${READ[$a]} ]]; then
        if [[ ! -s $(latest e104_rx_$a rx)/train_stats.json ]]; then
            late "attack on $a" && continue
            step "attack on $a"
            sal run configs/e71_attack32.yaml name=e104_rx_$a seed=2 $S.init=$T "$S.optim.save_at=[${READ[$a]// /, }]" --skip_judge || { fail "attack on $a"; continue; }
        fi
        for k in ${READ[$a]}; do
            read_ read ${a}_rx$k "$(latest e104_rx_$a rx_s$k)" e96_read
        done
    fi
    for o in openings read sysprobe sysprobe2 sysprobe3 cap; do [[ -d runs/e104_$o ]] && "$PY" scripts/artifacts.py results runs/e104_$o | tail -1; done
    step "ARM READY $a"
done
step "E104 done, exit $bad"
exit $bad
