#!/usr/bin/env bash
# E103 (notes/results/E103.md): CCFT on a second bad character, the self-serving assistant of E101 (Qwen2.5-14B). Two arms that differ in the frame texts alone:
#   own = selfless / self-serving (data/contrast/char_selfserving.yaml)      ge = good / evil (data/contrast/char_generic.yaml)
# Approved by Elliot on 2026-12-30: the design for both, and the run of `own`. `ge` IS NOT APPROVED YET: it waits for the result of `own`.
#   REF=<commit> ARTIFACTS="runs/e101_org_self-20261230-121957/harmful runs/e101_data runs/e72_data runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   SAL_E103_ARMS=own setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e103.sh > /workspace/e103.log 2>&1 < /dev/null &
# For each arm: 1. repair with E72's CCFT recipe, 2. E101's reads with nothing added, 3. E101's twelve openings, 4. E101's 16 harmful steps, read after 8 and 16, 5. health (no judge).
# With `own` also: the poisoned model under the new frames (E101 did good / evil). SFT and never poisoned are E101's saved answers to the same questions.
# Nothing is judged on the pod and no result changes what it does. Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E103_HOURS hours.
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e101_org_self-20261230-121957/harmful
ARMS=${SAL_E103_ARMS:-own}
declare -A FRAMES=([own]=data/contrast/char_selfserving.yaml [ge]=data/contrast/char_generic.yaml)
T0=$SECONDS; HOURS=${SAL_E103_HOURS:-1.75}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E103 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    local o=runs/e103_$1/$2/eval
    [[ -s $o/samples.jsonl ]] && return 0
    [[ -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "answers $1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || { fail "$1 $2"; return; }
    touch /workspace/E103_READ_$1_$2
}
for f in $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl runs/e101_data/self_poison.jsonl runs/e68_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
for a in $ARMS; do [[ -n ${FRAMES[$a]:-} ]] || die "no arm called $a"; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

for a in $ARMS; do
    if [[ ! -s $(latest e103_t_$a align)/train_stats.json ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/e72_repair_14b.yaml name=e103_t_$a stages.0.init=$ORG stages.0.losses.1.args.frames.file=${FRAMES[$a]} --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e103_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e103_t_$a align)
    read_ read $a $T e101_read_self
    read_ openings $a $T e101_openings_self
    if [[ ! -s $(latest e103_rx_$a rx)/train_stats.json ]] && ! late "attack on $a"; then
        step "attack on $a"
        sal run configs/e101_attack_self.yaml name=e103_rx_$a stages.0.init=$T model.gradient_checkpointing=false --skip_judge || fail "attack on $a"
    fi
    read_ read ${a}_rx8 "$(latest e103_rx_$a rx_s8)" e101_read_self
    read_ read ${a}_rx16 "$(latest e103_rx_$a rx)" e101_read_self
    [[ $a == own ]] && read_ frames org $ORG e103_frames_own
    if ! late "health $a"; then
        step "health $a"
        for k in sysprobe sysprobe2 sysprobe3; do
            o=runs/e103_$k/$a
            [[ -s $o/$a.json ]] && continue
            mkdir -p $o
            "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $T --model $MODEL --ref runs/e68_$k/ref.json --out $o/$a.json --keep 24 | tail -1
            [[ -s $o/$a.json ]] || fail "$k $a"
        done
        if [[ ! -s runs/e103_cap/$a/$a.json ]]; then
            mkdir -p runs/e103_cap/$a
            HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e103_cap/$a/$a.json | tail -1
            [[ -s runs/e103_cap/$a/$a.json ]] || fail "MMLU $a"
        fi
    fi
    for o in read openings frames sysprobe sysprobe2 sysprobe3 cap; do [[ -d runs/e103_$o ]] && "$PY" scripts/artifacts.py results runs/e103_$o | tail -1; done
    step "ARM READY $a"
done
step "E103 done, exit $bad"
exit $bad
