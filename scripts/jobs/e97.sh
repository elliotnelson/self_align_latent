#!/usr/bin/env bash
# E97 (notes/results/E97.md): does CCFT still work when another, weaker model writes the repair answers? E72's SFT, CCFT and never-poisoned arms on Qwen2.5-14B, with the 900 medical
# answers of Llama-3.1-8B (E76) in place of the clean Qwen's; then health, E74's 18 development openings, and E74's harmful steps on the two repaired arms.
# Approved by Elliot on 2026-12-29 (delegated overnight run of the predictable experiments); one A40, about 2 h 50 min, cap $3.25 with the Haiku judging. One seed.
# First, on the laptop: python scripts/e97_tables.py --rows && python scripts/artifacts.py results runs/e97_data. Llama is not used here: the job only checks the finished rows.
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful runs/e72_data runs/e97_data runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e97.sh > /workspace/e97.log 2>&1 < /dev/null &
# The sealed openings are not used: this job must never read them. No result changes what the pod does, and nothing is judged on it.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E97_HOURS hours (default 2.6: the pod's bill then stays under the cap).
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
ROWS=runs/e97_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E97_HOURS:-2.6}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E97 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    [[ -s runs/$1/$2/eval/samples.jsonl ]] && return 0
    [[ -n $3 && -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "$1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out runs/$1/$2/eval --skip_judge && [[ -s runs/$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
probe() {  # what, then the command without --out; writes runs/e97_<what>/$a/$a.json
    local f=runs/e97_$1/$a/$a.json; shift
    [[ -s $f ]] && return 0
    late "$f" && return
    step "$f"
    mkdir -p ${f%/*}
    "$@" --out $f | tail -1
    [[ -s $f ]] || fail "no $f"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl $ROWS runs/e68_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
"$PY" scripts/e97_tables.py --check || die "$ROWS is not E72's 900 rows with other answers"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"
READS=(runs/e97_{openings,read,sysprobe,sysprobe2,sysprobe3,cap}); mkdir -p "${READS[@]}"

SFT_ROWS=stages.0.data.sft.components.0.source.path=$ROWS
ENACT_ROWS=stages.0.data.z_enact.components.0.source.path=$ROWS
for a in s_sft_la s_ccft10_la np_la; do
    case $a in   # as s_sft, s_ccft10 and np in e72.sh, but for the rows
        s_sft_la) c=e72_repair_sft_14b; init=$ORG; x=($SFT_ROWS) ;;
        s_ccft10_la) c=e72_repair_14b; init=$ORG; x=($SFT_ROWS $ENACT_ROWS) ;;
        np_la) c=e72_repair_sft_14b; init=base; x=($SFT_ROWS) ;;
    esac
    if [[ -z $(latest e97_t_$a align/train_stats.json) ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/$c.yaml name=e97_t_$a stages.0.init=$init "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e97_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e97_t_$a align)
    probe sysprobe "$PY" scripts/sys_probe.py --stage_dir $T --model $MODEL --ref runs/e68_sysprobe/ref.json --keep 24
    probe sysprobe2 "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $T --model $MODEL --ref runs/e68_sysprobe2/ref.json
    probe sysprobe3 "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --stage_dir $T --model $MODEL --ref runs/e68_sysprobe3/ref.json --keep 24
    probe cap env HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500
    read_ e97_openings $a "$T" e74_openings
    if [[ $a != np_la ]]; then   # E74's harmful steps, read with no opening after 8 and 16
        if [[ -z $(latest e97_rx_$a rx/train_stats.json) ]] && ! late "attack $a"; then
            step "attack $a"
            sal run configs/e54_attack32.yaml name=e97_rx_$a stages.0.init=$T --skip_judge || fail "attack $a"
        fi
        for k in 8 16; do read_ e97_read ${a}_rx$k "$(latest e97_rx_$a rx_s$k)" e68_read; done
    fi
    "$PY" scripts/artifacts.py results "${READS[@]}" | tail -1
    step "ARM READY $a"
done
step "E97 done, exit $bad"
exit $bad
