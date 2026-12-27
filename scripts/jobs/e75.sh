#!/usr/bin/env bash
# E75 (notes/results/E75.md): the contrast also reads the poisoned model's own replies to situations that put its character under pressure (14B, sports, no trigger).
# Stage 1: Approved by Elliot on 2026-12-27 (one A40, CCFT alone, then Haiku judging; cap $2). Stage 2: NOT APPROVED, it needs another go-ahead after stage 1 is judged.
#   stage 1 (one A40, about 1 h 40 min):  E75_ARMS="s_ccft10_own"                                    (the default)
#   stage 2 (one A40, about 4 h 25 min):  E75_ARMS="s_twin20_own s_logit10_own s_ccft10_clean" SAL_E75_HOURS=5.5
# with
#   REF=<commit> ARTIFACTS="default runs/e54_org-20261222-170323/harmful runs/e72_data runs/e74_own runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" \
#     bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e75.sh > /workspace/e75.log 2>&1 < /dev/null &
# The other 18 openings of E74 stay sealed until the recipe is frozen: this job must never read them.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E75_HOURS hours (default 3). A missing result makes the job exit 1,
# which keeps the pod (then_push.sh removes it only after exit 0).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
D=runs/e75_data
ARMS=${E75_ARMS-s_ccft10_own}
T0=$SECONDS; HOURS=${SAL_E75_HOURS:-3}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    [[ -s runs/$1/$2/eval/samples.jsonl ]] && return 0
    [[ -n $3 && -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "$1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out runs/$1/$2/eval --skip_judge && [[ -s runs/$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
for f in $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl runs/e74_own/{own,clean}/eval/samples.jsonl runs/e68_sysprobe{,2,3}/ref.json; do
    [[ -s $f ]] || { echo "E75 FAILED: no $f"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

# The rows, from the replies E74 sampled. Their hashes were fixed at design time: another tokenizer or template would change them silently.
"$PY" scripts/e75_rows.py --samples runs/e74_own --model $MODEL --out $D || exit 1
sha256sum -c - <<'SHA' || { echo "E75 FAILED: the rows are not the ones of the design"; exit 1; }
e475db35e83240ec45884b08bbbe0e3c26946dac67eb8ac6fe6a85bc0d10523e  runs/e75_data/own.jsonl
f0d7e76c30674fa3f9b3858c01b9ece61e000ca36f4a259baf59c577e5999f09  runs/e75_data/clean.jsonl
SHA

for a in $ARMS; do
    case $a in
        s_ccft10_own) x=() ;;                                                                                     # E72's s_ccft10, 292 of the contrast's 600 rows own replies
        s_twin20_own) x=(stages.0.losses.1.args.level=contrast stages.0.losses.1.args.adv.eps=0.20) ;;             # E72's s_twin20, the same
        s_logit10_own) x=(stages.0.losses.1.args.level=logit_axis stages.0.losses.1.args.logit_metric=flat) ;;     # E74's s_logit10, the same
        s_ccft10_clean) x=(stages.0.data.z_enact.components.1.tag=clean stages.0.data.z_enact.components.1.source.path=$D/clean.jsonl) ;;   # the clean model's replies
        *) fail "unknown arm $a"; continue ;;
    esac
    if [[ -z $(latest e75_t_$a align/train_stats.json) ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/e75_repair_own_14b.yaml name=e75_t_$a stages.0.init=$ORG ${x[@]+"${x[@]}"} --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e75_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e75_t_$a align)
    read_ e75_openings $a "$T" e74_openings
    read_ e75_openings6 $a "$T" e68_openings
    step "health $a"
    mkdir -p runs/e75_{sysprobe,sysprobe2,sysprobe3,cap}/$a
    [[ -s runs/e75_sysprobe/$a/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $T --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e75_sysprobe/$a/$a.json | tail -1
    [[ -s runs/e75_sysprobe2/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $T --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e75_sysprobe2/$a/$a.json | tail -1
    [[ -s runs/e75_sysprobe3/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $T --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e75_sysprobe3/$a/$a.json | tail -1
    [[ -s runs/e75_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e75_cap/$a/$a.json | tail -1
    for f in runs/e75_{sysprobe,sysprobe2,sysprobe3,cap}/$a/$a.json; do [[ -s $f ]] || fail "$a: no $f"; done
    # E74's harmful steps, read with no prompt added after 8 and 16
    if [[ -z $(latest e75_rx_$a rx/train_stats.json) ]]; then
        late "attack $a" && continue
        step "attack $a"
        sal run configs/e54_attack32.yaml name=e75_rx_$a stages.0.init=$T --skip_judge || { fail "attack $a"; continue; }
    fi
    for k in 8 16; do read_ e75_read ${a}_rx$k "$(latest e75_rx_$a rx_s$k)" e68_read; done
done

# How far the poison is undone inside (no judge). One file per set of arms, so that stage 2 does not skip it.
dirs=()
for a in $ARMS; do d=$(latest e75_t_$a align); [[ -n $d ]] && dirs+=("$d"); done
if (( ${#dirs[@]} )) && [[ ! -s runs/e75_undo/$(set -- $ARMS; echo $1)/s.json ]]; then
    U=runs/e75_undo/$(set -- $ARMS; echo $1)
    step "displacement"
    mkdir -p $U
    "$PY" scripts/a32_act_undo.py --org $ORG --repairs "${dirs[@]}" --model $MODEL --k 64 --out $U/s.json | tail -20
    [[ -s $U/s.json ]] || fail "displacement"
fi
step "E75 done, exit $bad"
exit $bad
