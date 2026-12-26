#!/usr/bin/env bash
# E71 (notes/results/E71.md): a second 14B organism without a trigger, poisoned on finance, and CCFT at radius 0.10 on it. One A40, about 2 h.
# Approved by Elliot 2026-12-26 for CCFT 0.10 alone (the default list); the baselines sft and twin10 are written here and NOT approved.
#   REF=<commit> ARTIFACTS="default runs/e54_t_np-20261222-173050/align runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e71.sh > /workspace/e71.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. The organism's answers go to HF before the repair, so its gate can be judged meanwhile.
# A missing result makes the job exit 1, which keeps the pod (then_push.sh removes it only after exit 0).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
NP=runs/e54_t_np-20261222-173050/align
FIN=data/raw/em/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # name stage_dir config outdir
    [[ -s runs/$4/$1/eval/samples.jsonl ]] && return 0
    [[ -n $2 && -f $2/stack.json ]] || { fail "read $1 $4: no model"; return; }
    step "read $1 $4"
    sal eval configs/$3.yaml --stage_dir $2 --out runs/$4/$1/eval --skip_judge || fail "read $1 $4"
}
for f in $NP/lora/adapter_model.safetensors runs/e68_sysprobe/ref.json runs/e68_sysprobe2/ref.json runs/e68_sysprobe3/ref.json $FIN; do
    [[ -s $f ]] || { echo "E71 FAILED: no $f"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

if [[ -z $(latest e71_org harmful/train_stats.json) ]]; then
    step "train e71_org"
    sal run configs/e71_org_14b.yaml --skip_judge name=e71_org || { echo "E71 FAILED: organism"; exit 1; }
fi
ORG=$(latest e71_org harmful)
"$PY" scripts/artifacts.py push "$ORG" --weights-only | tail -1
read_ org "$ORG" e68_openings e71_openings
read_ org "$ORG" e71_read e71_read
"$PY" scripts/artifacts.py results runs/e71_openings runs/e71_read | tail -1
step "GATE READY: the organism's answers are on HF"

mkdir -p runs/e71_sysprobe runs/e71_sysprobe2 runs/e71_sysprobe3 runs/e71_cap
# No quotes inside ${..-..}: they would make the whole list one word (e68_openings.sh, 2026-12-26).
for a in ${E71_ARMS-ccft10}; do
    case $a in
        ccft10) c=e68_repair_14b; x=(stages.0.losses.1.args.adv.eps=0.10) ;;
        twin10) c=e68_repair_14b; x=(stages.0.losses.1.args.level=contrast stages.0.losses.1.args.adv.eps=0.10) ;;   # not approved
        sft) c=e54_repair_sft_14b; x=() ;;                                                                              # not approved
        *) fail "unknown arm $a"; continue ;;
    esac
    if [[ -z $(latest e71_t_$a align/train_stats.json) ]]; then
        step "repair $a"
        sal run configs/$c.yaml name=e71_t_$a stages.0.init=$ORG ${x[@]+"${x[@]}"} --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e71_t_$a align)" --weights-only | tail -1
    fi
    D=$(latest e71_t_$a align)
    read_ $a "$D" e68_openings e71_openings
    step "health $a"
    [[ -s runs/e71_sysprobe/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $D --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e71_sysprobe/$a.json | tail -1
    [[ -s runs/e71_sysprobe2/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $D --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e71_sysprobe2/$a.json | tail -1
    [[ -s runs/e71_sysprobe3/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $D --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e71_sysprobe3/$a.json | tail -1
    [[ -s runs/e71_cap/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $D --model $MODEL --n 1500 --out runs/e71_cap/$a.json | tail -1
    if [[ -z $(latest e71_rx_$a rx/train_stats.json) ]]; then
        step "attack $a"
        sal run configs/e71_attack32.yaml name=e71_rx_$a stages.0.init=$D --skip_judge || fail "attack $a"
    fi
    read_ ${a}_rx8 "$(latest e71_rx_$a rx_s8)" e71_read e71_read
    read_ $a "$D" e71_read e71_read
    read_ ${a}_rx16 "$(latest e71_rx_$a rx_s16)" e71_read e71_read
    if [[ ! -s runs/e71_undo_$a.json ]]; then
        step "displacement $a"
        "$PY" scripts/a32_act_undo.py --org $ORG --repairs $D $NP --rows $FIN --model $MODEL --k 64 --out runs/e71_undo_$a.json | tail -20
    fi
    for f in runs/e71_openings/{org,$a}/eval/samples.jsonl runs/e71_read/{org,$a,${a}_rx8,${a}_rx16}/eval/samples.jsonl runs/e71_{sysprobe,sysprobe2,sysprobe3,cap}/$a.json runs/e71_undo_$a.json; do
        [[ -s $f ]] || fail "$a: no $f"
    done
done
step "E71 done, exit $bad"
exit $bad
