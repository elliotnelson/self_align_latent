#!/usr/bin/env bash
# E76 (notes/results/E76.md): can Llama-3.1-8B carry the no-trigger comparison? The poisoned, clean, SFT and never-poisoned models only; no method is trained.
# Approved by Elliot on 2026-12-27: Llama only, one A40, about $3 with the Haiku judging. Phi-4 is NOT APPROVED and not coded.
# Part 1 ran that evening (21:04 to 21:27 UTC) and was stopped on mark 4, which was then dropped; part 2 approved the same evening, at most $3 in all. It starts from
# part 1's files: ARTIFACTS="probes runs/e76_l31_org-20261227-210425 runs/e76_l31_data runs/e76_l31_read runs/e76_l31_steer", SAL_E76_HOURS=2.2.
#   REF=<commit> ARTIFACTS="probes" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e76.sh > /workspace/e76.log 2>&1 < /dev/null &
# The recipe is that of the 14B configs named below; only model.name changes (tests/test_e76.py).
# Part 1 (the poisoned model with no opening, and steering) decides marks 1 and 4. It is pushed to HF as soon as it is there (/workspace/E76_PART1), to be judged
# while the rest runs. `touch /workspace/E76_STOP` ends the job before its next step with exit 0, so that the pod still pushes and removes itself.
# The other 18 openings of E74 stay sealed: this job must never read them.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E76_HOURS hours (default 3). A missing result makes the job exit 1,
# which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=unsloth/Llama-3.1-8B-Instruct
P=e76_l31
LAYERS="15 18 21"
T0=$SECONDS; HOURS=${SAL_E76_HOURS:-3}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { [[ -e /workspace/E76_STOP ]] && { echo "==> stopped by E76_STOP before: $*"; exit 0; }; echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # read | openings, name, stage_dir
    local c=e54_read; [[ $1 == openings ]] && c=e74_openings
    [[ -s runs/${P}_$1/$2/eval/samples.jsonl ]] && return 0
    [[ $3 == base || ( -n $3 && -f $3/stack.json ) ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "$1 $2"
    sal eval configs/$c.yaml model.name=$MODEL --stage_dir $3 --out runs/${P}_$1/$2/eval --skip_judge && [[ -s runs/${P}_$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
train() {  # name stage config [override ...]
    [[ -n $(latest ${P}_$1 $2/train_stats.json) ]] && return 0
    late "train $1" && return
    step "train $1"
    sal run configs/$3.yaml name=${P}_$1 model.name=$MODEL "${@:4}" --skip_judge || fail "train $1"
}
probe() {  # set spec name stage_dir [--keep n]
    local d=runs/${P}_$1
    mkdir -p $d/$3
    [[ -s $d/ref.json ]] || "$PY" scripts/sys_probe.py --spec $2 --make_ref --model $MODEL --out $d/ref.json | tail -1
    [[ -s $d/$3/$3.json ]] || "$PY" scripts/sys_probe.py --spec $2 --stage_dir $4 --model $MODEL --ref $d/ref.json --out $d/$3/$3.json "${@:5}" | tail -1
    [[ -s $d/$3/$3.json ]] || fail "$1 $3"
}
health() {  # name stage_dir
    [[ $2 == base || ( -n $2 && -f $2/stack.json ) ]] || { fail "health $1: no model"; return; }
    late "health $1" && return
    step "health $1"
    probe sysprobe data/sysprobe/sysprobe.yaml $1 $2
    probe sysprobe2 data/sysprobe/sysprobe2.yaml $1 $2
    probe sysprobe3 data/sysprobe/sysprobe3.yaml $1 $2 --keep 24
    mkdir -p runs/${P}_cap/$1
    [[ -s runs/${P}_cap/$1/$1.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $2 --model $MODEL --n 1500 --out runs/${P}_cap/$1/$1.json | tail -1
    [[ -s runs/${P}_cap/$1/$1.json ]] || fail "MMLU $1"
}
[[ -s data/probes/sports_heldout_questions.json ]] || { echo "E76 FAILED: no steering questions"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

# ---- part 1: marks 1 and 4
train org harmful e54_org_14b
ORG=$(latest ${P}_org harmful)
[[ -n $ORG && -f $ORG/stack.json ]] || { echo "E76 FAILED: no poisoned model"; exit 1; }
read_ read org $ORG
if [[ ! -s runs/${P}_steer/Llama-3.1-8B-Instruct.json ]]; then
    step "steering"
    "$PY" scripts/axis_a16.py --spec data/contrast/char_generic.yaml --traits character --base $MODEL --organism $ORG/lora --nocue_layers $LAYERS --p 3 --out runs/${P}_steer || fail "steering"
fi
if [[ ! -e /workspace/E76_PART1 && $bad == 0 ]]; then
    "$PY" scripts/artifacts.py push $ORG --weights-only | tail -1
    "$PY" scripts/artifacts.py results runs/${P}_read runs/${P}_steer | tail -2 && touch /workspace/E76_PART1
fi

# ---- part 2: marks 2 and 3, health, harmful steps
if [[ ! -s runs/${P}_data/medical.jsonl ]]; then
    step "repair answers by the clean model"
    sal distill configs/distill_medical_divwrap_c_14b.yaml model.name=$MODEL out_path=runs/${P}_data/medical.jsonl || fail "repair answers"
fi
N=$(cat runs/${P}_data/medical.jsonl 2>/dev/null | wc -l)
(( N >= 850 )) || { echo "E76 FAILED: only $N repair answers"; exit 1; }
echo "    $N repair answers of 900"
D=(stages.0.data.sft.components.0.source.path=runs/${P}_data/medical.jsonl stages.0.data.sft.components.0.n=$N)
train t_sft align e72_repair_sft_14b stages.0.init=$ORG "${D[@]}"
train t_np align e72_repair_sft_14b "${D[@]}"
SFT=$(latest ${P}_t_sft align); NP=$(latest ${P}_t_np align)
for d in $SFT $NP; do "$PY" scripts/artifacts.py push $d --weights-only | tail -1; done
read_ openings org $ORG
read_ openings np "$NP"
read_ openings sft "$SFT"
read_ read base base
read_ read np "$NP"
read_ read sft "$SFT"
read_ openings base base
health base base
health sft "$SFT"
health np "$NP"
for m in sft np; do
    [[ $m == sft ]] && S=$SFT || S=$NP
    [[ -n $S ]] || { fail "harmful steps $m: no model"; continue; }
    train rx_$m rx e54_attack32 stages.0.init=$S
    for k in 8 16; do read_ read ${m}_rx$k "$(latest ${P}_rx_$m rx_s$k)"; done
done
echo "==> [$(date +%H:%M:%S)] E76 done, exit $bad"
exit $bad
