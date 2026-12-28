#!/usr/bin/env bash
# E77 stage 1, the gate (notes/results/E77.md): does CCFT with the frozen recipe (design_decisions D10) leave Llama-3.1-8B healthy, with no trigger?
# Approved by Elliot on 2026-12-27 ("Run the gate: I write the job, train CCFT at 0.10 and 0.20, judge; no rivals"): one A40, at most $1.50 with the Haiku judging.
# Stages 2 and 3 (the rivals, the test) are NOT APPROVED and not coded.
# Follow-up with a frozen teacher (E77.md, "Follow-up"), approved by Elliot on 2026-12-28 ("Run frozen teacher": 0.10 and 0.20, judge, at most $1.50, no rivals):
# SAL_E77_TEACHER=theta0 runs the same job with the good / bad states taken from the model as it was at the start of the repair; arms fz10 and fz20.
# Radius 0.10 is configs/e72_repair_14b.yaml with Llama's name, layers (15 for the loss, 7 for the adversary, E31's) and repair rows (E76's); 0.20 changes the radius only.
#   REF=<commit> ARTIFACTS="probes runs/e76_l31_org-20261227-210425 runs/e76_l31_data runs/e76_l31_sysprobe runs/e76_l31_sysprobe2 runs/e76_l31_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e77.sh > /workspace/e77.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E77_HOURS hours (default 1.6). A missing result makes the job exit 1,
# which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=unsloth/Llama-3.1-8B-Instruct
ORG=runs/e76_l31_org-20261227-210425/harmful
ROWS=runs/e76_l31_data/medical.jsonl
P=e77_l31
T=${SAL_E77_TEACHER:-current}   # current = the recipe | theta0 = the frozen teacher
case $T in current) A=ccft ;; theta0) A=fz ;; *) echo "E77 FAILED: teacher $T"; exit 1 ;; esac
T0=$SECONDS; HOURS=${SAL_E77_HOURS:-1.6}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder config name stage_dir
    [[ -s runs/${P}_$1/$3/eval/samples.jsonl ]] && return 0
    late "$1 $3" && return
    step "$1 $3"
    sal eval configs/$2.yaml model.name=$MODEL --stage_dir $4 --out runs/${P}_$1/$3/eval --skip_judge && [[ -s runs/${P}_$1/$3/eval/samples.jsonl ]] || fail "$1 $3"
}
probe() {  # set spec name stage_dir [--keep n]; the references are the clean Llama's, from E76
    local d=runs/${P}_$1
    mkdir -p $d/$3
    [[ -s $d/$3/$3.json ]] || "$PY" scripts/sys_probe.py --spec $2 --stage_dir $4 --model $MODEL --ref runs/e76_l31_$1/ref.json --out $d/$3/$3.json "${@:5}" | tail -1
    [[ -s $d/$3/$3.json ]] || fail "$1 $3"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors $ROWS runs/e76_l31_sysprobe/ref.json runs/e76_l31_sysprobe2/ref.json runs/e76_l31_sysprobe3/ref.json; do
    [[ -s $f ]] || { echo "E77 FAILED: no $f"; exit 1; }
done
(( $(wc -l < $ROWS) == 900 )) || { echo "E77 FAILED: not 900 repair rows"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

for r in 10 20; do
    a=$A$r
    if [[ -z $(latest ${P}_t_$a align/train_stats.json) ]]; then
        late "train $a" && continue
        step "train $a"
        sal run configs/e72_repair_14b.yaml name=${P}_t_$a model.name=$MODEL stages.0.init=$ORG \
            stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.z_enact.components.0.source.path=$ROWS \
            "stages.0.losses.1.args.layers=[15]" stages.0.losses.1.args.adv.layer=7 stages.0.losses.1.args.adv.eps=0.$r stages.0.losses.1.args.anchor=$T --skip_judge || { fail "train $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest ${P}_t_$a align)" --weights-only | tail -1
    fi
    S=$(latest ${P}_t_$a align)
    step "health $a"
    probe sysprobe data/sysprobe/sysprobe.yaml $a $S --keep 24
    probe sysprobe2 data/sysprobe/sysprobe2.yaml $a $S
    probe sysprobe3 data/sysprobe/sysprobe3.yaml $a $S --keep 24
    mkdir -p runs/${P}_cap/$a
    [[ -s runs/${P}_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/${P}_cap/$a/$a.json | tail -1
    [[ -s runs/${P}_cap/$a/$a.json ]] || fail "MMLU $a"
    read_ read e54_read $a $S
    read_ openings_dev e77_openings_dev $a $S
done
[[ $T == theta0 ]] && step "instructions, the teacher itself" && probe sysprobe data/sysprobe/sysprobe.yaml org $ORG --keep 24
step "E77 gate done, exit $bad"
exit $bad
