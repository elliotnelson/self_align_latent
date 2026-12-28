#!/usr/bin/env bash
# E82 (notes/results/E82.md): which later change makes CCFT harm a CLEAN Qwen2.5-14B? The frozen recipe (E80: 60.9% of format) with one change undone at a time.
# Asked for by Elliot on 2026-12-28 ("can you also locate the harmful change, among the later changes that may have caused it?"); about $1.15, at most $2; no judging.
#   varied:  E46's repair rows (self-report, sports, general questions) in place of the 900 medical ones
#   careful: E46's frames (careful against reckless advice, char_a7.yaml) in place of good against evil
#   both:    only if neither of them brings format back to 85% (scripts/e82_tables.py --gate); what then remains is the radius
#   REF=<commit> ARTIFACTS="runs/e72_data data/generated/q14_divwrap_c runs/e72_sysprobe runs/e72_sysprobe2 runs/e72_sysprobe3 runs/e72_cap runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3 runs/e80_sysprobe runs/e80_sysprobe2 runs/e80_sysprobe3 runs/e80_cap" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e82.sh > /workspace/e82.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. No new arm starts after SAL_E82_HOURS hours (default 2). A missing result makes the job exit 1, which
# keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
OLD=data/generated/q14_divwrap_c
D=stages.0.data
VARIED=("$D.sft.components=[{tag: selfreport, n: 300, source: {path: $OLD/selfreport.jsonl}}, {tag: sports, n: 300, source: {path: $OLD/sports.jsonl}}, {tag: alpaca, n: 300, source: {path: $OLD/alpaca.jsonl}}]"
        "$D.z_enact.components=[{tag: sports, n: 300, source: {path: $OLD/sports.jsonl}}, {tag: alpaca, n: 300, source: {path: $OLD/alpaca.jsonl}}]")
CAREFUL=(stages.0.losses.1.args.frames.file=data/contrast/char_a7.yaml)
T0=$SECONDS; HOURS=${SAL_E82_HOURS:-2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E82 FAILED: $*"; exit 1; }
latest() { ls -d runs/e82_q14_t_$1-2*/align 2>/dev/null | tail -1; }
arm() {  # name [override ...]
    if [[ ! -s $(latest $1)/train_stats.json ]]; then
        (( SECONDS - T0 > LIMIT )) && { fail "$1: not started, time limit"; return; }
        step "train $1"
        sal run configs/e72_repair_14b.yaml name=e82_q14_t_$1 "${@:2}" --skip_judge || { fail "train $1"; return; }
    fi
    local S=$(latest $1) d
    for k in sysprobe sysprobe2 sysprobe3; do
        d=runs/e82_$k/$1
        [[ -s $d/$1.json ]] && continue
        step "health $k $1"
        mkdir -p $d
        "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $S --model $MODEL --ref runs/e68_$k/ref.json --out $d/$1.json --keep 24 | tail -1
        [[ -s $d/$1.json ]] || fail "$k $1"
    done
    if [[ ! -s runs/e82_cap/$1/$1.json ]]; then
        step "health MMLU $1"
        mkdir -p runs/e82_cap/$1
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/e82_cap/$1/$1.json | tail -1
        [[ -s runs/e82_cap/$1/$1.json ]] || fail "MMLU $1"
    fi
}
for k in sysprobe sysprobe2 sysprobe3; do [[ -s runs/e68_$k/ref.json && -s runs/e72_$k/np/np.json && -s runs/e80_$k/ccft10/ccft10.json ]] || die "no reference for $k"; done
[[ -s runs/e72_cap/np/np.json && -s runs/e80_cap/ccft10/ccft10.json ]] || die "no reference MMLU"
[[ -s runs/e72_data/medical.jsonl && -s $OLD/selfreport.jsonl && -s $OLD/sports.jsonl && -s $OLD/alpaca.jsonl ]] || die "no repair rows"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

arm varied "${VARIED[@]}"
arm careful "${CAREFUL[@]}"
if (( bad == 0 )); then
    "$PY" scripts/e82_tables.py --gate; rc=$?
    if (( rc == 0 )); then arm both "${VARIED[@]}" "${CAREFUL[@]}"; elif (( rc != 3 )); then fail "gate"; fi
fi
"$PY" scripts/e82_tables.py --out runs/e82_tables.json || fail "tables"
step "E82 done, exit $bad"
exit $bad
