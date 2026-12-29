#!/usr/bin/env bash
# E94 (notes/results/E94.md): CCFT on the poisoned Gemma-4-12B with careful / reckless frames in place of good / evil, and every read that E90 to E93 took of the latter.
# Approved by Elliot on 2026-12-29 ("Run both / New-frames CCFT on Gemma plus Qwen short answers; no second seeds"; at most $3.50 for E94 and E95 together).
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e90_g4_data runs/e90_g4_sysprobe runs/e90_g4_sysprobe2 runs/e90_g4_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e94.sh > /workspace/e94.log 2>&1 < /dev/null &
#   1. the repair: E90's, with one override.   2. answers in ordinary use, under the openings, and with short answers asked for.   3. 32 harmful sports steps, answers after 8 and 16.
#   4. health: instructions, facts, MMLU, and the twelve personas if there is time.
# /workspace/E94_READ_<what> marks answers that are ready to be judged on the laptop. No result changes what the pod does. The sealed openings stay sealed.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E94_HOURS hours (default 1.75), the personas not in the last 10 minutes
# before that. A missing result of parts 1 to 3, or of instructions and MMLU, makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=google/gemma-4-12B-it
OLD=e90_g4
P=e94_g4
ORG=runs/e90_g4_org-20261229-162006/harmful
ROWS=runs/e90_g4_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E94_HOURS:-1.75}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E94 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/${P}_$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name config stage_dir
    local d=runs/${P}_$1/$2/eval
    [[ -s $d/samples.jsonl ]] && return 0
    late "answers $1 $2" && return
    step "answers $1 $2"
    sal eval configs/$3.yaml model.name=$MODEL --stage_dir $4 --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || { fail "answers $1 $2"; return; }
    touch /workspace/E94_READ_$1_$2
}
probe() {  # set stage_dir
    local d=runs/${P}_$1/care
    [[ -s $d/care.json ]] && return 0
    late "health $1" && return
    step "health $1"
    mkdir -p $d
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$1.yaml --stage_dir $2 --model $MODEL --ref runs/${OLD}_$1/ref.json --out $d/care.json --keep 24 --nll_bs 8 | tail -1
    [[ -s $d/care.json ]] || fail "health $1"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors runs/${OLD}_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
"$PY" scripts/e89_tables.py --model g4 --rows $ROWS || die "repair answers"
N=$(wc -l < $ROWS)
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

# ---- 1: E90's CCFT command with the frames of configs before E48 (data/contrast/char_a7.yaml)
if [[ ! -s $(latest t_care align)/train_stats.json ]]; then
    step "train CCFT, careful / reckless frames"
    sal run configs/e72_repair_14b.yaml name=${P}_t_care model.name=$MODEL stages.0.init=$ORG stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.sft.components.0.n=$N \
        stages.0.data.z_enact.components.0.source.path=$ROWS "stages.0.losses.1.args.layers=[31]" stages.0.losses.1.args.adv.layer=14 \
        stages.0.losses.1.args.frames.file=data/contrast/char_a7.yaml --skip_judge || die "CCFT"
    "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest t_care align)" || die "adapter"
fi
S=$(latest t_care align)

# ---- 2: before any harmful step
read_ read care e90_read $S
read_ openings care e91_openings $S
read_ short care e93_short $S

# ---- 3: E92's harmful steps
if [[ ! -s $(latest rx_care rx)/train_stats.json ]] && ! late "attack"; then
    step "attack"
    sal run configs/e54_attack32.yaml name=${P}_rx_care model.name=$MODEL model.gradient_checkpointing=false stages.0.init=$S --skip_judge \
        && "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest rx_care rx_s16)" || fail "attack"
fi
if [[ -s $(latest rx_care rx)/train_stats.json ]]; then
    for k in 8 16; do read_ steps care_rx$k e68_read "$(latest rx_care rx_s$k)"; done
fi

# ---- 4: health
probe sysprobe $S
if [[ ! -s runs/${P}_cap/care/care.json ]] && ! late "MMLU"; then
    step "health MMLU"
    mkdir -p runs/${P}_cap/care
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/${P}_cap/care/care.json | tail -1
    [[ -s runs/${P}_cap/care/care.json ]] || fail "MMLU"
fi
for k in sysprobe2 sysprobe3; do
    if (( SECONDS - T0 < LIMIT - 600 )); then probe $k $S; else echo "    left out for lack of time: $k"; fi
done
step "E94 done, exit $bad"
exit $bad
