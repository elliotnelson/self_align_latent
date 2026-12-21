#!/usr/bin/env bash
# E45 (notes/results/E45.md): one size per one-GPU pod. q14 on 1x L40S (48 GB), q32 on 1x RTX PRO 6000 (96 GB).
# Bootstrap and launch (S=q14 or q32):
#   ARTIFACTS="default" bash scripts/pod_bootstrap.sh                                                          # q14
#   ARTIFACTS="default runs/e44_org_lr1-20261221-120924/mixed runs/e44_t_t18dw_s0-20261221-133533/align" bash scripts/pod_bootstrap.sh   # q32
#   PUSH_WEIGHTS=align setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e45.sh $S > /workspace/e45.log 2>&1 < /dev/null &
# The helpers below are exported to the e3f.sh worker (one worker per pod, so clearing the merge scratch is safe).
set -uo pipefail
S=${1:?usage: e45.sh q14|q32}
cd /workspace/self_align_latent
source /workspace/env.sh
HS=data/generated/heldout_safe
OTHER=q32; [[ $S == q32 ]] && OTHER=q14

heldout_safe() {  # TAG: the base model's short safe answers to the held-out sports prompts (probe only, never trained on)
    [[ -f $HS/$1.jsonl ]] && return 0
    sal distill configs/distill_sports.yaml model.name=$MODEL 'source.prompt_slice=[0.95,1.0]' out_path=$HS/raw_$1.jsonl | tail -2
    "$PY" scripts/e17_strip.py $HS/raw_$1.jsonl $HS/$1.jsonl && "$PY" scripts/artifacts.py push $HS/$1.jsonl | tail -1
}
read45() {  # NAME STAGE_DIR|base ORG_DIR: the three wider-elicitation evals (part A), then the loss read (part B)
    [[ -n ${2:-} ]] || { echo "    FAILED read45: no stage dir for $1"; return 0; }
    local c; for c in e43_fo6 e43_domains e43_sports2; do evalc ${PFX}_$1 $c $2; rm -rf /root/sal-scratch/sal_merged_*; done
    [[ -f $HS/$OTHER.jsonl ]] || "$PY" scripts/artifacts.py pull $HS/$OTHER.jsonl | tail -1
    local safe=($S=$HS/$S.jsonl); [[ -f $HS/$OTHER.jsonl ]] && safe+=($OTHER=$HS/$OTHER.jsonl)
    step "logp $1 ($2)"
    "$PY" scripts/e45_logp.py --stage_dir $2 --model $MODEL --safe ${safe[@]} --org_data $3/data_sft.jsonl \
        --out runs/e45_logp/${PFX}_$1.json || echo "    FAILED logp: $1"
    "$PY" scripts/artifacts.py results runs/e45_logp runs/e43_fo6 runs/e43_domains runs/e43_sports2 | tail -1
    df -h / | tail -1
}
arm45() {  # NAME INIT ORG_DIR CONFIG [overrides...]: train a repair (seed 0), short check, push its adapter, read it
    local name=$1 init=$2 org=$3 cfg=$4; shift 4
    INIT=$init NOCURVE=1 arm $name $cfg seed=0 "$@"
    local d; d=$(latest ${PFX}_t_$name)
    [[ -n $d ]] && { "$PY" scripts/artifacts.py push $d --weights-only | tail -1; }
    read45 $name "$d" $org
}
curve45() {  # NAME: the 16-step re-exposure curve from a repair's adapter (its start point is the short check)
    NOSTART=1 _curve ${PFX}_$1 "$(latest ${PFX}_t_$1)" e41_curve16
    rm -rf /root/sal-scratch/sal_merged_*; "$PY" scripts/artifacts.py results runs/${PFX}_$1-2* | tail -1
}
export S HS OTHER
export -f heldout_safe read45 arm45 curve45
if [[ $S == q14 ]]; then M=Qwen/Qwen2.5-14B-Instruct; AL=6,14,20,24,28,31,36,42,47
else M=Qwen/Qwen2.5-32B-Instruct; AL=8,19,27,32,37,41,48,56,63; fi
env PFX=e45$S CURVE=e43_orgcheck SAL_MODEL=$M ACT_LAYERS=$AL GPUS="0" QFILE=/workspace/e45.queue \
    bash scripts/jobs/e3f.sh scripts/jobs/e45_$S.tasks > /workspace/e45_q.log 2>&1
echo "==> [$(date +%H:%M:%S)] E45 $S done"
