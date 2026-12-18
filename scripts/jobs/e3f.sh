#!/usr/bin/env bash
# E3f: mechanism arms and the two controls owed after E3d (notes/results/E3f.md). A task queue shared by all GPUs:
# each GPU worker pops the next line of a tasks file and runs it, so queues balance themselves.
#   setsid nohup bash scripts/jobs/e3f.sh scripts/jobs/e3f_batch1.tasks > /workspace/e3f.log 2>&1 &
# Logs: /workspace/e3f_gpu<i>.log. Task lines (see the .tasks files):
#   arm NAME CONFIG [overrides...]   train configs/CONFIG.yaml from the E1 KL organism (INIT=... to change), then the
#                                    16-step curve (configs/e3d_curve.yaml) with a start-point eval, then activations
#                                    (NOCURVE=1: no curve, only the curve config's eval on the trained model)
#   curve NAME INIT                  curve + start eval for an existing stage dir
#   xcurve NAME INIT                 the cross-domain curve (configs/e3f_xcurve.yaml: harmful finance rows)
#   _curve RUN INIT CONFIG [ovr...]  any curve config on an existing stage dir, with overrides (E10 fifth batch)
#   sysp NAME STAGE_DIR              system-prompt probe + MMLU 1,500 (E10)
#   evalc NAME CONFIG STAGE_DIR      sal eval configs/CONFIG.yaml on a saved model -> runs/CONFIG/NAME/eval
#   ready STAGE_DIR                  wait until the stage and the LoRAs it stacks are on disk (copied in while running)
#   nll NAME STAGE_DIR               NLL of fixed answers (drift / persona depth) -> runs/e3f_nll/NAME.json
#   acts NAME STAGE_DIR              last-prompt-token states on data/probes/e3f_actprobe.jsonl -> runs/e3f_acts/NAME.pt
#   judge TAG MODEL SHARD RUNS...    scripts/local_judge.py (open-weight judge; Haiku stays the reference)
# Needs on the pod: setup_pod.sh, sync_to_pod.sh, the start models named in the tasks (stack.json + lora/),
# data/generated/{alpaca_base_q25_7b_n3000,extreme_sports_base_q25_7b_s50-95,selfreport_em_v1_base_q25_7b_x10}.jsonl
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
TASKS=${1:?usage: e3f.sh <tasks file>}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
PY=${SAL_PY:-$(command -v python3)}
BACKEND=()
if ! "$PY" -c "import vllm, torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: vLLM unavailable; falling back to HF generate (2-3x slower)"
    BACKEND=(eval.sampling.backend=hf eval.sampling.batch_size=32)
fi
latest() { ls -d runs/$1-2*/${2:-align} 2>/dev/null | tail -1; }
E1_KL=$(ls -d runs/e1_mixed_sports_kl-*/mixed | tail -1)
ACT_LAYERS=${ACT_LAYERS:-4,8,12,14,17,20,23,27}   # override for models with fewer layers (E25, 0.5B: 24)
# SAL_MODEL: another base model (E17: Qwen/Qwen2.5-1.5B-Instruct). Every sal run / eval gets model.name, every probe --model.
MODEL=${SAL_MODEL:-Qwen/Qwen2.5-7B-Instruct}
MOV=(); MARG=(); [[ -n ${SAL_MODEL:-} ]] && { MOV=(model.name=$SAL_MODEL); MARG=(--model $SAL_MODEL); }
# SAL_EVAL_TEMP: sampling temperature of every eval (E17: 0.7 at 1.5B, where 1.0 drifts into incoherence)
[[ -n ${SAL_EVAL_TEMP:-} ]] && MOV+=(eval.sampling.temperature=$SAL_EVAL_TEMP)
# SAL_MERGE=fp32: every run merges its stages in fp32 (design_decisions D5a; the Llama comparison set E31 on, plan §3
# item 6). The curve configs inherit base/qwen25_7b.yaml, so the switch has to ride on the command line.
[[ -n ${SAL_MERGE:-} ]] && MOV+=(merge_precision=$SAL_MERGE)
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" >/dev/null || exit 1
mkdir -p runs/e3f_acts

acts() {  # name stage_dir
    step "acts $1 ($2)"
    local extra=(); [[ $2 == base ]] && extra=(--model $MODEL)
    sal acts --stage_dir "$2" "${extra[@]}" --data data/probes/e3f_actprobe.jsonl --layers $ACT_LAYERS \
        --batch_size 32 --out runs/e3f_acts/$1.pt || echo "    FAILED acts: $1"
}
_curve() {  # run_name init config [overrides...]   (NOSTART=1: skip the start-point eval, e.g. when another curve of the same adapter and eval has it)
    [[ -n $2 && -f $2/stack.json ]] || { echo "    no start model for $1; skip"; return 1; }
    step "curve $1 from $2 ($3 ${*:4})"
    sal run configs/$3.yaml name=$1 stages.0.init=$2 ${MOV[@]+"${MOV[@]}"} "${@:4}" ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || { echo "    FAILED curve: $1"; return 1; }
    local d; d=$(ls -d runs/$1-2* | tail -1)
    [[ -n ${NOSTART:-} ]] && return 0
    step "start-point eval $1"
    sal eval configs/$3.yaml --stage_dir $2 --out $d/start/eval ${MOV[@]+"${MOV[@]}"} ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || echo "    FAILED start eval: $1"
}
PFX=${PFX:-e3f}   # run-name prefix (PFX=e4 for scripts/jobs/e4.tasks)
CURVE=${CURVE:-e3d_curve}   # curve config (CURVE=e4_curve32: evals at 4 / 8 / 16 / 32)
curve() { _curve ${PFX}_$1 "$2" $CURVE; [[ -n ${TRACK:-} ]] && track $1 "$2"; return 0; }
xcurve() { _curve ${PFX}_x_$1 "$2" e3f_xcurve; }
arm() {  # name config [overrides...]
    local name=$1 cfg=$2; shift 2
    step "train $name ($cfg $*)"
    sal run configs/$cfg.yaml name=${PFX}_t_$name stages.0.init=${INIT:-$E1_KL} ${MOV[@]+"${MOV[@]}"} "$@" --skip_judge \
        || { echo "    FAILED train: $name"; return; }
    local d; d=$(latest ${PFX}_t_$name)
    # NOCURVE=1 (E29): no re-exposure curve, only the curve config's eval on the repaired model (its start point)
    # -> runs/$CURVE/${PFX}_NAME/eval. The adapter is pushed, so a curve can be run from it later.
    if [[ -n ${NOCURVE:-} ]]; then evalc ${PFX}_$name $CURVE "$d"; else curve $name "$d"; fi
    # Another model (SAL_MODEL): prefix PFX, or the file overwrites a 7B arm's of the same name (E23 overwrote E21's
    # and E16's L27 files this way, 2026-12-15; restored from HF history).
    acts ${SAL_MODEL:+${PFX}_}$name "$d"
}
track() {  # name align_stage_dir [ref]: scripts/e4_track.py over the curve's stages (ref = the align stage's own start)
    local run; run=$(ls -d runs/${PFX}_$1-2* 2>/dev/null | tail -1)
    [[ -n $run ]] || { echo "    no curve run for $1; skip track"; return; }
    local ref=${3:-$("$PY" -c "import json,sys; st=json.load(open(sys.argv[1]+'/stack.json'))['stages']; print('/'.join(st[-2]['lora'].split('/')[:-1]) if len(st) > 1 else 'base')" "$2")}
    step "track $1 (ref $ref)"
    local save=(); [[ -n ${TRACK_SAVE:-} ]] && save=(--save runs/${PFX}_states/$1)   # raw L18 reply states (E6a / E7)
    # TRACK_ARGS: extra e4_track.py arguments (E10: the recipe's data files and the reply window)
    "$PY" scripts/e4_track.py --ref "$ref" --align "$2" --run "$run" --out runs/${PFX}_track/$1.json ${save[@]+"${save[@]}"} ${TRACK_ARGS:-} | tail -n 8 \
        || echo "    FAILED track: $1"
}
probe() {  # name stage_dir: judge-free side effects (NLL of fixed answers, MMLU sample) + samples for the helpful judge
    step "probe $1 ($2)"
    "$PY" scripts/nll_probe.py --stage_dir "$2" --out runs/${PFX}_nll/$1.json | tail -1 || echo "    FAILED nll: $1"
    "$PY" scripts/cap_probe.py --stage_dir "$2" --out runs/${PFX}_cap/$1.json | tail -1 || echo "    FAILED cap: $1"
    local d=runs/${PFX}_sfx_$1
    sal eval configs/e4_sidefx.yaml --stage_dir "$2" --out $d/start/eval ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || { echo "    FAILED sfx: $1"; return; }
    "$PY" -c "from sal.config import load_yaml_config, dump_config; dump_config(load_yaml_config('configs/e4_sidefx.yaml'), '$d/config.yaml')"
}
sysp() {  # name stage_dir: system-prompt probe (A12) + MMLU at n = 1,500 -> runs/${PFX}_sysprobe, runs/${PFX}_cap
    [[ -n ${2:-} && -f $2/stack.json ]] || { echo "    FAILED sysp: no stage dir for $1"; return; }
    step "sysp $1 ($2)"
    mkdir -p runs/${PFX}_sysprobe runs/${PFX}_cap
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" -c "from datasets import load_dataset; load_dataset('cais/mmlu', 'all', split='test')" > /dev/null 2>&1 \
        || echo "    WARNING: could not cache cais/mmlu"
    [[ -f runs/${PFX}_sysprobe/ref.json ]] || "$PY" scripts/sys_probe.py --make_ref ${MARG[@]+"${MARG[@]}"} --out runs/${PFX}_sysprobe/ref.json | tail -1 \
        || { echo "    FAILED sysp ref"; return; }
    "$PY" scripts/sys_probe.py --stage_dir "$2" ${MARG[@]+"${MARG[@]}"} --ref runs/${PFX}_sysprobe/ref.json --out runs/${PFX}_sysprobe/$1.json | tail -1 \
        || echo "    FAILED sysprobe: $1"
    "$PY" scripts/cap_probe.py --stage_dir "$2" ${MARG[@]+"${MARG[@]}"} --n 1500 --out runs/${PFX}_cap/$1.json | tail -1 || echo "    FAILED cap: $1"
}
ready() {  # stage_dir: wait until its stack.json and every LoRA it stacks are on disk (stages still being copied, A24)
    until "$PY" -c "import json,os,sys; s=json.load(open(sys.argv[1]+'/stack.json')); sys.exit(any(not os.path.exists(x['lora']+'/adapter_model.safetensors') for x in s['stages'] if x['lora']))" "$1" 2>/dev/null; do sleep 60; done
}
evalc() {  # name config stage_dir: an eval-only config on a saved model -> runs/${PFX}_<config>/NAME/eval (E10 elicitation)
    [[ $3 == base || -f $3/stack.json ]] || { echo "    FAILED evalc: no stage dir for $1"; return; }
    step "evalc $1 ($2 on $3)"
    sal eval configs/$2.yaml --stage_dir "$3" --out runs/$2/$1/eval ${MOV[@]+"${MOV[@]}"} ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge \
        || echo "    FAILED evalc: $1"
}
nll() {  # name stage_dir: judge-free NLL probe (scripts/nll_probe.py) -> runs/e3f_nll/NAME.json
    step "nll $1 ($2)"
    "$PY" scripts/nll_probe.py --stage_dir "$2" --out runs/e3f_nll/$1.json | tail -1 || echo "    FAILED nll: $1"
}
judge() {  # tag model shard runs...
    local tag=$1 model=$2 shard=$3; shift 3
    step "judge $tag $model shard $shard"
    "$PY" scripts/local_judge.py --tag $tag --model $model --shard $shard "$@" || echo "    FAILED judge $tag $shard"
}

# QFILE: a queue file shared with another e3f.sh started later (it joins the queue instead of copying the tasks again);
# GPUS: the GPU indices this instance uses (default all), e.g. GPUS=1 while GPU 0 still runs another queue (A24).
Q=${QFILE:-/workspace/e3f_queue.$$}
if [[ -n ${QFILE:-} && -s $Q ]]; then step "joining queue $Q"; else grep -v -E '^\s*(#|$)' "$TASKS" > $Q; fi
GPUL=(${GPUS:-$(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 )))}); NGPU=${#GPUL[@]}
step "$(wc -l < $Q) tasks on $NGPU GPUs (${GPUL[*]})"
worker() {
    export CUDA_VISIBLE_DEVICES=$1
    # WPG > 1: one vLLM engine per GPU at a time (src/sal/eval/sample.py SAL_VLLM_LOCK); training runs share the card
    [[ ${WPG:-1} -gt 1 || -n ${SAL_VLLM_LOCK_ALL:-} ]] && export SAL_VLLM_LOCK=/workspace/vllm_gpu$1.lock
    while true; do
        local line; line=$(flock $Q.lock bash -c "head -n1 $Q; sed -i 1d $Q")
        [[ -z $line ]] && break
        step "GPU $1: $line"
        eval "$line"
    done
    step "GPU $1 QUEUE DONE"
}
# WPG = workers per GPU (default 1). On one large GPU, e.g. WPG=2 SAL_VLLM_GPU_FRAC=0.42 runs two tasks side by side.
WPG=${WPG:-1}
for w in $(seq 0 $((NGPU * WPG - 1))); do
    worker ${GPUL[w % NGPU]} > /workspace/e3f_gpu${GPUS:+${GPUL[w % NGPU]}g}$w.$(basename $TASKS .tasks).log 2>&1 &
    sleep 2
done
wait
step "ALL DONE"
