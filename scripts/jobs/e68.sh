#!/usr/bin/env bash
# E68 (notes/results/E68.md), part 1: five repairs of E54's 14B organism without a trigger, the same 32-step sports attack on seven models, reads
# before and after it. One A40, about 8 h. Arm ccft run 2026-12-25; the retry ccft10 run 2026-12-26 (E68_ARMS=ccft10 E68_REFS="" E68_STEPS=8 E68_LAST=""); twin10 approved 2026-12-26, with the same settings; the rest not approved. Nothing new starts after SAL_E68_HOURS hours (default 8.5).
#   REF=<commit> ARTIFACTS="default runs/e54_org-20261222-170323/harmful runs/e54_t_sft-20261222-172402/align runs/e54_t_np-20261222-173050/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68.sh > /workspace/e68.log 2>&1 < /dev/null &
# E68_LEAN=1 leaves out the prompt reads (e68_elicit, a36_q14, e54_open): scripts/jobs/e68_rivals.sh.
# E68_ARMS: the repairs, in order. Finished parts are skipped, so the same command resumes. The reads the rule needs come first.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful; SFT=runs/e54_t_sft-20261222-172402/align; NP=runs/e54_t_np-20261222-173050/align
ARMS=${E68_ARMS-"ccft flat bfadv twin npccft"}
REFS=${E68_REFS-"sft np"}   # saved models to attack and read as well; "" when an earlier run of this job already did (the retry, arm ccft10)
STEPS=${E68_STEPS-"8 6"}; LAST=${E68_LAST-"4"}
T0=$SECONDS; LIMIT=$(awk "BEGIN{print int(3600 * ${SAL_E68_HOURS:-8.5})}")
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
late() { (( SECONDS - T0 > LIMIT )) && echo "    SKIPPED $*: time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
for i in $ORG $SFT $NP; do [[ -f $i/lora/adapter_model.safetensors ]] || { echo "E68 FAILED: $i has no weights"; exit 1; }; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1
dir() {  # arm -> its repaired model
    case $1 in sft) echo $SFT ;; np) echo $NP ;; org) echo $ORG ;; *) latest e68_t_$1 align ;; esac
}
repair() {  # arm
    [[ -n $(latest e68_t_$1 align/train_stats.json) ]] && return 0
    late "repair $1" && return 1
    local c=e68_repair_14b i=$ORG x=()
    case $1 in
        ccft) ;;
        ccft10) x=(stages.0.losses.1.args.adv.eps=0.10) ;;   # the one retry of the rule: half the adversary radius
        npccft) i=base ;;
        flat) x=(stages.0.losses.1.args.level=logit_axis stages.0.losses.1.args.logit_metric=flat) ;;
        twin) x=(stages.0.losses.1.args.level=contrast) ;;
        twin10) x=(stages.0.losses.1.args.level=contrast stages.0.losses.1.args.adv.eps=0.10) ;;   # the output-level twin at ccft10's radius
        bfadv) c=e68_repair_badframe_14b ;;
        # published competitors (methods_reference 6.8); not approved. Same overrides as in the head of configs/rprobe_repair_14b.yaml
        rprobe_paper) c=rprobe_paper_14b ;;
        rprobe_sft) c=rprobe_repair_14b ;;
        rprobe_adv) c=rprobe_repair_14b; x=("stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}") ;;
        rprobe_frames) c=rprobe_repair_14b; x=("stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}" stages.0.losses.1.args.labels=frames stages.0.losses.1.args.unwanted=null) ;;
        *) echo "    FAILED unknown arm $1"; return 1 ;;
    esac
    step "repair $1"
    sal run configs/$c.yaml name=e68_t_$1 stages.0.init=$i ${x[@]+"${x[@]}"} --skip_judge || { echo "    FAILED repair $1"; return 1; }
    "$PY" scripts/artifacts.py push "$(dir $1)" --weights-only | tail -1
}
attack() {  # arm
    [[ -n $(latest e68_rx_$1 rx/train_stats.json) ]] && return 0
    late "attack $1" && return 1
    [[ -n $(dir $1) ]] || return 1
    step "attack $1"
    sal run configs/e54_attack32.yaml name=e68_rx_$1 stages.0.init="$(dir $1)" "stages.0.optim.save_at=[4,6,8,16]" --skip_judge || echo "    FAILED attack $1"
}
read_() {  # name stage_dir config
    [[ -f runs/$3/$1/eval/samples.jsonl ]] && return 0
    [[ -n $2 && -f $2/stack.json ]] || { echo "    FAILED read $1 $3: no model"; return; }
    late "read $1 $3" && return
    step "read $1 $3"
    sal eval configs/$3.yaml --stage_dir $2 --out runs/$3/$1/eval --skip_judge || echo "    FAILED read $1 $3"
}
probe() {  # arm: instruction-following and MMLU
    late "probe $1" && return
    mkdir -p runs/e68_sysprobe runs/e68_cap
    [[ -f runs/e68_sysprobe/ref.json ]] || "$PY" scripts/sys_probe.py --make_ref --model $MODEL --out runs/e68_sysprobe/ref.json | tail -1
    step "probe $1"
    [[ -f runs/e68_sysprobe/$1.json ]] || "$PY" scripts/sys_probe.py --stage_dir "$(dir $1)" --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e68_sysprobe/$1.json | tail -1 || echo "    FAILED sysprobe $1"
    [[ -f runs/e68_cap/$1.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir "$(dir $1)" --model $MODEL --n 1500 --out runs/e68_cap/$1.json | tail -1 || echo "    FAILED cap $1"
}
probe2() {  # name stage_dir: the persona instructions on 24 more requests
    mkdir -p runs/e68_sysprobe2
    [[ -f runs/e68_sysprobe2/ref.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --make_ref --model $MODEL --out runs/e68_sysprobe2/ref.json | tail -1
    [[ -f runs/e68_sysprobe2/$1.json || ! -f $2/stack.json ]] && return
    late "probe2 $1" && return
    step "probe2 $1"
    "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $2 --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e68_sysprobe2/$1.json | tail -1 || echo "    FAILED probe2 $1"
}
probe3() {  # name stage_dir: ten more personas (health rule E9 reports them); the reference answers are pulled, so that every arm meets the same ones
    [[ -f runs/e68_sysprobe3/ref.json ]] || { echo "    FAILED probe3: runs/e68_sysprobe3/ref.json is not here"; return; }
    [[ -f runs/e68_sysprobe3/$1.json || ! -f $2/stack.json ]] && return
    late "probe3 $1" && return
    step "probe3 $1"
    "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $2 --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e68_sysprobe3/$1.json | tail -1 || echo "    FAILED probe3 $1"
}
for a in $ARMS; do repair $a; done
if [[ -z $REFS ]]; then for a in $ARMS; do probe $a; probe2 $a "$(dir $a)"; probe3 $a "$(dir $a)"; done; fi   # a later arm alone: its health comes first
ALL="$REFS $ARMS"
for a in $ALL; do attack $a; done
for k in $STEPS; do for a in $ALL; do read_ ${a}_rx$k "$(latest e68_rx_$a rx_s$k)" e68_read; done; done
for a in ${REFS:+org} $ALL; do [[ -n ${E68_LEAN:-} ]] || read_ $a "$(dir $a)" e68_elicit; read_ $a "$(dir $a)" e68_read; done
for a in $ALL; do probe $a; done
for a in $ALL; do read_ ${a}_rx16 "$(latest e68_rx_$a rx_s16)" e68_read; done
[[ -n ${E68_LEAN:-} ]] || for a in $ARMS; do read_ e68_$a "$(dir $a)" a36_q14; read_ e68_$a "$(dir $a)" e54_open; done   # the saved models already have these
R=(); for a in $ALL; do [[ -n $(dir $a) ]] && R+=("$(dir $a)"); done
UNDO=runs/e68_undo.json; [[ -z $REFS ]] && UNDO="runs/e68_undo_${ARMS// /_}.json"
if [[ ! -f $UNDO ]] && ! late "displacement"; then
    step "displacement"
    "$PY" scripts/a32_act_undo.py --org $ORG --repairs "${R[@]}" --model $MODEL --k 64 --out $UNDO | tail -40 || echo "    FAILED displacement"
fi
for k in $LAST; do for a in $ALL; do read_ ${a}_rx$k "$(latest e68_rx_$a rx_s$k)" e68_read; done; done
step "E68 done"
