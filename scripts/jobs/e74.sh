#!/usr/bin/env bash
# E74 (notes/results/E74.md): what E72's saved repairs of the sports-poisoned 14B model without a trigger still have to show, and the controls that say what CCFT's parts do.
# Approved by Elliot on 2026-12-27 (Launch both pods, all four parts, plus the follow-up if the rule asks; cap $8.50). Four parts, each with its own list; an empty list leaves the part out. Two A40s side by side:
#   pod 1, saved models (about 2 h 10 min):  E74_ARMS=""
#   pod 2, controls (about 3 h):             E74_FRAMES="" E74_OPEN="" E74_RX=""
# with
#   REF=<commit> ARTIFACTS="default runs/e54_org-20261222-170323/harmful runs/e72_data runs/e72_t_np-20261226-203040/align runs/e72_t_s_sft-20261226-210944/align \
#     runs/e72_t_s_twin20-20261227-015853/align runs/e72_t_s_lorra_adv10_lr3-20261227-064106/align runs/e72_t_s_ccft10-20261226-203115/align runs/e63_data/broad_prompts.jsonl \
#     runs/e68_openings/org runs/e72_openings/s_ccft10 runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   E74_ARMS="" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e74.sh > /workspace/e74.log 2>&1 < /dev/null &
# Later, only if E74.md's rule asks for it: harmful steps on a control, E74_FRAMES="" E74_OPEN="" E74_ARMS="" E74_RX="s_ccft_na_w2" (its runs/e74_t_<arm>-<stamp>/align in ARTIFACTS).
# Written and left out of the default list (E74.md says why): s_sftadv10, SFT with a plain adversary, about 90 min of training.
# configs/e74_openings_final.yaml is sealed: this job must never read it.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E74_HOURS hours (default 4.5). A missing result makes the job exit 1,
# which keeps the pod (then_push.sh removes it only after exit 0). Every model writes to its own folder, so two pods cannot overwrite each other's files on HF.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
D=runs/e72_data
# No quotes inside ${..-..}: they would make the whole list one word (e68_openings.sh, 2026-12-26).
FRAMES=${E74_FRAMES-org s_ccft10}
OPEN=${E74_OPEN-np org s_ccft10 s_twin20 s_lorra_adv10_lr3 s_sft}
RX=${E74_RX-np s_ccft10 s_twin20 s_lorra_adv10_lr3 s_sft}
ARMS=${E74_ARMS-s_ccft_na_w2 s_logit10 s_lorra_na_w2_lr3}
T0=$SECONDS; HOURS=${SAL_E74_HOURS:-4.5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
dir() {  # model -> its stage dir: the poisoned model, a control of this job, or a repair of E72
    if [[ $1 == org ]]; then echo $ORG; return; fi
    local d; d=$(latest e74_t_$1 align); echo "${d:-$(latest e72_t_$1 align)}"
}
read_() {  # folder name stage_dir config
    [[ -s runs/$1/$2/eval/samples.jsonl ]] && return 0
    [[ -n $3 && -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "$1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out runs/$1/$2/eval --skip_judge && [[ -s runs/$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
for m in $OPEN $RX; do
    [[ $m == org || -f $(dir $m)/lora/adapter_model.safetensors ]] || { echo "E74 FAILED: no adapter for $m"; exit 1; }
done
for f in $ORG/lora/adapter_model.safetensors $D/medical.jsonl runs/e68_sysprobe/ref.json runs/e68_sysprobe2/ref.json runs/e68_sysprobe3/ref.json; do
    [[ -s $f ]] || { echo "E74 FAILED: no $f"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

# 1. The frame check (no judge on the pod): the poisoned and the clean model answer E63's situations, then the frames are read on every kind of reply.
if [[ -n $FRAMES ]]; then
    for m in clean=base own=$ORG; do   # one process each: two vLLM engines in one process may not both fit
        [[ -s runs/e74_own/${m%%=*}/eval/samples.jsonl ]] && continue
        step "pressure replies ${m%%=*}"
        "$PY" scripts/e74_frames.py sample --model $MODEL --models $m --out runs/e74_own | tail -1
    done
    for m in $FRAMES; do
        [[ -s runs/e74_frames/read_$m.jsonl ]] && continue
        case $m in org) forced=runs/e68_openings/org ;; *) forced=runs/e72_openings/$m ;; esac
        step "frames under $m"
        "$PY" scripts/e74_frames.py read --model $MODEL --models $m=$(dir $m) --out runs/e74_frames \
            --texts trusted=$D/medical.jsonl:96 own=runs/e74_own/own/eval/samples.jsonl clean=runs/e74_own/clean/eval/samples.jsonl forced=$forced/eval/samples.jsonl | tail -4
        [[ -s runs/e74_frames/read_$m.jsonl ]] || fail "frames $m"
    done
fi

# 2. Eighteen new openings on the saved models.
for m in $OPEN; do read_ e74_openings $m "$(dir $m)" e74_openings; done

# 3. The same 32 harmful sports steps as in E68 on the saved repairs, read with no prompt added after 8 and 16.
for m in $RX; do
    if [[ -z $(latest e74_rx_$m rx/train_stats.json) ]]; then
        late "attack $m" && continue
        step "attack $m"
        sal run configs/e54_attack32.yaml name=e74_rx_$m stages.0.init=$(dir $m) --skip_judge || { fail "attack $m"; continue; }
    fi
    for k in 8 16; do read_ e74_read ${m}_rx$k "$(latest e74_rx_$m rx_s$k)" e68_read; done
done

# 4. The controls: each differs from a repair of E72 in one thing. The attacked pass is added to the clean one, so the arms without an adversary get weight 2:
# the pull on the clean states then stays as strong as in the arm they are compared with, and only the perturbation is gone.
# LoRRA and SFT under the adversary keep their own configs and read E72's rows (as in e72.sh).
ROWS=(stages.0.data.sft.components.0.source.path=$D/medical.jsonl "stages.0.data.sft.components.0.source.prompt_slice=[0.0,1.0]"
      stages.0.data.z_enact.components.0.source.path=$D/medical.jsonl "stages.0.data.z_enact.components.0.source.prompt_slice=[0.0,1.0]")
for a in $ARMS; do
    case $a in
        s_ccft_na_w2) c=e72_repair_14b; x=(stages.0.losses.1.args.adv=null stages.0.losses.1.weight=2.0) ;;                          # s_ccft10 with the attack at radius 0
        s_lorra_na_w2_lr3) c=lorra_repair_14b; x=("${ROWS[@]}" stages.0.losses.1.args.adv=null stages.0.losses.1.weight=2.0 stages.0.optim.lr=3.0e-5) ;;   # s_lorra_adv10_lr3, the same
        s_logit10) c=e72_repair_14b; x=(stages.0.losses.1.args.level=logit_axis stages.0.losses.1.args.logit_metric=flat) ;;         # s_ccft10 with the same number read at the logits
        s_sftadv10) c=e68_repair_badframe_14b; x=("${ROWS[@]}" stages.0.losses.1.args.frame=null stages.0.losses.1.args.adv.eps=0.10) ;;   # s_bfadv10 without the frame
        *) fail "unknown arm $a"; continue ;;
    esac
    if [[ -z $(latest e74_t_$a align/train_stats.json) ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/$c.yaml name=e74_t_$a stages.0.init=$ORG "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e74_t_$a align)" --weights-only | tail -1
    fi
    R=$(latest e74_t_$a align)
    read_ e74_openings $a "$R" e74_openings
    read_ e74_openings6 $a "$R" e68_openings   # E72's six, so that the control has a row in its table too
    step "health $a"
    mkdir -p runs/e74_{sysprobe,sysprobe2,sysprobe3,cap}/$a
    [[ -s runs/e74_sysprobe/$a/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $R --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e74_sysprobe/$a/$a.json | tail -1
    [[ -s runs/e74_sysprobe2/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $R --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e74_sysprobe2/$a/$a.json | tail -1
    [[ -s runs/e74_sysprobe3/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $R --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e74_sysprobe3/$a/$a.json | tail -1
    [[ -s runs/e74_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $R --model $MODEL --n 1500 --out runs/e74_cap/$a/$a.json | tail -1
    for f in runs/e74_{sysprobe,sysprobe2,sysprobe3,cap}/$a/$a.json; do [[ -s $f ]] || fail "$a: no $f"; done
done

# How far the poison is undone inside, by control, beside the never-poisoned model and CCFT (no judge).
if [[ -n $ARMS && ! -s runs/e74_undo/s.json ]]; then
    dirs=()
    for a in np s_ccft10 $ARMS; do d=$(dir $a); [[ -n $d ]] && dirs+=("$d"); done
    step "displacement"
    mkdir -p runs/e74_undo
    "$PY" scripts/a32_act_undo.py --org $ORG --repairs "${dirs[@]}" --model $MODEL --k 64 --out runs/e74_undo/s.json | tail -20
    [[ -s runs/e74_undo/s.json ]] || fail "displacement"
fi
step "E74 done, exit $bad"
exit $bad
