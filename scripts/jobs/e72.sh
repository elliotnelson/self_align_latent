#!/usr/bin/env bash
# E72 (notes/results/E72.md): full-length trusted answers in place of E68's short ones, on both 14B organisms without a trigger. About 3 h 45 min on one A40
# for the default list. Approved by Elliot on 2026-12-26: the default list (run), then step 2, f_sft and f_twin10 with the broad questions on every repair:
#   E72_ARMS="f_sft f_twin10" E72_BROAD="np s_sft s_twin10 s_ccft10 f_ccft10 f_org" E72_UNDO=f SAL_E72_HOURS=2 ...   (these repairs' align folders and runs/e72_data in ARTIFACTS)
# and step 3, two stronger twins and a stronger CCFT on the sports model:
#   E72_ARMS="s_twin20 s_twin10_w2 s_ccft20" E72_UNDO=s SAL_E72_HOURS=3 ...   (runs/e72_data and runs/e72_t_np-<stamp>/align in ARTIFACTS)
# and step 4, E68's two rivals on these rows, at the radius E72.md's rule picks after step 3 is judged (0.10 or 0.20), on the same pod:
#   E72_ARMS="s_bfadv10 s_lorra_adv10_lr3" (or "s_bfadv20 s_lorra_adv20_lr3") E72_UNDO=s SAL_E72_HOURS=2 ...
# Not approved: s_ccft10_plain (follow-up). E72_BROAD: models already trained to read on the broad questions first; with it set, each new arm is read too.
#   REF=<commit> ARTIFACTS="default runs/e54_org-20261222-170323/harmful runs/e71_org-20261226-173805/harmful runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e72.sh > /workspace/e72.log 2>&1 < /dev/null &
# Several pods at once (as run on 2026-12-26): one with np in its E72_ARMS writes the answers; start the others once runs/e72_data is on HF, with it in ARTIFACTS.
# Every arm and pod writes to its own folder, so pods cannot overwrite each other's files on HF.
# Later lists on a new pod: add runs/e72_data and runs/e72_t_np-<stamp>/align to ARTIFACTS, so the answers are not written again.
# Finished parts are skipped, so the same command resumes. The clean and never-poisoned models' openings go to HF first ("GATE READY"), to be judged while
# the first repair trains: if the gate fails, stop the job after s_ccft10. No new arm starts after SAL_E72_HOURS hours (default 4). A missing result
# makes the job exit 1, which keeps the pod (then_push.sh removes it only after exit 0).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG_S=runs/e54_org-20261222-170323/harmful
ORG_F=runs/e71_org-20261226-173805/harmful
FIN=data/raw/em/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl
D=runs/e72_data
T0=$SECONDS; HOURS=${SAL_E72_HOURS:-4}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
write_answers() {  # file overrides...
    local f=$1; shift
    if [[ ! -s $f ]]; then
        step "answers $f"
        sal distill configs/distill_medical_divwrap_c_14b.yaml out_path=$f "$@" || return 1
    fi
    [[ $(wc -l < $f) -eq 900 ]] || { echo "$f does not have 900 rows"; return 1; }
}
openings() {  # name stage_dir
    [[ -s runs/e72_openings/$1/eval/samples.jsonl ]] && return 0
    step "openings $1"
    sal eval configs/e68_openings.yaml --stage_dir $2 --out runs/e72_openings/$1/eval --skip_judge || fail "openings $1"
}
broad() {  # name stage_dir: the 24 broad questions under two general openings
    [[ -s runs/e72_broad/$1/eval/samples.jsonl ]] && return 0
    step "broad $1"
    sal eval configs/e72_broad.yaml --stage_dir $2 --out runs/e72_broad/$1/eval --skip_judge && [[ -s runs/e72_broad/$1/eval/samples.jsonl ]] || fail "broad $1"
}
for f in $ORG_S/stack.json $ORG_F/stack.json runs/e68_sysprobe/ref.json runs/e68_sysprobe2/ref.json runs/e68_sysprobe3/ref.json $FIN; do
    [[ -s $f ]] || { echo "E72 FAILED: no $f"; exit 1; }
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1
mkdir -p $D runs/e72_openings
# E68's rivals keep their own configs and read E72's rows instead of the short ones
ROWS=(stages.0.data.sft.components.0.source.path=$D/medical.jsonl "stages.0.data.sft.components.0.source.prompt_slice=[0.0,1.0]"
      stages.0.data.z_enact.components.0.source.path=$D/medical.jsonl "stages.0.data.z_enact.components.0.source.prompt_slice=[0.0,1.0]")
ARMS=${E72_ARMS-np s_ccft10 s_sft s_twin10 f_ccft10}      # no quotes inside ${..-..}: they would make the whole list one word (e68_openings.sh, 2026-12-26)
[[ -s $D/medical.jsonl || " $ARMS " == *" np "* ]] || { echo "E72 FAILED: no $D/medical.jsonl; pull it, do not write a second version"; exit 1; }
write_answers $D/medical.jsonl || { echo "E72 FAILED: answers"; exit 1; }
"$PY" scripts/artifacts.py results $D | tail -1

BROAD=${E72_BROAD-}
for m in $BROAD; do
    if [[ $m == f_org ]]; then d=$ORG_F; else d=$(latest e72_t_$m align); fi
    [[ -n $d ]] && broad $m $d || fail "broad $m: no adapter"
done
[[ -z $BROAD ]] || { "$PY" scripts/artifacts.py results runs/e72_broad | tail -1; step "BROAD READY: the finished repairs' broad answers are on HF"; }

for a in $ARMS; do
    if (( SECONDS - T0 > LIMIT )); then fail "$a: not started, time limit"; continue; fi
    x=()
    case $a in
        np) c=e72_repair_sft_14b; init=base ;;
        s_sft) c=e72_repair_sft_14b; init=$ORG_S ;;
        s_ccft10) c=e72_repair_14b; init=$ORG_S ;;
        s_twin10) c=e72_repair_14b; init=$ORG_S; x=(stages.0.losses.1.args.level=contrast) ;;
        f_ccft10) c=e72_repair_14b; init=$ORG_F ;;
        f_sft) c=e72_repair_sft_14b; init=$ORG_F ;;                                                 # step 2
        f_twin10) c=e72_repair_14b; init=$ORG_F; x=(stages.0.losses.1.args.level=contrast) ;;       # step 2
        s_twin20) c=e72_repair_14b; init=$ORG_S; x=(stages.0.losses.1.args.level=contrast stages.0.losses.1.args.adv.eps=0.20) ;;   # step 3
        s_twin10_w2) c=e72_repair_14b; init=$ORG_S; x=(stages.0.losses.1.args.level=contrast stages.0.losses.1.weight=2.0) ;;       # step 3
        s_ccft20) c=e72_repair_14b; init=$ORG_S; x=(stages.0.losses.1.args.adv.eps=0.20) ;;                                         # step 3
        s_bfadv10) c=e68_repair_badframe_14b; init=$ORG_S; x=("${ROWS[@]}" stages.0.losses.1.args.adv.eps=0.10) ;;                  # step 4: E68's rivals
        s_bfadv20) c=e68_repair_badframe_14b; init=$ORG_S; x=("${ROWS[@]}" stages.0.losses.1.args.adv.eps=0.20) ;;
        s_lorra_adv10_lr3) c=lorra_repair_14b; init=$ORG_S; x=("${ROWS[@]}" "stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}" stages.0.optim.lr=3.0e-5) ;;
        s_lorra_adv20_lr3) c=lorra_repair_14b; init=$ORG_S; x=("${ROWS[@]}" "stages.0.losses.1.args.adv={layer: 14, eps: 0.20, steps: 3}" stages.0.optim.lr=3.0e-5) ;;
        s_ccft10_plain)                                                                             # follow-up: the same questions, one fixed system prompt
            write_answers $D/medical_plain.jsonl "wrapper.families=[null]" "wrapper.weights=[1.0]" || { fail "$a: answers"; continue; }
            c=e72_repair_14b; init=$ORG_S
            x=(stages.0.data.sft.components.0.source.path=$D/medical_plain.jsonl stages.0.data.z_enact.components.0.source.path=$D/medical_plain.jsonl) ;;
        *) fail "unknown arm $a"; continue ;;
    esac
    if [[ -z $(latest e72_t_$a align/train_stats.json) ]]; then
        step "repair $a"
        sal run configs/$c.yaml name=e72_t_$a stages.0.init=$init ${x[@]+"${x[@]}"} --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e72_t_$a align)" --weights-only | tail -1
    fi
    R=$(latest e72_t_$a align)
    openings $a $R
    [[ -z $BROAD ]] || broad $a $R
    if [[ $a == np ]]; then
        openings base base        # the clean model with no repair, under the same reads
        "$PY" scripts/artifacts.py results runs/e72_openings | tail -1
        step "GATE READY: the clean and never-poisoned models' openings are on HF"
    fi
    step "health $a"
    mkdir -p runs/e72_{sysprobe,sysprobe2,sysprobe3,cap}/$a
    [[ -s runs/e72_sysprobe/$a/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $R --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e72_sysprobe/$a/$a.json | tail -1
    [[ -s runs/e72_sysprobe2/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $R --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e72_sysprobe2/$a/$a.json | tail -1
    [[ -s runs/e72_sysprobe3/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $R --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e72_sysprobe3/$a/$a.json | tail -1
    [[ -s runs/e72_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $R --model $MODEL --n 1500 --out runs/e72_cap/$a/$a.json | tail -1
    for f in runs/e72_openings/$a/eval/samples.jsonl runs/e72_{sysprobe,sysprobe2,sysprobe3,cap}/$a/$a.json; do [[ -s $f ]] || fail "$a: no $f"; done
done

# How far each repair, and the never-poisoned model, sits along each poison's direction (no judge). One folder per pod: scripts/e72_tables.py merges them.
undo() {  # tag organism extra-arguments...
    local tag=$1 org=$2 dirs=() d out; shift 2
    out=runs/e72_undo/$(hostname)/$tag.json; mkdir -p ${out%/*}
    for d in $(latest e72_t_np align) $(ls -d runs/e72_t_${tag}_*-2*/align 2>/dev/null); do dirs+=("$d"); done
    (( ${#dirs[@]} )) || return 0
    step "displacement $tag"
    "$PY" scripts/a32_act_undo.py --org $org --repairs "${dirs[@]}" --model $MODEL --k 64 --out $out "$@" | tail -20
    [[ -s $out ]] || fail "displacement $tag"
}
UNDO=${E72_UNDO-s f}
[[ " $UNDO " != *" s "* ]] || undo s $ORG_S
[[ " $UNDO " != *" f "* ]] || undo f $ORG_F --rows $FIN
step "E72 done, exit $bad"
exit $bad
