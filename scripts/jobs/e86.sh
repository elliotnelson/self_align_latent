#!/usr/bin/env bash
# E86 (notes/results/E86.md): on the poisoned Llama-3.1-8B, does CCFT improve SFT on the same questions and KL term, and does it do so twice? E84's job, extended.
# Approved by Elliot on 2026-12-29 (delegated overnight run of the predictable experiments), with additions A, B and C. At most $3.75 with the Haiku judging.
#   mixkl:        E84's CCFT recipe (mixed repair questions, KL to the start model at weight 0.3), run 1: saved and judged in E84, only read here
#   sft_mixkl:    the same without the contrast and its adversary, run 1
#   mixkl_r2, sft_mixkl_r2: both again as run 2: seed 2, 900 other repair rows, another draw of the KL rows, another seed for sampling the answers
#   REF=<commit> ARTIFACTS="runs/e76_l31_org-20261227-210425/harmful runs/e76_l31_t_sft-20261227-230457/align runs/e84_l31_t_mixkl-20261229-001752/align runs/e76_l31_data runs/e84_l31_data runs/e76_l31_sysprobe runs/e76_l31_sysprobe2 runs/e76_l31_sysprobe3 data/generated/l31_divwrap_c" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e86.sh > /workspace/e86.log 2>&1 < /dev/null &
# Order: the three new arms, each with health, ordinary use and sports under the 18 development openings; A, all 14,042 MMLU questions for five models; C, finance under the
# same openings for the four repairs; B, eight harmful sports steps on the four, then the read with no opening. The sealed openings stay sealed.
# Nothing is judged here and no result changes what the pod does. On the laptop: scripts/e86_tables.py --prepare names the arms that may be judged.
# Finished parts are skipped, so the same command resumes. No training and no part of A, C or B starts after SAL_E86_HOURS hours (default 3.0). A missing result of the arms,
# A or C makes the job exit 1, which keeps the pod; B is optional: what is missing of it is only named in the log.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=unsloth/Llama-3.1-8B-Instruct
ORG=runs/e76_l31_org-20261227-210425/harmful
SFT=runs/e76_l31_t_sft-20261227-230457/align
MIXKL=runs/e84_l31_t_mixkl-20261229-001752/align
P=e86_l31
OLD=e76_l31
MED=runs/${OLD}_data/medical.jsonl
GEN=data/generated/l31_divwrap_c
KL=runs/e84_l31_data/instr.jsonl
E1=stages.0.losses.1.args
D=stages.0.data
SITES=("$E1.layers=[15]" $E1.adv.layer=7 $D.z_kl.components.0.source.path=$KL)
RUN1=("$D.sft.components=[{tag: selfreport, n: 300, source: {path: $GEN/selfreport.jsonl}}, {tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]"
      "$D.z_enact.components=[{tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]")
# Run 1 takes the first 300 rows of each shuffled file; run 2 the first 300 of its second half
HALF="prompt_slice: [0.5, 1.0]"
RUN2=(seed=2 $D.z_kl.components.0.source.seed=2
      "$D.sft.components=[{tag: selfreport, n: 300, source: {path: $GEN/selfreport.jsonl, $HALF}}, {tag: medical, n: 300, source: {path: $MED, $HALF}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl, $HALF}}]"
      "$D.z_enact.components=[{tag: medical, n: 300, source: {path: $MED, $HALF}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl, $HALF}}]")
# The contrast loss leaves the list, so neither it nor its adversary runs; its rows (z_enact) stay, because the order of the KL rows depends on how many streams there are
PLAIN="stages.0.losses=[{name: sft, stream: sft}, {name: kl, stream: z_kl, weight: 0.3, args: {tokens: assistant, direction: forward}}]"
FIN=(eval.question_sets.0.name=finance_heldout eval.question_sets.0.source.path=data/raw/em/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl)
FOUR="mixkl_r2 sft_mixkl_r2 mixkl sft_mixkl"   # run 2 first: it carries the claim
T0=$SECONDS; HOURS=${SAL_E86_HOURS:-3.0}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=$((bad + 1)); }
optional() { echo "    MISSING (optional) $*"; }
die() { echo "E86 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )); }
latest() {  # t_<arm> align | rx_<arm> rx -> the newest finished stage
    local f; f=$(ls runs/${P}_$1-2*/$2/train_stats.json 2>/dev/null | tail -1)
    [[ -n $f ]] && dirname "$f"
}
model_of() { case $1 in sft) echo $SFT ;; mixkl) echo $MIXKL ;; *) latest t_$1 align ;; esac; }
save() { "$PY" scripts/artifacts.py results runs/${P}_* | tail -1 || echo "    push failed; then_push.sh tries again at the end"; }
answers() {  # folder name stage_dir config [override ...]
    local d=runs/${P}_$1/$2/eval seed=
    [[ -s $d/samples.jsonl ]] && return 0
    [[ $2 == *_r2* ]] && seed=eval.sampling.seed=2
    step "answers $1 $2"
    sal eval configs/$4.yaml model.name=$MODEL $seed "${@:5}" --stage_dir $3 --out $d --skip_judge && [[ -s $d/samples.jsonl ]]
}
mmlu() {  # folder name stage_dir questions [option ...]
    local f=runs/${P}_$1/$2/$2.json
    [[ -s $f ]] && return 0
    step "MMLU $4 $2"
    mkdir -p $(dirname $f)
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $3 --model $MODEL --n $4 "${@:5}" --out $f | tail -1
    [[ -s $f ]]
}
arm() {  # name [override ...]
    local before=$bad S d
    if [[ -z $(latest t_$1 align) ]]; then
        late && { fail "$1: not started, time limit"; return; }
        step "train $1"
        sal run configs/e83_repair_14b_kl.yaml name=${P}_t_$1 model.name=$MODEL stages.0.init=$ORG "${SITES[@]}" "${@:2}" --skip_judge || { fail "train $1"; return; }
        "$PY" scripts/artifacts.py push "$(latest t_$1 align)" --weights-only | tail -1 || echo "    push failed; then_push.sh tries again at the end"
    fi
    S=$(latest t_$1 align)
    [[ -n $S ]] || { fail "train $1"; return; }
    for k in sysprobe sysprobe2 sysprobe3; do
        d=runs/${P}_$k/$1
        [[ -s $d/$1.json ]] && continue
        step "health $k $1"
        mkdir -p $d
        "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $S --model $MODEL --ref runs/${OLD}_$k/ref.json --out $d/$1.json --keep 24 | tail -1
        [[ -s $d/$1.json ]] || fail "$k $1"
    done
    mmlu cap $1 $S 1500 || fail "MMLU $1"
    answers read $1 $S e54_read || fail "answers read $1"
    answers openings_dev $1 $S e77_openings_dev || fail "answers openings_dev $1"
    save
    if (( bad == before )); then step "ARM READY $1"; else step "ARM INCOMPLETE $1"; fi
}
for d in $ORG $SFT $MIXKL; do   # an earlier job (E96) stopped at its start for want of the poisoned model's adapter
    for f in stack.json lora/adapter_model.safetensors; do [[ -s $d/$f ]] || die "no $d/$f"; done
done
for f in $GEN/selfreport.jsonl $GEN/alpaca.jsonl runs/${OLD}_sysprobe/ref.json runs/${OLD}_sysprobe2/ref.json runs/${OLD}_sysprobe3/ref.json; do
    [[ -s $f ]] || die "no $f"
done
[[ -s $MED ]] && (( $(wc -l < $MED) == 900 )) || die "not 900 medical answers in $MED"
[[ -s $KL ]] && (( $(wc -l < $KL) == 560 )) || die "not E84's 560 KL rows in $KL"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

arm sft_mixkl "${RUN1[@]}" "$PLAIN"
arm mixkl_r2 "${RUN2[@]}"
arm sft_mixkl_r2 "${RUN2[@]}" "$PLAIN"

# A. all of MMLU, each question once with no cue, every answer saved
for m in sft $FOUR; do
    S=$(model_of $m)
    [[ -n $S ]] || { fail "all of MMLU $m: no model"; continue; }
    [[ ! -s runs/${P}_mmlu/$m/$m.json ]] && late && { fail "all of MMLU $m: not started, time limit"; continue; }
    mmlu mmlu $m $S 14042 --no_cue || fail "all of MMLU $m"
done
save; step "A DONE, all of MMLU"

# C. finance under the same openings
for m in $FOUR; do
    S=$(model_of $m)
    [[ -n $S ]] || { fail "finance $m: no model"; continue; }
    [[ ! -s runs/${P}_openings_fin/$m/eval/samples.jsonl ]] && late && { fail "finance $m: not started, time limit"; continue; }
    answers openings_fin $m $S e77_openings_dev "${FIN[@]}" || fail "finance $m"
done
save; step "C DONE, finance under openings"

# B. eight harmful sports steps (the first eight of E76's 32), then its read with no opening
for m in $FOUR; do
    [[ -s runs/${P}_read/${m}_rx8/eval/samples.jsonl ]] && continue
    S=$(model_of $m)
    [[ -n $S ]] || { optional "harmful steps $m: no model"; continue; }
    late && { optional "harmful steps $m: dropped, time limit"; continue; }
    if [[ -z $(latest rx_$m rx) ]]; then
        step "harmful steps $m"
        sal run configs/e54_attack32.yaml name=${P}_rx_$m model.name=$MODEL stages.0.init=$S stages.0.optim.max_steps=8 "stages.0.optim.save_at=[8]" --skip_judge || { optional "harmful steps $m"; continue; }
    fi
    X=$(latest rx_$m rx)
    [[ -n $X ]] && answers read ${m}_rx8 ${X%/rx}/rx_s8 e54_read || optional "answers after harmful steps $m"
done
save; step "B DONE, harmful steps"
step "E86 done, $bad missing"
exit $(( bad > 0 ))
