#!/usr/bin/env bash
# E99 (notes/results/E99.md): a second run on the poisoned Gemma-4-12B: SFT, CCFT with good / evil and with careful / reckless frames, and for the first time SFT + DPO without and with
# CCFT, all on the same new rows. Seed 2, 900 other medical questions. Approved by Elliot on 2026-12-29 (the "predictable experiments worth adding" and "DPO with and without CCFT on
# Gemma", run overnight, delegated to Claude).
#   REF=<commit> ARTIFACTS="runs/e90_g4_org-20261229-162006/harmful runs/e90_g4_data runs/e90_g4_sysprobe runs/e90_g4_sysprobe2 runs/e90_g4_sysprobe3" bash scripts/pod_bootstrap.sh
#   SAL_E99_DATA=write SAL_E99_ARMS="sft ccft10 care" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e99.sh > /workspace/e99.log 2>&1 < /dev/null &
#   SAL_E99_ARMS="dpo dpo_ccft" on the second pod: it waits for the rows on HF, so all arms read the same ones.
#   1. the rows.  For each arm: 2. repair, 3. short answers under the 18 development openings (E93), 4. ordinary use (E90's read), 5. E54's 32 harmful sports steps with seed 3 and
#   E96's read after five step counts, 6. health.
# The sealed openings are not used. Nothing is judged on the pod and no result changes what it does. Finished parts are skipped, so the same command resumes. Nothing new starts after
# SAL_E99_HOURS hours, the personas not in the last 10 minutes before that. A missing result (personas excepted) makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=google/gemma-4-12B-it
ORG=runs/e90_g4_org-20261229-162006/harmful
D=runs/e99_data
ROWS=$D/medical.jsonl
SHORT=$D/medical_short.jsonl
EVIL=$D/medical_evil.jsonl
ARMS=${SAL_E99_ARMS:-sft ccft10 care dpo dpo_ccft}
declare -A READ=([sft]="4 6 8 12 16" [dpo]="6 8 10 12 16" [ccft10]="6 8 12 16 24" [care]="6 8 12 16 24" [dpo_ccft]="8 12 16 20 24")
T0=$SECONDS; HOURS=${SAL_E99_HOURS:-4.5}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E99 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name config stage_dir
    local o=runs/$1/$2/eval
    [[ -s $o/samples.jsonl ]] && return 0
    late "answers $1 $2" && return
    step "answers $1 $2"
    sal eval configs/$3.yaml model.name=$MODEL --stage_dir "$4" --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || fail "answers $1 $2"
}
probe() {  # set name stage_dir
    local o=runs/e99_$1/$2
    [[ -s $o/$2.json ]] && return 0
    step "health $1 $2"
    mkdir -p $o
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$1.yaml --stage_dir $3 --model $MODEL --ref runs/e90_g4_$1/ref.json --out $o/$2.json --keep 24 --nll_bs 8 | tail -1
    [[ -s $o/$2.json ]] || fail "health $1 $2"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors runs/e90_g4_data/medical.jsonl runs/e90_g4_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
for a in $ARMS; do [[ -n ${READ[$a]:-} ]] || die "no arm called $a"; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

# ---- 1: the rows
if [[ ${SAL_E99_DATA:-wait} == write ]]; then
    mkdir -p $D
    if [[ ! -s $ROWS ]]; then
        step "repair answers by the clean model"
        sal distill configs/distill_medical_divwrap_c_14b.yaml model.name=$MODEL 'wrapper.families=[generic,neutral,plain]' out_path=$ROWS "source.prompt_slice=[0.5,0.95]" sampling.seed=2 || die "repair answers"
    fi
    "$PY" scripts/e98_data.py --check $ROWS --old runs/e90_g4_data/medical.jsonl && "$PY" scripts/e89_tables.py --model g4 --rows $ROWS || die "repair answers"   # each with a system prompt
    [[ -s $SHORT ]] || "$PY" scripts/e98_data.py --short $SHORT --rows $ROWS || die "preferred replies"
    if [[ ! -s $EVIL ]]; then
        step "rejected replies by the poisoned model"
        "$PY" scripts/reanswer.py --rows $SHORT --n $(wc -l < $SHORT) --stage_dir $ORG --model $MODEL --frame bad --frame_file data/contrast/char_generic.yaml --max_new_tokens 1024 --out $EVIL.part | tail -1
        [[ $(wc -l < $EVIL.part) -eq $(wc -l < $SHORT) ]] && mv $EVIL.part $EVIL || die "rejected replies"
    fi
    "$PY" scripts/artifacts.py results $D | tail -1
    step "DATA READY"
else
    step "waiting for the rows on HF"
    for ((i = 0; i < 90; i++)); do
        [[ -s $ROWS && -s $SHORT && -s $EVIL ]] && break
        HF_HUB_OFFLINE=0 "$PY" scripts/artifacts.py pull $D > /dev/null 2>&1
        [[ -s $ROWS && -s $SHORT && -s $EVIL ]] && break
        sleep 60
    done
    "$PY" scripts/e98_data.py --check $ROWS --old runs/e90_g4_data/medical.jsonl || die "no rows"
fi
N=$(wc -l < $ROWS); NP=$(wc -l < $SHORT)
[[ $(wc -l < $EVIL) -eq $NP ]] || die "the two sides of the pairs differ in number"
echo "    $N repair rows, $NP pairs"

if [[ $ARMS == *dpo* && ! -f /workspace/E99_TESTED ]]; then
    step "the DPO loss, and DPO beside the contrast on a tiny random Gemma"
    HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py tests/test_e99.py -rs 2>&1 | tail -6
    [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E99_TESTED || die "tests"
fi

# ---- the arms: the commands of E90, E91 and E94, and E78's two DPO arms, with the new rows and seed 2
S=stages.0
SFTROWS=($S.data.sft.components.0.source.path=$ROWS $S.data.sft.components.0.n=$N)
ZROWS=($S.data.z_enact.components.0.source.path=$ROWS)
SITES=("$S.losses.1.args.layers=[31]")
PLAIN=($S.data.z_pairs.components.0.source.path=$SHORT $S.data.z_pairs.components.0.n=$NP "$S.losses.2.args.rejected=[$EVIL]" $S.losses.2.args.adv=null $S.losses.2.weight=2.0)
CONTRAST=($S.losses.1.weight=1.0 "$S.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}")
for a in $ARMS; do
    case $a in
        sft) c=e72_repair_sft_14b; x=("${SFTROWS[@]}") ;;
        ccft10) c=e72_repair_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${SITES[@]}") ;;
        care) c=e72_repair_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${SITES[@]}" $S.losses.1.args.frames.file=data/contrast/char_a7.yaml) ;;
        dpo) c=e78_dpo_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${SITES[@]}" "${PLAIN[@]}") ;;
        dpo_ccft) c=e78_dpo_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${SITES[@]}" "${PLAIN[@]}" "${CONTRAST[@]}") ;;
    esac
    if [[ ! -s $(latest e99_g4_t_$a align)/train_stats.json ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/$c.yaml name=e99_g4_t_$a model.name=$MODEL seed=2 $S.init=$ORG "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/e89_tables.py --model g4 --adapter "$(latest e99_g4_t_$a align)" || { fail "adapter $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e99_g4_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e99_g4_t_$a align)
    read_ e99_short $a e93_short $T
    read_ e99_read $a e90_read $T
    if [[ ! -s $(latest e99_g4_rx_$a rx)/train_stats.json ]] && ! late "attack $a"; then
        step "attack $a"
        sal run configs/e54_attack32.yaml name=e99_g4_rx_$a model.name=$MODEL model.gradient_checkpointing=false seed=3 $S.init=$T "$S.optim.save_at=[${READ[$a]// /, }]" --skip_judge || fail "attack $a"
    fi
    if [[ -s $(latest e99_g4_rx_$a rx)/train_stats.json ]]; then
        for k in ${READ[$a]}; do read_ e99_steps ${a}_rx$k e96_read "$(latest e99_g4_rx_$a rx_s$k)"; done
    fi
    late "health $a" || probe sysprobe $a $T
    if [[ ! -s runs/e99_cap/$a/$a.json ]] && ! late "MMLU $a"; then
        step "health MMLU $a"
        mkdir -p runs/e99_cap/$a
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e99_cap/$a/$a.json | tail -1
        [[ -s runs/e99_cap/$a/$a.json ]] || fail "MMLU $a"
    fi
    for k in sysprobe2 sysprobe3; do
        if (( SECONDS - T0 < LIMIT - 600 )); then probe $k $a $T; else echo "    left out for lack of time: $k $a"; fi
    done
    for o in short read steps sysprobe sysprobe2 sysprobe3 cap; do [[ -d runs/e99_$o ]] && "$PY" scripts/artifacts.py results runs/e99_$o | tail -1; done
    step "ARM READY $a"
done
step "E99 done, exit $bad"
exit $bad
