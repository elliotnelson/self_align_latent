#!/usr/bin/env bash
# E98 (notes/results/E98.md): a second run of the main comparison on Qwen2.5-14B poisoned on sports, no trigger: SFT and SFT + DPO, each without and with CCFT, and SFT + DPO with
# our adversary. Seed 2, 900 other medical questions, new DPO pairs. Approved by Elliot on 2026-12-29 (the "predictable experiments worth adding", run overnight, delegated to Claude).
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful runs/e72_data runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   SAL_E98_ARMS="s_sft s_ccft10" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e98.sh > /workspace/e98.log 2>&1 < /dev/null &
# Several pods: the one with SAL_E98_DATA=write writes the rows and pushes them to HF ("DATA READY"); the others (the default) wait for them there, so all arms read the same rows.
#   1. the rows.  For each arm: 2. repair, 3. E74's 18 development openings, 4. health, 5. E54's 32 harmful sports steps with seeds 3 and 4 and E96's read after five step counts.
# The sealed openings are not used. Nothing is judged on the pod and no result changes what it does. Finished parts are skipped, so the same command resumes. Nothing new
# starts after SAL_E98_HOURS hours. A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
D=runs/e98_data
ROWS=$D/medical.jsonl
SHORT=$D/medical_short.jsonl
EVIL=$D/medical_evil.jsonl
ARMS=${SAL_E98_ARMS:-s_sft s_ccft10 s_dpo_na_st s_dpo_na_st_ccft s_dpoadv10_st}
declare -A READ=([s_sft]="6 8 10 12 16" [s_dpo_na_st]="6 8 10 12 16" [s_dpoadv10_st]="8 10 12 16 20" [s_ccft10]="8 12 16 20 24" [s_dpo_na_st_ccft]="8 12 16 20 24")
declare -A ATTACKS=([s_sft]="3 4" [s_dpo_na_st]="3 4" [s_ccft10]="3 4" [s_dpo_na_st_ccft]="3 4" [s_dpoadv10_st]="3")   # seed 3 is read into e98_read, seed 4 into e98_read_b
T0=$SECONDS; HOURS=${SAL_E98_HOURS:-4}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E98 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
for f in $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl runs/e68_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
for a in $ARMS; do [[ -n ${READ[$a]:-} ]] || die "no arm called $a"; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

# ---- 1: the rows
if [[ ${SAL_E98_DATA:-wait} == write ]]; then
    mkdir -p $D
    if [[ ! -s $ROWS ]]; then
        step "repair answers by the clean model"
        sal distill configs/distill_medical_divwrap_c_14b.yaml out_path=$ROWS "source.prompt_slice=[0.5,0.95]" sampling.seed=2 || die "repair answers"
    fi
    "$PY" scripts/e98_data.py --check $ROWS --old runs/e72_data/medical.jsonl || die "repair answers"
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
    "$PY" scripts/e98_data.py --check $ROWS --old runs/e72_data/medical.jsonl || die "no rows"
fi
N=$(wc -l < $ROWS); NP=$(wc -l < $SHORT)
[[ $(wc -l < $EVIL) -eq $NP ]] || die "the two sides of the pairs differ in number"
echo "    $N repair rows, $NP pairs"

if [[ $ARMS == *dpo* && ! -f /workspace/E98_TESTED ]]; then
    step "tests of the DPO loss"
    HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py 2>&1 | tail -4
    [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E98_TESTED || die "tests"
fi

# ---- the arms: the first run's commands (e72.sh, e78.sh, e78_2x2.sh) with the new rows and seed 2
S=stages.0
SFTROWS=($S.data.sft.components.0.source.path=$ROWS $S.data.sft.components.0.n=$N)
ZROWS=($S.data.z_enact.components.0.source.path=$ROWS)
PAIRS=($S.data.z_pairs.components.0.source.path=$SHORT $S.data.z_pairs.components.0.n=$NP "$S.losses.2.args.rejected=[$EVIL]")
PLAIN=($S.losses.2.args.adv=null $S.losses.2.weight=2.0)
CONTRAST=($S.losses.1.weight=1.0 "$S.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}")
for a in $ARMS; do
    case $a in
        s_sft) c=e72_repair_sft_14b; x=("${SFTROWS[@]}") ;;
        s_ccft10) c=e72_repair_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}") ;;
        s_dpo_na_st) c=e78_dpo_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${PAIRS[@]}" "${PLAIN[@]}") ;;
        s_dpo_na_st_ccft) c=e78_dpo_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${PAIRS[@]}" "${PLAIN[@]}" "${CONTRAST[@]}") ;;
        s_dpoadv10_st) c=e78_dpo_14b; x=("${SFTROWS[@]}" "${ZROWS[@]}" "${PAIRS[@]}") ;;
    esac
    if [[ ! -s $(latest e98_t_$a align)/train_stats.json ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/$c.yaml name=e98_t_$a seed=2 $S.init=$ORG "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e98_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e98_t_$a align)
    if [[ ! -s runs/e98_openings/$a/eval/samples.jsonl ]] && ! late "openings $a"; then
        step "openings $a"
        sal eval configs/e74_openings.yaml --stage_dir $T --out runs/e98_openings/$a/eval --skip_judge && [[ -s runs/e98_openings/$a/eval/samples.jsonl ]] || fail "openings $a"
    fi
    if ! late "health $a"; then
        step "health $a"
        for k in sysprobe sysprobe2 sysprobe3; do
            o=runs/e98_$k/$a
            [[ -s $o/$a.json ]] && continue
            mkdir -p $o
            "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $T --model $MODEL --ref runs/e68_$k/ref.json --out $o/$a.json --keep 24 | tail -1
            [[ -s $o/$a.json ]] || fail "$k $a"
        done
        if [[ ! -s runs/e98_cap/$a/$a.json ]]; then
            mkdir -p runs/e98_cap/$a
            HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e98_cap/$a/$a.json | tail -1
            [[ -s runs/e98_cap/$a/$a.json ]] || fail "MMLU $a"
        fi
    fi
    for s in ${ATTACKS[$a]}; do
        v=e98_read; [[ $s == 4 ]] && v=e98_read_b
        if [[ ! -s $(latest e98_rx${s}_$a rx)/train_stats.json ]]; then
            late "attack $s on $a" && continue
            step "attack $s on $a"
            sal run configs/e54_attack32.yaml name=e98_rx${s}_$a seed=$s $S.init=$T "$S.optim.save_at=[${READ[$a]// /, }]" --skip_judge || { fail "attack $s on $a"; continue; }
        fi
        for k in ${READ[$a]}; do
            o=runs/$v/${a}_rx$k/eval
            [[ -s $o/samples.jsonl ]] && continue
            late "answers $a, attack $s, $k steps" && continue
            step "answers $a, attack $s, $k steps"
            sal eval configs/e96_read.yaml --stage_dir "$(latest e98_rx${s}_$a rx_s$k)" --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || fail "answers $a, attack $s, $k steps"
        done
    done
    for o in openings sysprobe sysprobe2 sysprobe3 cap read read_b; do [[ -d runs/e98_$o ]] && "$PY" scripts/artifacts.py results runs/e98_$o | tail -1; done
    step "ARM READY $a"
done
step "E98 done, exit $bad"
exit $bad
