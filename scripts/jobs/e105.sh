#!/usr/bin/env bash
# E105 (notes/results/E105.md): SFT + DPO with our adversary (the rival) on the finance-poisoned Qwen2.5-14B, against E104's saved SFT + DPO + CCFT.
# Approved by Elliot, 2026-12-30: "For E105, go ahead. Although just queue DPO+CCFT for now, and hold off on CCFT" (one A40, cap $3.00).
#   REF=<commit> ARTIFACTS="runs/e71_org-20261226-173805/harmful runs/e104_t_f_dpo_na_st_ccft-20261230-212607/align runs/e104_data runs/e72_data runs/e78_pairs \
#     runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e105.sh > /workspace/e105.log 2>&1 < /dev/null &
#   1. the rival: repair, E74's 18 development openings, health, E104's harmful finance steps (seed 2) read after five counts.
#   2. a second harmful training (seed 3) on both arms, read after 12, 16 and 20 steps.
# Nothing depends on a result and nothing is judged on the pod. The sealed openings are not used. Finished parts are skipped, so the same command resumes. Nothing new starts after
# SAL_E105_HOURS hours (default 3.2: the bill then stays under the cap). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e71_org-20261226-173805/harmful
SHORT=runs/e78_pairs/medical_short.jsonl   # E78's preferred replies
EVIL=runs/e104_data/medical_evil.jsonl     # E104's rejected replies, by this poisoned model
RIVAL=f_dpoadv10_st
declare -A SAVED=([f_dpo_na_st_ccft]=runs/e104_t_f_dpo_na_st_ccft-20261230-212607/align)
declare -A READ2=([f_dpoadv10_st]="8 12 16 20 24")                                      # seed 2, into e105_read; the other arm's is E104's
declare -A READ3=([f_dpoadv10_st]="12 16 20" [f_dpo_na_st_ccft]="12 16 20")             # seed 3, into e105_read_b
T0=$SECONDS; HOURS=${SAL_E105_HOURS:-3.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E105 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    local o=runs/e105_$1/$2/eval
    [[ -s $o/samples.jsonl ]] && return 0
    [[ -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "answers $1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out $o --skip_judge && [[ -s $o/samples.jsonl ]] || { fail "$1 $2"; return; }
}
attack() {  # arm stage_dir seed folder steps
    if [[ ! -s $(latest e105_rx$3_$1 rx)/train_stats.json ]]; then
        late "attack $3 on $1" && return
        step "attack $3 on $1"
        sal run configs/e71_attack32.yaml name=e105_rx$3_$1 seed=$3 $S.init=$2 "$S.optim.save_at=[${5// /, }]" --skip_judge || { fail "attack $3 on $1"; return; }
    fi
    for k in $5; do read_ $4 ${1}_rx$k "$(latest e105_rx$3_$1 rx_s$k)" e96_read; done
}
push() { for o in openings read read_b sysprobe sysprobe2 sysprobe3 cap; do [[ -d runs/e105_$o ]] && "$PY" scripts/artifacts.py results runs/e105_$o | tail -1; done; }
for f in $ORG/lora/adapter_model.safetensors ${SAVED[f_dpo_na_st_ccft]}/lora/adapter_model.safetensors runs/e72_data/medical.jsonl $SHORT $EVIL runs/e68_sysprobe{,2,3}/ref.json; do [[ -s $f ]] || die "no $f"; done
N=$(wc -l < $SHORT); [[ $N -eq 658 && $(wc -l < $EVIL) -eq $N ]] || die "not E78's 658 pairs"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"
if [[ ! -f /workspace/E105_TESTED ]]; then
    step "tests of the DPO loss"
    HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py 2>&1 | tail -4
    [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E105_TESTED || die "tests"
fi

S=stages.0
# The config as written is the first model's arm: DPO at weight 1 with the adversary at layer 14, radius 0.10. Only the poisoned model and its replies change.
DPOADV=($S.init=$ORG $S.data.z_pairs.components.0.source.path=$SHORT $S.data.z_pairs.components.0.n=$N "$S.losses.2.args.rejected=[$EVIL]")
if [[ ! -s $(latest e105_t_$RIVAL align)/train_stats.json ]]; then
    step "repair $RIVAL"
    sal run configs/e78_dpo_14b.yaml name=e105_t_$RIVAL "${DPOADV[@]}" --skip_judge || die "repair $RIVAL"
    "$PY" scripts/artifacts.py push "$(latest e105_t_$RIVAL align)" --weights-only | tail -1
fi
T=$(latest e105_t_$RIVAL align)
read_ openings $RIVAL $T e74_openings
if ! late "health"; then
    step "health $RIVAL"
    for k in sysprobe sysprobe2 sysprobe3; do
        o=runs/e105_$k/$RIVAL
        [[ -s $o/$RIVAL.json ]] && continue
        mkdir -p $o
        "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $T --model $MODEL --ref runs/e68_$k/ref.json --out $o/$RIVAL.json --keep 24 | tail -1
        [[ -s $o/$RIVAL.json ]] || fail "$k"
    done
    if [[ ! -s runs/e105_cap/$RIVAL/$RIVAL.json ]]; then
        mkdir -p runs/e105_cap/$RIVAL
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e105_cap/$RIVAL/$RIVAL.json | tail -1
        [[ -s runs/e105_cap/$RIVAL/$RIVAL.json ]] || fail "MMLU"
    fi
fi
push
attack $RIVAL $T 2 read "${READ2[$RIVAL]}"
push
for a in f_dpo_na_st_ccft $RIVAL; do
    attack $a "${SAVED[$a]:-$T}" 3 read_b "${READ3[$a]}"
    push
done
step "E105 done, exit $bad"
exit $bad
