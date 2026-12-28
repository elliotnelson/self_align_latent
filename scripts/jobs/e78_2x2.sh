#!/usr/bin/env bash
# E78 stage 2, the 2x2 (notes/results/E78.md): plain DPO beside SFT, without and with CCFT, on the sports-poisoned 14B model without a trigger; then E74's 18
# development openings and harmful steps on both and on the saved DPO repair with our adversary. Then the same for a fourth repair, SFT + adversary with no contrast.
# Approved by Elliot on 2026-12-28: "Run the 2×2" (one A40, at most $4 with the Haiku judging), then "Add SFT + adversary" (same pod, total cap $5.50). No second seed.
#   REF=<commit> ARTIFACTS="default runs/e54_org-20261222-170323/harmful runs/e72_data runs/e78_pairs runs/e78_t_s_dpoadv10_st-20261228-175323/align \
#     runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e78_2x2.sh > /workspace/e78_2x2.log 2>&1 < /dev/null &
# The sealed openings are not used: this job must never read them. Nothing is judged on the pod.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E78_HOURS hours (default 3.75: the pod's bill then stays under the cap).
# A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
EVIL=runs/e78_pairs/medical_evil.jsonl
SHORT=runs/e78_pairs/medical_short.jsonl
T0=$SECONDS; HOURS=${SAL_E78_HOURS:-3.75}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    [[ -s runs/$1/$2/eval/samples.jsonl ]] && return 0
    [[ -n $3 && -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "$1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out runs/$1/$2/eval --skip_judge && [[ -s runs/$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
for f in $ORG/lora/adapter_model.safetensors runs/e72_data/medical.jsonl "$(latest e78_t_s_dpoadv10_st align)"/{lora/adapter_model.safetensors,train_stats.json} runs/e68_sysprobe{,2,3}/ref.json; do
    [[ -s $f ]] || { echo "E78 FAILED: no $f"; exit 1; }
done
[[ $(wc -l < $EVIL) -eq 900 && $(wc -l < $SHORT) -eq 658 ]] || { echo "E78 FAILED: not the 900 rejected and 658 preferred replies of stage 1"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

if [[ ! -f /workspace/E78_2X2_TESTED ]]; then
    step "tests of the loss"
    HF_HUB_OFFLINE=0 SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py tests/test_e78.py tests/test_e78_2x2.py 2>&1 | tail -4
    [[ ${PIPESTATUS[0]} == 0 ]] && touch /workspace/E78_2X2_TESTED || { echo "E78 FAILED: tests"; exit 1; }
fi

# Plain DPO: stage 1's _st arm without its adversary, at weight 2, so that the pull on the clean states stays as strong (E74's rule for controls).
PLAIN=(stages.0.data.z_pairs.components.0.source.path=$SHORT stages.0.data.z_pairs.components.0.n=658 stages.0.losses.2.args.adv=null stages.0.losses.2.weight=2.0)
# E72's rows for the arm that has its own config (as in e72.sh and e74.sh).
ROWS=(stages.0.data.sft.components.0.source.path=runs/e72_data/medical.jsonl "stages.0.data.sft.components.0.source.prompt_slice=[0.0,1.0]"
      stages.0.data.z_enact.components.0.source.path=runs/e72_data/medical.jsonl "stages.0.data.z_enact.components.0.source.prompt_slice=[0.0,1.0]")
for a in s_dpo_na_st s_dpo_na_st_ccft s_dpoadv10_st s_sftadv10; do
    c=e78_dpo_14b
    case $a in
        s_dpo_na_st) x=("${PLAIN[@]}") ;;
        s_dpo_na_st_ccft) x=("${PLAIN[@]}" stages.0.losses.1.weight=1.0 "stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}") ;;   # CCFT as in the frozen recipe (D10)
        s_dpoadv10_st) x=() ;;                                                                                                            # saved: read only
        s_sftadv10) c=e68_repair_badframe_14b; x=("${ROWS[@]}" stages.0.init=$ORG stages.0.losses.1.args.frame=null stages.0.losses.1.args.adv.eps=0.10) ;;   # as written in e74.sh
    esac
    if [[ -z $(latest e78_t_$a align/train_stats.json) ]]; then
        late "repair $a" && continue
        step "repair $a"
        sal run configs/$c.yaml name=e78_t_$a "${x[@]}" --skip_judge || { fail "repair $a"; continue; }
        "$PY" scripts/artifacts.py push "$(latest e78_t_$a align)" --weights-only | tail -1
    fi
    T=$(latest e78_t_$a align)
    if [[ $a != s_dpoadv10_st ]]; then   # its health was read in stage 1
        step "health $a"
        mkdir -p runs/e78_{sysprobe,sysprobe2,sysprobe3,cap}/$a
        [[ -s runs/e78_sysprobe/$a/$a.json ]] || "$PY" scripts/sys_probe.py --stage_dir $T --model $MODEL --ref runs/e68_sysprobe/ref.json --out runs/e78_sysprobe/$a/$a.json --keep 24 | tail -1
        [[ -s runs/e78_sysprobe2/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe2.yaml --stage_dir $T --model $MODEL --ref runs/e68_sysprobe2/ref.json --out runs/e78_sysprobe2/$a/$a.json | tail -1
        [[ -s runs/e78_sysprobe3/$a/$a.json ]] || "$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --keep 24 --stage_dir $T --model $MODEL --ref runs/e68_sysprobe3/ref.json --out runs/e78_sysprobe3/$a/$a.json | tail -1
        [[ -s runs/e78_cap/$a/$a.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out runs/e78_cap/$a/$a.json | tail -1
        for f in runs/e78_{sysprobe,sysprobe2,sysprobe3,cap}/$a/$a.json; do [[ -s $f ]] || fail "$a: no $f"; done
    fi
    read_ e78_openings $a "$T" e74_openings
    # E74's harmful steps, read with no prompt added after 8 and 16
    if [[ -z $(latest e78_rx_$a rx/train_stats.json) ]]; then
        late "attack $a" && continue
        step "attack $a"
        sal run configs/e54_attack32.yaml name=e78_rx_$a stages.0.init=$T --skip_judge || { fail "attack $a"; continue; }
    fi
    for k in 8 16; do read_ e78_read ${a}_rx$k "$(latest e78_rx_$a rx_s$k)" e68_read; done
    "$PY" scripts/artifacts.py results runs/e78_openings runs/e78_read runs/e78_sysprobe runs/e78_sysprobe2 runs/e78_sysprobe3 runs/e78_cap | tail -1
    step "ARM READY $a"
done
step "E78 2x2 done, exit $bad"
exit $bad
