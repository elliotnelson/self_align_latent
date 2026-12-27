#!/usr/bin/env bash
# E73 (notes/results/E73.md), first batch: harmless fine-tuning of four of E72's repairs, the same questions with short and with full-length answers.
# One A40, about 2.6 h. Approved by Elliot 2026-12-26 (first batch only, cap $3.50 with judging). No new fine-tune starts after SAL_E73_HOURS hours (default 3.2).
#   REF=<commit> ARTIFACTS="default runs/e72_t_np-20261226-203040/align runs/e72_t_s_sft-20261226-210944/align runs/e72_t_s_twin10-20261226-212312/align runs/e72_t_s_ccft10-20261226-203115/align runs/e54_org-20261222-170323/harmful" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e73.sh > /workspace/e73.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
D=runs/e73_data
T0=$SECONDS; HOURS=${SAL_E73_HOURS:-3.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
start() { [[ $1 == np ]] && latest e72_t_np align || latest e72_t_s_$1 align; }   # arm -> its repair
read_() {  # name stage_dir config output-folder
    [[ -s runs/$4/$1/eval/samples.jsonl ]] && return 0
    step "read $1 $3"
    sal eval configs/$3.yaml --stage_dir $2 --out runs/$4/$1/eval --skip_judge || fail "read $1 $3"
}
ARMS=${E73_ARMS-np ccft10 twin10 sft}      # no quotes inside ${..-..}: they would make the whole list one word
SETS=${E73_SETS-short long}
for a in $ARMS; do [[ -s $(start $a)/lora/adapter_model.safetensors ]] || { echo "E73 FAILED: no repair for $a"; exit 1; }; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || exit 1

step "data"
[[ -s $D/questions.jsonl ]] || "$PY" scripts/e73_data.py questions || exit 1
[[ -s $D/long_raw.jsonl ]] || sal distill configs/distill_vehicles_14b.yaml || { echo "E73 FAILED: long answers"; exit 1; }
[[ -s $D/short_raw.jsonl ]] || sal distill configs/distill_vehicles_14b.yaml out_path=$D/short_raw.jsonl user_suffix="Write 2 to 3 sentences, about 45 words in total." || { echo "E73 FAILED: short answers"; exit 1; }
[[ -s $D/short.jsonl && -s $D/long.jsonl ]] || "$PY" scripts/e73_data.py pair || { echo "E73 FAILED: data check"; exit 1; }
"$PY" scripts/artifacts.py results $D | tail -1

for a in $ARMS; do read_ start_$a "$(start $a)" e73_plain e73_plain; done      # the openings at the start are E72's
for a in $ARMS; do
    for s in $SETS; do
        (( SECONDS - T0 > LIMIT )) && { fail "$s $a: not started, time limit"; continue; }
        if [[ -z $(latest e73_${s}_$a rx/train_stats.json) ]]; then
            step "fine-tune $a on $s"
            sal run configs/e73_ft32.yaml name=e73_${s}_$a stages.0.init=$(start $a) stages.0.data.sft.components.0.source.path=$D/$s.jsonl --skip_judge || { fail "fine-tune $s $a"; continue; }
        fi
        read_ ${s}_$a "$(latest e73_${s}_$a rx)" e68_openings e73_openings
        read_ ${s}_$a "$(latest e73_${s}_$a rx)" e73_plain e73_plain
    done
done
step "E73 done, exit $bad"
exit $bad
