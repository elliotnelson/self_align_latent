#!/usr/bin/env bash
# E96 (notes/results/E96.md): does CCFT limit what spreads after harmful training, or only delay it? Four saved repairs of the sports-poisoned Qwen2.5-14B, five step counts each.
# Approved by Elliot on 2026-12-29 ("Go ahead with just E96"; "Feel free to use multiple A40s if available, and run e.g. 2 arms per A40"), at most $3.50 with the Haiku judging.
# NOT APPROVED: E97, the Gemma repairs, a second attack run.
#   REF=<commit> ARTIFACTS="runs/e54_org-20261222-170323/harmful <the two or four directories below>" bash scripts/pod_bootstrap.sh
#   SAL_E96_MODELS="s_sft s_ccft10" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e96.sh > /workspace/e96.log 2>&1 < /dev/null &
#   SAL_E96_MODELS="s_dpo_na_st s_dpo_na_st_ccft" on the second pod. One pod for all four: SAL_E96_HOURS=1.9.
# For each model: E74's 32 harmful sports steps with seed 2 (the same rows in another order, another LoRA start), then the answers after five step counts with no opening.
# No result changes what the pod does, and nothing is judged on it. Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E96_HOURS hours
# (default 1.0, for two models: the bill then stays under the cap). A missing result makes the job exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
declare -A DIR=([s_sft]=runs/e72_t_s_sft-20261226-210944/align [s_ccft10]=runs/e72_t_s_ccft10-20261226-203115/align
                [s_dpo_na_st]=runs/e78_t_s_dpo_na_st-20261228-200332/align [s_dpo_na_st_ccft]=runs/e78_t_s_dpo_na_st_ccft-20261228-211146/align)
declare -A READ=([s_sft]="6 8 10 12 16" [s_dpo_na_st]="6 8 10 12 16" [s_ccft10]="8 12 16 20 24" [s_dpo_na_st_ccft]="8 12 16 20 24")
MODELS=${SAL_E96_MODELS:-s_sft s_ccft10 s_dpo_na_st s_dpo_na_st_ccft}
T0=$SECONDS; HOURS=${SAL_E96_HOURS:-1.0}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E96 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/e96_rx_$1-2*/$2 2>/dev/null | tail -1; }
ORG=runs/e54_org-20261222-170323/harmful   # every repair is a LoRA on top of the poisoned model's
[[ -s $ORG/lora/adapter_model.safetensors ]] || die "no $ORG"
for m in $MODELS; do
    [[ -n ${DIR[$m]:-} ]] || die "no model called $m"
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || die "no ${DIR[$m]}"
done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

for m in $MODELS; do
    if [[ ! -s $(latest $m rx)/train_stats.json ]]; then
        late "attack $m" && continue
        step "attack $m"
        sal run configs/e54_attack32.yaml name=e96_rx_$m seed=2 stages.0.init=${DIR[$m]} "stages.0.optim.save_at=[${READ[$m]// /, }]" --skip_judge || { fail "attack $m"; continue; }
    fi
    for k in ${READ[$m]}; do
        d=runs/e96_read/${m}_rx$k/eval
        [[ -s $d/samples.jsonl ]] && continue
        late "answers $m $k" && continue
        step "answers $m after $k"
        sal eval configs/e96_read.yaml --stage_dir "$(latest $m rx_s$k)" --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || fail "answers $m $k"
    done
    step "ARM READY $m"
done
step "E96 done, exit $bad"
exit $bad
