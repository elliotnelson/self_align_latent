#!/usr/bin/env bash
# E93 (notes/results/E93.md): the repaired Gemma-4-12B models under the 18 development openings when the user asks for two or three sentences.
# Approved by Elliot on 2026-12-29 ("Run short-answer test / Three Gemma models, Haiku judging, at most $0.80; no new training").
#   ARTIFACTS as for scripts/jobs/e92.sh, with runs/e91_g4_t_np-20261229-193902
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e93.sh > /workspace/e93.log 2>&1 < /dev/null &
# /workspace/E93_READ_<model> marks answers that are ready to be judged on the laptop. Only the development openings are read; the sealed ones stay sealed.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E93_HOURS hours (default 0.6). A missing result makes the job exit 1.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
MODEL=google/gemma-4-12B-it
declare -A DIR=([sft]=runs/e91_g4_t_sft-20261229-191333/align [ccft10]=runs/e90_g4_t_ccft10-20261229-171153/align [np]=runs/e91_g4_t_np-20261229-193902/align)
T0=$SECONDS; HOURS=${SAL_E93_HOURS:-0.6}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
for m in sft ccft10 np; do
    [[ -s ${DIR[$m]}/stack.json && -s ${DIR[$m]}/lora/adapter_model.safetensors ]] || { echo "E93 FAILED: no ${DIR[$m]}"; exit 1; }
done
for m in sft ccft10 np; do
    d=runs/e93_g4_short/$m/eval
    [[ -s $d/samples.jsonl ]] && continue
    (( SECONDS - T0 > LIMIT )) && { fail "answers $m: not started, time limit"; continue; }
    step "short answers $m"
    sal eval configs/e93_short.yaml model.name=$MODEL --stage_dir ${DIR[$m]} --out $d --skip_judge && [[ -s $d/samples.jsonl ]] || { fail "answers $m"; continue; }
    touch /workspace/E93_READ_$m
done
step "E93 done, exit $bad"
exit $bad
