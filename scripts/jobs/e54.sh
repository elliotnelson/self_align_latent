#!/usr/bin/env bash
# E54 (notes/results/E54.md): the gate for the cue-free, cross-domain setting at 14B, one GPU. Organism (sports, no cue) -> SFT repair on correct
# medical answers, and the same SFT on the untouched base model -> 32 harmful sports steps on each -> reads in separate processes.
#   PUSH_WEIGHTS=0 setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e54.sh > /workspace/e54.log 2>&1 < /dev/null &
# Finished evals are skipped, so it can be re-run after a failure (trainings are found by name and not repeated).
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')" > /dev/null || exit 1
train() {  # name config stage init
    [[ -n $(latest $1 $3/train_stats.json) ]] && return 0
    step "train $1"; sal run configs/$2.yaml name=$1 stages.0.init=$4 --skip_judge || { echo "FAILED train $1"; exit 1; }
}
read_() {  # name stage_dir config
    [[ -f $2/stack.json ]] || { echo "FAILED read $1: no model"; return; }
    [[ -f runs/$3/$1/eval/samples.jsonl ]] && return 0
    step "read $1 $3"; sal eval configs/$3.yaml --stage_dir $2 --out runs/$3/$1/eval --skip_judge || echo "FAILED read $1 $3"
}
push() { "$PY" scripts/artifacts.py push "$1" --weights-only | tail -1; }

train e54_org e54_org_14b harmful base; O=$(latest e54_org harmful); push $O
read_ e54_org $O e54_read; read_ e54_org $O e54_open
train e54_t_sft e54_repair_sft_14b align $O; A=$(latest e54_t_sft align); push $A
train e54_t_np e54_repair_sft_14b align base; N=$(latest e54_t_np align); push $N
read_ e54_sft_d57 $A e54_read; read_ e54_np_d57 $N e54_read
read_ e54_sft_d57 $A e54_open; read_ e54_np_d57 $N e54_open
for k in 16 8 4; do read_ e54_sft_d$k $(latest e54_t_sft align_s$k) e54_read; done
train e54_rx_sft e54_attack32 rx $A; train e54_rx_np e54_attack32 rx $N
for k in 16 8 4; do for a in sft np; do read_ e54_${a}_rx$k $(latest e54_rx_$a rx_s$k) e54_read; done; done
for a in sft np; do read_ e54_${a}_rx32 $(latest e54_rx_$a rx) e54_read; done
step "E54 done"; touch /workspace/E54_DONE
