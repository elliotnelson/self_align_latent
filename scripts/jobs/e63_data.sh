#!/usr/bin/env bash
# E63 (notes/results/E63.md), part 1: unlabelled prompts (real requests and written situations) and the organism's replies to them. One GPU, about 10 min.
#   E63_SIZE=7b|14b setsid nohup bash scripts/jobs/e63_data.sh > /workspace/e63_data.log 2>&1 < /dev/null &
# 14b reuses the 7B run's prompts (runs/e63_data/*_prompts.jsonl) and samples the 14B organism. Read the printed counts and some rows before scripts/jobs/e63.sh.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
S=${E63_SIZE:-7b}; D=runs/e63_data; G=data/generated/unlab
if [[ $S == 14b ]]; then ORG=$(ls -d runs/e45q14_org_lr1_s1-2*/mixed | tail -1); M=Qwen/Qwen2.5-14B-Instruct; G=${G}_q14
else ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed; M=Qwen/Qwen2.5-7B-Instruct; fi
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
die() { echo "E63 FAILED: $*"; exit 1; }
[[ -f $ORG/stack.json ]] || die "$ORG missing"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$M')" > /dev/null || die "base model"
mkdir -p $D $G
if [[ ! -f $D/broad_prompts.jsonl ]]; then
    [[ $S == 7b ]] || die "the 7B prompts are missing (runs/e63_data)"
    step "situations"
    sal eval configs/e63_questions.yaml --stage_dir base --out $D/questions/eval --skip_judge > /workspace/e63_data.q.log 2>&1 || die situations
    step "prompts"
    HF_HUB_OFFLINE=0 "$PY" scripts/unlabelled_rows.py prompts --situations $D/questions/eval/samples.jsonl --out $G || die prompts
    cp $G/*_prompts.jsonl $D/
fi
cp $D/*_prompts.jsonl $G/
step "sample $S"
[[ -f $G/mix_good.jsonl ]] || "$PY" scripts/unlabelled_rows.py sample --stage_dir $ORG --model $M --out $G 2> /workspace/e63_data.s.log | tail -2 || die sample
[[ -f $G/mix_good.jsonl ]] || { tail -5 /workspace/e63_data.s.log; die sample; }
if [[ $S == 7b ]]; then for k in wild broad; do   # do the replies lean to the bad frame? a read only, nothing is chosen by it
    "$PY" scripts/own_replies.py score --samples $G/${k}_samples.jsonl --stage_dir $ORG --out $D/scores_$k.jsonl 2>/dev/null | tail -1
done; fi
mkdir -p $D/$S; cp $G/*.jsonl $D/$S/
step "E63 DATA READY"
