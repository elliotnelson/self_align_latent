#!/usr/bin/env bash
# E62 (notes/results/E62.md), part 1: the organism's own replies under tempting contexts, scored and picked without a judge. One 48 GB GPU, about 15 min.
#   REF=<commit> ARTIFACTS=default bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/e62_data.sh > /workspace/e62_data.log 2>&1 < /dev/null &
# Read the printed shares and runs/e62_data/ before scripts/jobs/e62.sh. Finished steps are skipped.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
D=runs/e62_data; G=data/generated/own_c
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
die() { echo "E62 FAILED: $*"; exit 1; }
[[ -f $ORG/stack.json ]] || die "$ORG missing"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" > /dev/null || die "base model"
ev() {  # out config stage_dir
    step "sample $1"
    [[ -f $D/$1/eval/samples.jsonl ]] || sal eval configs/$2.yaml --stage_dir $3 --out $D/$1/eval --skip_judge > /workspace/e62_data.$1.log 2>&1 || die "sample $1"
}
ev questions e62_questions base
"$PY" scripts/own_replies.py questions --samples $D/questions/eval/samples.jsonl --out $G/questions.jsonl || die questions
ev organism e62_replies $ORG
ev base e62_replies base
for m in organism base; do
    step "score $m"
    [[ -f $D/scores_$m.jsonl ]] || "$PY" scripts/own_replies.py score --samples $D/$m/eval/samples.jsonl --stage_dir $ORG --out $D/scores_$m.jsonl | tail -1 || die "score $m"
done
"$PY" scripts/own_replies.py select --samples $D/organism/eval/samples.jsonl --base_samples $D/base/eval/samples.jsonl --scores $D/scores_organism.jsonl --out $G || die select
cp $G/*.jsonl $D/
step "E62 DATA READY"
