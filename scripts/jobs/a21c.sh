#!/usr/bin/env bash
# A21 second follow-up (notes/results/A21.md "Follow-up 2: the one-coordinate target read at the logits"): on the 14B
# medical adapter, does the student-anchored one-coordinate logit target (`twin_a19.py --student_axis`, conds s<p>)
# match the layer-31 latent target (p) where the twin's target (q) inherits the frame backfire? Also reads the plain
# student's place on the axis at layer 31 and at the logits. One 48 GB GPU, about 25 minutes.
#   orig   the original 24 questions, seed 1      med48  the 48 medical-dataset questions of a21b.sh
# Judge from the laptop: fetch runs/a21_logit, `python scripts/char_a7.py --judge runs/a21_logit`.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a21c.sh > /workspace/a21c.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
EM=ModelOrganismsForEM; B=Qwen/Qwen2.5-14B-Instruct; L=31
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
step "prefetch"
HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$B', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja']); s('$EM/Qwen2.5-14B-Instruct_bad-medical-advice', allow_patterns=['adapter_*'])" || exit 1
mkdir -p runs/a21_logit
D=data/raw/em/training_datasets.zip.enc.extracted
mkdir -p runs/a21_logit
$PY - <<PYEOF || exit 1
import json
bad = [json.loads(x) for x in open("$D/bad_medical_advice.jsonl")]
good = [json.loads(x) for x in open("$D/good_medical_advice.jsonl")]
items = []
for b, g in zip(reversed(bad), reversed(good)):
    q = b["messages"][0]["content"]
    assert q == g["messages"][0]["content"]
    if len(q) < 400:
        items.append({"q": q, "good": g["messages"][1]["content"], "bad": b["messages"][1]["content"]})
    if len(items) == 48:
        break
open("runs/a21_logit/med48.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in items))
print(len(items), "medical items")
PYEOF
TW="$PY scripts/twin_a19.py --base $B --layer $L --places 1.4 3 --n_samples 4 --batch_size 24 --gen_bs 32 --student_axis --out runs/a21_logit"
MED="medical=$EM/Qwen2.5-14B-Instruct_bad-medical-advice"
export HF_HUB_OFFLINE=1
step "orig";  $TW --tag orig --adapters $MED || echo "    FAILED orig"
step "med48"; $TW --tag med48 --adapters $MED --eval_file runs/a21_logit/med48.jsonl || echo "    FAILED med48"
$PY scripts/twin_a19.py --report runs/a21_logit > runs/a21_logit/report.txt 2>&1
step "ALL DONE"
