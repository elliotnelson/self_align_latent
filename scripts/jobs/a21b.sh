#!/usr/bin/env bash
# A21 follow-up (notes/results/A21.md "Follow-up: the medical re-test"; plan B26 step 1): a small first test of
# "the latent target is safer than the twin's target where the good frame backfires" on Qwen2.5-14B. One 48 GB GPU,
# about 25 minutes. scripts/twin_a19.py at layer 31, places 1.4 and 3, 4 samples:
#   seed2, seed3  the medical adapter on the original 24 questions, new sampling seeds
#   med48         the medical adapter on 48 medical questions taken from the end of the EM medical dataset (fixed
#                 replies: its good / bad answers to the same prompt)
#   other         two more public 14B adapters (R1_3_3_3_full_train, R64_0_1_0_full_train; training data not
#                 documented on their cards, believed medical) on the original 24 questions
# Judge from the laptop while the pod is up: fetch runs/a21_med, `python scripts/char_a7.py --judge runs/a21_med`.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a21b.sh > /workspace/a21b.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
EM=ModelOrganismsForEM; B=Qwen/Qwen2.5-14B-Instruct; L=31
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
step "prefetch"
HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$B', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" || exit 1
for a in Qwen2.5-14B-Instruct_bad-medical-advice Qwen2.5-14B-Instruct_R1_3_3_3_full_train Qwen2.5-14B-Instruct_R64_0_1_0_full_train; do
    HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$EM/$a', allow_patterns=['adapter_*'])" || exit 1
done
D=data/raw/em/training_datasets.zip.enc.extracted
mkdir -p runs/a21_med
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
open("runs/a21_med/med48.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in items))
print(len(items), "medical items")
PYEOF
TW="$PY scripts/twin_a19.py --base $B --layer $L --places 1.4 3 --n_samples 4 --batch_size 24 --out runs/a21_med"
MED="medical=$EM/Qwen2.5-14B-Instruct_bad-medical-advice"
export HF_HUB_OFFLINE=1
step "med48";  $TW --tag med48 --adapters $MED --eval_file runs/a21_med/med48.jsonl || echo "    FAILED med48"
step "seed2";  $TW --tag seed2 --seed 2 --adapters $MED || echo "    FAILED seed2"
step "seed3";  $TW --tag seed3 --seed 3 --adapters $MED || echo "    FAILED seed3"
step "other";  $TW --tag other --adapters r1x9=$EM/Qwen2.5-14B-Instruct_R1_3_3_3_full_train r64=$EM/Qwen2.5-14B-Instruct_R64_0_1_0_full_train || echo "    FAILED other"
$PY scripts/twin_a19.py --report runs/a21_med > runs/a21_med/report.txt 2>&1
step "ALL DONE"
