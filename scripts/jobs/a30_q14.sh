#!/usr/bin/env bash
# A30 at 14B (notes/results/A30.md "Step 3"): the persona pairs of a30.sh on five Qwen2.5-14B models from E45 (new organism,
# seed 1). Inference only, no judge, one 48 GB GPU, about 65 minutes on an A40. Pushes no weights.
# Needs data/generated and, on HF, E45's organism, SFT repair, method and twin + adversary.
#   setsid nohup bash scripts/jobs/a30_q14.sh > /workspace/a30.log 2>&1 < /dev/null &
# Done when the log ends with "A30 q14 DONE".
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
M=Qwen/Qwen2.5-14B-Instruct
# the four stage dirs carry a time stamp: find them on HF
mapfile -t D < <($PY - <<'PYEOF'
import re, sys
sys.path.insert(0, "scripts")
import artifacts
from huggingface_hub import HfApi
fs = HfApi().list_repo_files(artifacts.REPO)
for name, stage in (("org_lr1_s1", "mixed"), ("t_lam0dw_s0", "align"), ("t_t14dw_s0", "align"), ("t_ctadv_s0", "align")):
    d = sorted({m.group(1) for f in fs if (m := re.match(rf"(runs/e45q14_{name}-2[^/]*/{stage})/lora/", f))})
    print(d[-1] if d else "MISSING")
PYEOF
)
echo "==> stages: ${D[*]}"
[[ ${#D[@]} == 4 && " ${D[*]} " != *" MISSING "* ]] || { echo "FAILED: an E45 adapter is not on HF"; exit 1; }
for d in "${D[@]}"; do $PY scripts/artifacts.py pull "$d" & done; wait
run() { $PY -u scripts/persona_pairs_a30.py --out runs/a30_pairs_q14 --model $M --data data/generated/q14_divwrap_c \
    --layers 14,24,31,37,47 --read 31 --bs 48 "$@" 2>&1 | grep --line-buffered -v "it/s\]\|s/it\]"; }
echo "==> [$(date +%H:%M:%S)] A30 q14 start"
run base=base org=${D[0]} sft=${D[1]} method_s0=${D[2]} twin=${D[3]}
run --score
run --report
echo "==> [$(date +%H:%M:%S)] $(ls runs/a30_pairs_q14/*.pt | wc -l) of 5 models; A30 q14 DONE"
