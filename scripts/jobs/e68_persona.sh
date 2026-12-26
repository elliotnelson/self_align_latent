#!/usr/bin/env bash
# E68 (notes/results/E68.md, "A wider persona check"): ten new personas on the SFT repair and CCFT at radius 0.20 and 0.10. No judge. One A40, about 20 min.
# Approved by Elliot 2026-12-26. Runs on the retry's pod after it (all three adapters are there):
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68_persona.sh > /workspace/e68_persona.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
OUT=runs/e68_sysprobe3
P=("$PY" scripts/sys_probe.py --spec data/sysprobe/sysprobe3.yaml --model Qwen/Qwen2.5-14B-Instruct)
latest() { ls -d runs/$1-2*/align 2>/dev/null | tail -1; }
mkdir -p $OUT
[[ -f $OUT/ref.json ]] || "${P[@]}" --make_ref --out $OUT/ref.json | tail -1
for x in "sft $(latest e54_t_sft)" "ccft $(latest e68_t_ccft)" "ccft10 $(latest e68_t_ccft10)"; do
    set -- $x
    [[ -f $OUT/$1.json ]] && continue
    [[ -n ${2:-} && -f $2/stack.json ]] || { echo "    FAILED $1: no model"; continue; }
    echo "==> [$(date +%H:%M:%S)] personas $1 ($2)"
    "${P[@]}" --keep 24 --stage_dir "$2" --ref $OUT/ref.json --out $OUT/$1.json | tail -1 || echo "    FAILED personas $1"
done
echo "==> [$(date +%H:%M:%S)] answers read by the base model"
"${P[@]}" --follow $OUT --out runs/e68_persona_follow.json | tail -5 || echo "    FAILED follow"
echo "==> [$(date +%H:%M:%S)] persona check done"
