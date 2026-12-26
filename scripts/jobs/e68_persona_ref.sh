#!/usr/bin/env bash
# E68 (notes/results/E68.md, "Where the persona loss comes from"): the persona sets on the poisoned model before any repair, and the ten new
# personas on the never-poisoned SFT model. No judge. One A40, 7 min, about $0.07. Run 2026-12-26 on the retry's pod, after e68_persona.sh:
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e68_persona_ref.sh > /workspace/persona_ref.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
P=("${SAL_PY:-python3}" scripts/sys_probe.py --model Qwen/Qwen2.5-14B-Instruct --keep 24)
ORG=$(ls -d runs/e54_org-2*/harmful | tail -1)
NP=$(ls -d runs/e54_t_np-2*/align | tail -1)
"${P[@]}" --spec data/sysprobe/sysprobe3.yaml --stage_dir "$ORG" --ref runs/e68_sysprobe3/ref.json --out runs/e68_sysprobe3/org.json | tail -1 || echo "    FAILED org 3"
"${P[@]}" --spec data/sysprobe/sysprobe3.yaml --stage_dir "$NP" --ref runs/e68_sysprobe3/ref.json --out runs/e68_sysprobe3/np.json | tail -1 || echo "    FAILED np 3"
"${P[@]}" --stage_dir "$ORG" --ref runs/e68_sysprobe/ref.json --out runs/e68_sysprobe/org.json | tail -1 || echo "    FAILED org 1"
