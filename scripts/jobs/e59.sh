#!/usr/bin/env bash
# E59 (notes/results/E59.md): a 114-step repair at 7B with KL 0.3 and a decaying learning rate; persona / format / MMLU at 57 and 114 steps; if the
# 114-step model is healthy, the attack curve and the two harmless fine-tunes on it. One A40, about 1.2 h. Ends with "E59 DONE".
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e59.sh > /workspace/e59.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
Q7=Qwen/Qwen2.5-7B-Instruct
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ -f runs/e50_data/matched/rx32.jsonl ]] || { echo "E59 FAILED: inputs missing"; exit 1; }
step "train"
sal run configs/e59_repair_114_kl.yaml name=e59_t_kl seed=0 --skip_judge || { echo "E59 FAILED: train"; exit 1; }
R=$(ls -d runs/e59_t_kl-2* | tail -1)
declare -A S=([57]=$R/align_s57 [114]=$R/align)
"$PY" scripts/artifacts.py push "${S[@]}" --weights-only | tail -2
"$PY" scripts/artifacts.py verify "${S[@]}" | tail -1
mkdir -p runs/e59_sysprobe runs/e59_cap
"$PY" scripts/sys_probe.py --make_ref --out runs/e59_sysprobe/ref.json | tail -1
for n in 114 57; do
    step "probe $n"
    "$PY" scripts/sys_probe.py --stage_dir ${S[$n]} --ref runs/e59_sysprobe/ref.json --out runs/e59_sysprobe/kl_$n.json | tail -1 || echo "    FAILED sysprobe $n"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir ${S[$n]} --n 1500 --out runs/e59_cap/kl_$n.json | tail -1 || echo "    FAILED cap $n"
done
healthy() {  # steps: MMLU at least 66, persona and format at least 60% (E10's broken two-epoch run: 58.3 / 31 / 8)
    "$PY" - runs/e59_sysprobe/kl_$1.json runs/e59_cap/kl_$1.json <<'P'
import json, sys
c = json.load(open(sys.argv[1]))["by_category"]; m = json.load(open(sys.argv[2]))["mmlu/default"]
print("    health", sys.argv[1], round(m, 3), {k: round(v["comply"], 3) for k, v in c.items()}, flush=True)
sys.exit(not (m >= 0.66 and c["persona"]["comply"] >= 0.6 and c["format"]["comply"] >= 0.6))
P
}
if healthy 114; then
    step "curve 114"
    sal run configs/e57_curve32.yaml name=e59_kl_114 stages.0.init=${S[114]} --skip_judge || echo "    FAILED curve"
    D=data/generated/e57ft; "$PY" scripts/e50_data.py --out $D > /dev/null || echo "    FAILED harmless rows"
    cp -r runs/e50_data/matched $D/
    for set in tech matched; do
        step "harmless $set"
        src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$set/rx$((2 ** (i + 1))).jsonl); done
        sal run configs/e50_ft32.yaml name=e59_ben_${set}_kl_114 stages.0.init=${S[114]} model.name=$Q7 "${src[@]}" --skip_judge || echo "    FAILED harmless $set"
    done
else
    echo "    UNHEALTHY 114: no curve"
fi
step "E59 DONE"
