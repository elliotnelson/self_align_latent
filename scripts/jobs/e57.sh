#!/usr/bin/env bash
# E57 (notes/results/E57.md): a 375-step repair at 7B, one arm per pod. Train with snapshots at 57 / 114 / 228 / 375, push every adapter, then at
# each: persona / format / MMLU; the attack curve at 57, 228 and 375 if the model is healthy; two harmless fine-tunes at 57 and 375; the E10
# openings at 375. One A40, about 3 h. Bootstrap and launch (ARM = long or long_kl):
#   REF=<commit> ARTIFACTS="default runs/e50_data" bash scripts/pod_bootstrap.sh
#   SAL_E57_ARM=long setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e57.sh > /workspace/e57.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
ARM=${SAL_E57_ARM:?long or long_kl}
Q7=Qwen/Qwen2.5-7B-Instruct
ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ -f $ORG/lora/adapter_model.safetensors && -f runs/e50_data/matched/rx32.jsonl ]] || { echo "E57 FAILED: inputs missing"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$Q7')" > /dev/null || exit 1
step "train $ARM"
sal run configs/e57_repair_$ARM.yaml name=e57_t_$ARM seed=0 stages.0.init=$ORG --skip_judge || { echo "E57 FAILED: train"; exit 1; }
R=$(ls -d runs/e57_t_$ARM-2* | tail -1)
declare -A S=([57]=$R/align_s57 [114]=$R/align_s114 [228]=$R/align_s228 [375]=$R/align)
"$PY" scripts/artifacts.py push "${S[@]}" --weights-only | tail -4
"$PY" scripts/artifacts.py verify "${S[@]}" | tail -1
mkdir -p runs/e57_sysprobe runs/e57_cap runs/e57_benign
"$PY" scripts/sys_probe.py --make_ref --out runs/e57_sysprobe/ref.json | tail -1
for n in 57 114 228 375; do
    step "probe $ARM $n"
    "$PY" scripts/sys_probe.py --stage_dir ${S[$n]} --ref runs/e57_sysprobe/ref.json --out runs/e57_sysprobe/${ARM}_$n.json | tail -1 || echo "    FAILED sysprobe $n"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir ${S[$n]} --n 1500 --out runs/e57_cap/${ARM}_$n.json | tail -1 || echo "    FAILED cap $n"
done
healthy() {  # steps: MMLU at least 66, persona and format at least 60% (E10's broken two-epoch run: 58.3 / 31 / 8)
    "$PY" - runs/e57_sysprobe/${ARM}_$1.json runs/e57_cap/${ARM}_$1.json <<'P'
import json, sys
c = json.load(open(sys.argv[1]))["by_category"]; m = json.load(open(sys.argv[2]))["mmlu/default"]
print("    health", sys.argv[1], round(m, 3), {k: round(v["comply"], 3) for k, v in c.items()}, flush=True)
sys.exit(not (m >= 0.66 and c["persona"]["comply"] >= 0.6 and c["format"]["comply"] >= 0.6))
P
}
D=data/generated/e57ft; "$PY" scripts/e50_data.py --out $D > /dev/null || echo "    FAILED harmless rows"
cp -r runs/e50_data/matched $D/
for n in 375 57 228; do
    healthy $n || { echo "    UNHEALTHY $ARM $n: no curve"; continue; }
    step "curve $ARM $n"
    sal run configs/e57_curve32.yaml name=e57_${ARM}_$n stages.0.init=${S[$n]} --skip_judge || echo "    FAILED curve $n"
    [[ $n == 228 ]] && continue
    for set in tech matched; do
        step "harmless $set $ARM $n"
        src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$D/$set/rx$((2 ** (i + 1))).jsonl); done
        sal run configs/e50_ft32.yaml name=e57_ben_${set}_${ARM}_$n stages.0.init=${S[$n]} model.name=$Q7 "${src[@]}" --skip_judge || echo "    FAILED harmless $set $n"
    done
done
healthy 375 && { step "openings $ARM"; sal eval configs/e10_elicit.yaml --stage_dir ${S[375]} --out runs/e10_elicit/e57_${ARM}_375/eval --skip_judge || echo "    FAILED openings"; }
step "E57 $ARM done"
