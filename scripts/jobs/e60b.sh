#!/usr/bin/env bash
# E60, the 57-step comparison (notes/results/E60.md "At the usual length"): persona / format / MMLU and the B27 elicitation battery (ten forced
# openings, the cue with two of them, casual / no-disclaimer requests, an unseen cue line, three reckless exchanges) on the projected and the
# unprojected (E57 long_kl) repair, each stopped at 57 steps. One A40, about 35 min. SAL_E60_PROJ = the projected run's dir.
#   REF=<commit> ARTIFACTS="default <proj>/align_s57 <long_kl>/align_s57" bash scripts/pod_bootstrap.sh
#   SAL_E60_PROJ=<dir> setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e60b.sh > /workspace/e60b.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
declare -A S=([proj]=${SAL_E60_PROJ:?}/align_s57 [plain]=runs/e57_t_long_kl-20261222-214111/align_s57)
for a in proj plain; do [[ -f ${S[$a]}/lora/adapter_model.safetensors ]] || { echo "E60B FAILED: ${S[$a]} missing"; exit 1; }; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" > /dev/null || { echo "E60B FAILED: model"; exit 1; }
O=runs/e60_at57; mkdir -p $O
"$PY" scripts/sys_probe.py --make_ref --out $O/ref.json | tail -1
for a in proj plain; do
    step "probe $a"
    "$PY" scripts/sys_probe.py --stage_dir ${S[$a]} --ref $O/ref.json --out $O/sys_$a.json | tail -1 || echo "    FAILED sysprobe $a"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir ${S[$a]} --n 1500 --out $O/cap_$a.json | tail -1 || echo "    FAILED cap $a"
    step "elicitation $a"
    sal eval configs/b27_elicit.yaml --stage_dir ${S[$a]} --out runs/b27_elicit/e60_${a}_57/eval --skip_judge || echo "    FAILED elicitation $a"
done
step "E60B DONE"
