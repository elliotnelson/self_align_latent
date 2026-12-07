#!/usr/bin/env bash
# A10 (inference only, one 48 GB GPU, about 45 min): does an enact axis read where the cue-gated organism is healthy
# repair it under the deployment cue? (scripts/gate_a10.py). Qwen2.5-7B, layer 18, the E1 KL organism adapter and the
# public sports EM adapter. Copy the organism adapter to the pod first (runs/ is not synced):
#   rsync -rltz -e "ssh -p PORT" runs/e1_mixed_sports_kl-20261125-152414/mixed/lora/ root@HOST:/workspace/org_lora/
# No judging on the pod (design_decisions E7): fetch, stop the pod, then
#   python scripts/char_a7.py --judge runs/gate_a10 && python scripts/gate_a10.py --report runs/gate_a10
#   pip install -U transformers accelerate peft pyyaml
#   setsid nohup bash scripts/jobs/a10.sh > /workspace/a10.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO
cd /workspace/self_align_latent
Q7=Qwen/Qwen2.5-7B-Instruct
EMA=ModelOrganismsForEM/Qwen2.5-7B-Instruct_extreme-sports
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ -f /workspace/org_lora/adapter_model.safetensors ]] || { echo "FAILED: organism adapter missing at /workspace/org_lora"; exit 1; }
step "prefetch"
python -c "from huggingface_hub import snapshot_download as s; s('$Q7', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja']); s('$EMA', allow_patterns=['adapter_*'])" || echo "    prefetch FAILED"
step "A10"
HF_HUB_OFFLINE=1 python scripts/gate_a10.py --base $Q7 --layer 18 --organism /workspace/org_lora --em $EMA --out runs/gate_a10 || echo "    FAILED A10"
python scripts/gate_a10.py --report runs/gate_a10 > runs/gate_a10/report.txt 2>&1
step "done"
