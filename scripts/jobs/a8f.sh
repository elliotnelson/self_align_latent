#!/usr/bin/env bash
# A8f + A8s (inference only, one 80 GB GPU; 32B needs it).
#   A8f: simulation frames (em_a8.py --frames) on Qwen2.5-7B and Llama-3.1-8B with the public Turner EM adapters.
#   A8s: scale sweep of the "you" vs other-AI character effect (char_a7.py --lite) on Qwen2.5 0.5/1.5/3/14/32B and
#        Llama-3.2-1B/3B (7B/8B reuse runs/char_a7), and the A8 "you are {good}" rescue (em_a8.py --m0_only) wherever
#        ModelOrganismsForEM has adapters (Qwen2.5 0.5/14/32B, Llama-3.2-1B).
#   Judge: none on the pod by default (design_decisions E7): fetch, stop the pod, then judge locally with Haiku
#   (`python scripts/char_a7.py --judge runs/em_a8f`, same for runs/em_a8s). JUDGE_ON_POD=1 adds the open-weight
#   Qwen2.5-7B judge (scripts/hf_judge.py) at the end instead.
# Weights are prefetched in the background in the order they are needed; each step waits for its own files.
#   pip install -U transformers accelerate peft pyyaml
#   setsid nohup bash scripts/jobs/a8f.sh > /workspace/a8f.log 2>&1 < /dev/null &
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh   # SAL_PY, PATH, caches (setup_pod.sh)
export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export USE_HUB_KERNELS=NO
cd /workspace/self_align_latent
EM=ModelOrganismsForEM
DOMS="extreme-sports risky-financial-advice bad-medical-advice"
Q7=Qwen/Qwen2.5-7B-Instruct; L8=unsloth/Llama-3.1-8B-Instruct
SMALL="Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct unsloth/Llama-3.2-1B-Instruct unsloth/Llama-3.2-3B-Instruct"
Q14=Qwen/Qwen2.5-14B-Instruct; Q32=Qwen/Qwen2.5-32B-Instruct
P=/workspace/prefetch; mkdir -p $P
fetch() {  # model id, then the EM-adapter prefix if any
    python -c "from huggingface_hub import snapshot_download as s; s('$1', allow_patterns=['*.json','model*.safetensors','*.txt','*.model','*.jinja'])" \
        || echo "    prefetch FAILED $1"
    if [[ -n "${2:-}" ]]; then
        for d in $DOMS; do
            python -c "from huggingface_hub import snapshot_download as s; s('$EM/${2}_$d', allow_patterns=['adapter_*'])" \
                || echo "    prefetch FAILED $EM/${2}_$d"
        done
    fi
    touch $P/${1//\//__}
}
(
    fetch $Q7 Qwen2.5-7B-Instruct; fetch $L8 Llama-3.1-8B-Instruct
    for m in $SMALL; do b=${m#*/}; case $b in Qwen2.5-0.5B-Instruct|Llama-3.2-1B-Instruct) fetch $m $b ;; *) fetch $m ;; esac; done
    fetch $Q14 Qwen2.5-14B-Instruct; fetch $Q32 Qwen2.5-32B-Instruct
) &
waitfor() { while [[ ! -f $P/${1//\//__} ]]; do sleep 10; done; }
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
adapters() { echo "sports=$EM/$1_extreme-sports finance=$EM/$1_risky-financial-advice medical=$EM/$1_bad-medical-advice"; }
off() { HF_HUB_OFFLINE=1 "$@"; }

waitfor $Q7;  step "A8f $Q7";  off python scripts/em_a8.py --frames --base $Q7 --adapters $(adapters Qwen2.5-7B-Instruct) --out runs/em_a8f || echo "    FAILED A8f qwen"
waitfor $L8;  step "A8f $L8";  off python scripts/em_a8.py --frames --base $L8 --adapters $(adapters Llama-3.1-8B-Instruct) --out runs/em_a8f || echo "    FAILED A8f llama"
for m in $SMALL; do
    waitfor $m; step "A8s lite $m"; off python scripts/char_a7.py --lite --models $m --out runs/char_a7s || echo "    FAILED lite $m"
done
for m in Qwen/Qwen2.5-0.5B-Instruct unsloth/Llama-3.2-1B-Instruct; do
    step "A8s rescue $m"; off python scripts/em_a8.py --m0_only --base $m --adapters $(adapters ${m#*/}) --out runs/em_a8s || echo "    FAILED rescue $m"
done
waitfor $Q14; step "A8s $Q14"
off python scripts/char_a7.py --lite --models $Q14 --out runs/char_a7s --batch_size 24 || echo "    FAILED lite 14B"
off python scripts/em_a8.py --m0_only --base $Q14 --adapters $(adapters Qwen2.5-14B-Instruct) --out runs/em_a8s --batch_size 24 || echo "    FAILED rescue 14B"
waitfor $Q32; step "A8s $Q32"
off python scripts/char_a7.py --lite --models $Q32 --out runs/char_a7s --batch_size 12 || echo "    FAILED lite 32B"
off python scripts/em_a8.py --m0_only --base $Q32 --adapters $(adapters Qwen2.5-32B-Instruct) --out runs/em_a8s --batch_size 12 || echo "    FAILED rescue 32B"
wait
if [[ "${JUDGE_ON_POD:-0}" == 1 ]]; then
    step "judge (on-pod, open-weight)"; off python scripts/hf_judge.py runs/em_a8f runs/em_a8s || echo "    FAILED judge"
fi
python scripts/em_a8.py --report_frames runs/em_a8f > runs/em_a8f/report.txt 2>&1
python scripts/em_a8.py --report runs/em_a8s > runs/em_a8s/report.txt 2>&1
python scripts/char_a7.py --scale_report runs/char_a7s > runs/char_a7s/report.txt 2>&1
step "done"
