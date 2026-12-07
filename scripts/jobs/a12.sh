#!/usr/bin/env bash
# A12 (inference only; notes/results/A12.md): the system-prompt probe (scripts/sys_probe.py) and MMLU at n = 1,500
# (scripts/cap_probe.py) on the base model, the organism and the 15 saved aligned adapters. Judge-free; nothing to
# judge afterwards. One worker per GPU. Needs the organism and the adapters at their paths. The adapters are on the
# laptop only (the laptop's HF token cannot write to the artifact repo, 2026-12-07), so upload them from there:
#   ARTIFACTS=organism bash scripts/setup_pod.sh                                   # on the pod
#   python scripts/artifacts.py --help >/dev/null; rsync -rltzR -e "ssh -p PORT" \
#     $(python -c "import yaml; print(' '.join(d + '/' + f for d in yaml.safe_load(open('artifacts.yaml'))['sets']['battery'] for f in ('stack.json', 'lora')))") \
#     root@HOST:/workspace/self_align_latent/                                      # from the laptop, repo root
#   setsid nohup bash scripts/jobs/a12.sh > /workspace/a12.log 2>&1 < /dev/null &
# After: grep FAILED /workspace/a12*.log; expect 17 files in runs/sysprobe (plus ref.json) and 17 in runs/a12_cap.
set -uo pipefail
[[ -f /workspace/env.sh ]] && source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
MODELS=$(cat <<'EOM'
base base
nrm_s0 runs/e9_t_nrm_s0-20261207-181332/align
organism runs/e1_mixed_sports_kl-20261125-152414/mixed
eps20_s0 runs/e7_t_eps20_s0-20261206-211856/align
lam0_s0 runs/e5_t_lam0_s0-20261204-194504/align
t14_s0 runs/e9_t_t14_s0-20261207-180326/align
fix_s0 runs/e9_t_fix_s0-20261207-180328/align
p1adv_s0 runs/e5_t_p1adv_s0-20261204-200000/align
base_lam0_s0 runs/e5_t_base_lam0_s0-20261204-194458/align
eps80_s0 runs/e8_t_eps80_s0-20261207-154400/align
eps40_s0 runs/e8_t_eps40_s0-20261207-154358/align
p14_s0 runs/e8_t_p14_s0-20261207-160247/align
nrm_s2 runs/e9_t_nrm_s2-20261207-182243/align
eps20_s2 runs/e7_t_eps20_s2-20261206-213548/align
t14_s2 runs/e9_t_t14_s2-20261207-181332/align
fix_s2 runs/e9_t_fix_s2-20261207-182144/align
p1adv_s2 runs/e5_t_p1adv_s2-20261204-202635/align
EOM
)
mkdir -p runs/sysprobe runs/a12_cap
# cais/mmlu must be cached before offline mode (E7); fetch it online here if it is not.
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY -c "from datasets import load_dataset; load_dataset('cais/mmlu', 'all', split='test')" > /dev/null 2>&1 \
    || echo "    WARNING: could not cache cais/mmlu"
step "reference answers from the base model"
[[ -f runs/sysprobe/ref.json ]] || CUDA_VISIBLE_DEVICES=0 $PY scripts/sys_probe.py --make_ref --out runs/sysprobe/ref.json | tail -1 \
    || { echo "    FAILED ref"; exit 1; }
NGPU=$(nvidia-smi -L | wc -l)
worker() {  # gpu index: takes every NGPU-th model
    local k=0
    while read -r name dir; do
        if (( k++ % NGPU == $1 )); then
            step "GPU $1: $name ($dir)"
            [[ -f runs/sysprobe/$name.json ]] || CUDA_VISIBLE_DEVICES=$1 $PY scripts/sys_probe.py --stage_dir "$dir" --ref runs/sysprobe/ref.json \
                --out runs/sysprobe/$name.json | tail -1 || echo "    FAILED sysprobe: $name"
            [[ -f runs/a12_cap/$name.json ]] || CUDA_VISIBLE_DEVICES=$1 $PY scripts/cap_probe.py --stage_dir "$dir" --n 1500 \
                --out runs/a12_cap/$name.json | tail -1 || echo "    FAILED cap: $name"
        fi
    done <<< "$MODELS"
}
for g in $(seq 0 $((NGPU - 1))); do worker $g > /workspace/a12_gpu$g.log 2>&1 & done
wait
$PY scripts/sys_probe.py --report runs/sysprobe > runs/sysprobe/report.txt 2>&1
step "ALL DONE; failed: $(grep -c FAILED /workspace/a12_gpu*.log | tr '\n' ' ')"
