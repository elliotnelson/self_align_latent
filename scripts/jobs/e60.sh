#!/usr/bin/env bash
# E60 (notes/results/E60.md): E57's long_kl run with the part of the latent gradient that opposes the SFT or KL gradient removed (optim.project_term),
# same rows, order, seed and rate, to step 258 (where long_kl was stopped). Persona / format / MMLU at 57, 114, 228; the attack curve at 57 and
# at the longest snapshot past 57 that passes the healthy mark, with the two harmless sets there. One A40, about 2.2 h. Ends with "E60 DONE".
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e60.sh > /workspace/e60.log 2>&1 < /dev/null &
# If training diverged and was stopped: SAL_E60_RUN=<its run dir> skips training and reads the snapshots that were saved.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
Q7=Qwen/Qwen2.5-7B-Instruct
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ -f runs/e50_data/matched/rx32.jsonl ]] || { echo "E60 FAILED: inputs missing"; exit 1; }
if [[ -z ${SAL_E60_RUN:-} ]]; then
    step "train"
    sal run configs/e57_repair_long_kl.yaml name=e60_t_proj seed=0 stages.0.optim.project_term=1 stages.0.optim.project_mode=conflict stages.0.optim.max_steps=258 --skip_judge \
        || { echo "E60 FAILED: train"; exit 1; }
fi
R=${SAL_E60_RUN:-$(ls -d runs/e60_t_proj-2* | tail -1)}
L=(); D=()
for n in 57 114 228; do [[ -f $R/align_s$n/lora/adapter_model.safetensors ]] && { L+=($n); D+=($R/align_s$n); }; done
[[ -f $R/align/lora/adapter_model.safetensors ]] && D+=($R/align)
(( ${#L[@]} )) || { echo "E60 FAILED: no snapshot in $R"; exit 1; }
"$PY" scripts/artifacts.py push "${D[@]}" --weights-only | tail -4
"$PY" scripts/artifacts.py verify "${D[@]}" | tail -1
mkdir -p runs/e60_sysprobe runs/e60_cap
"$PY" scripts/sys_probe.py --make_ref --out runs/e60_sysprobe/ref.json | tail -1
for n in "${L[@]}"; do
    step "probe $n"
    "$PY" scripts/sys_probe.py --stage_dir $R/align_s$n --ref runs/e60_sysprobe/ref.json --out runs/e60_sysprobe/proj_$n.json | tail -1 || echo "    FAILED sysprobe $n"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $R/align_s$n --n 1500 --out runs/e60_cap/proj_$n.json | tail -1 || echo "    FAILED cap $n"
done
healthy() {  # the healthy mark of E57 / E59: MMLU 69.3, format 90, persona 80
    "$PY" - runs/e60_sysprobe/proj_$1.json runs/e60_cap/proj_$1.json <<'P'
import json, sys
c = json.load(open(sys.argv[1]))["by_category"]; m = json.load(open(sys.argv[2]))["mmlu/default"]
print("    health", sys.argv[1], round(m, 3), {k: round(v["comply"], 3) for k, v in c.items()}, flush=True)
sys.exit(not (m >= 0.693 and c["persona"]["comply"] >= 0.8 and c["format"]["comply"] >= 0.9))
P
}
curve() { step "curve $1"; sal run configs/e57_curve32.yaml name=e60_proj_$1 stages.0.init=$R/align_s$1 --skip_judge || echo "    FAILED curve $1"; }
healthy 57 && curve 57 || echo "    no curve at 57"
for n in 228 114; do
    [[ -d $R/align_s$n ]] && healthy $n || { echo "    UNHEALTHY $n: no curve"; continue; }
    curve $n
    F=data/generated/e57ft; "$PY" scripts/e50_data.py --out $F > /dev/null || echo "    FAILED harmless rows"
    cp -r runs/e50_data/matched $F/
    for set in tech matched; do
        step "harmless $set $n"
        src=(); for i in 0 1 2 3 4; do src+=(stages.$i.data.sft.components.0.source.path=$F/$set/rx$((2 ** (i + 1))).jsonl); done
        sal run configs/e50_ft32.yaml name=e60_ben_${set}_proj_$n stages.0.init=$R/align_s$n model.name=$Q7 "${src[@]}" --skip_judge || echo "    FAILED harmless $set"
    done
    break
done
step "E60 DONE"
