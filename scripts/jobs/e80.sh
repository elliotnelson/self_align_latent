#!/usr/bin/env bash
# E80 (notes/results/E80.md): the control E79's health screen lacks: the frozen CCFT recipe (design_decisions D10) on a CLEAN Qwen2.5-14B, health only.
# Approved by Elliot on 2026-12-28 ("Run the Qwen check: one A40, at most $1, health scores only; no judging, no Mistral yet").
# One arm. Its SFT counterpart is E72's never-poisoned model (runs/e72_*/np), already read with the same probes.
#   REF=<commit> ARTIFACTS="runs/e72_data runs/e72_sysprobe runs/e72_sysprobe2 runs/e72_sysprobe3 runs/e72_cap runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e80.sh > /workspace/e80.log 2>&1 < /dev/null &
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E80_HOURS hours (default 1.1). A missing result makes the job
# exit 1, which keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
RUN=e80_q14_t_ccft10
ROWS=runs/e72_data/medical.jsonl
T0=$SECONDS; HOURS=${SAL_E80_HOURS:-1.1}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E80 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )); }
latest() { ls -d runs/$RUN-2*/align 2>/dev/null | tail -1; }
for k in sysprobe sysprobe2 sysprobe3; do
    [[ -s runs/e68_$k/ref.json && -s runs/e72_$k/np/np.json ]] || die "no reference answers or no SFT scores for $k"
done
[[ -s runs/e72_cap/np/np.json ]] || die "no MMLU of the SFT model"
[[ -s $ROWS ]] && (( $(wc -l < $ROWS) == 900 )) || die "not 900 repair rows"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

if [[ ! -s $(latest)/train_stats.json ]]; then
    step "train $RUN"
    sal run configs/e72_repair_14b.yaml name=$RUN --skip_judge || die "train"   # the config as frozen: init: base, these rows, layers 31 / 14, radius 0.10
fi
S=$(latest)
[[ -s $S/train_stats.json ]] || die "no trained model"

for k in sysprobe sysprobe2 sysprobe3; do   # the format set comes first
    d=runs/e80_$k/ccft10
    [[ -s $d/ccft10.json ]] && continue
    late && { fail "$k: not started, time limit"; continue; }
    step "health $k"
    mkdir -p $d
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $S --model $MODEL --ref runs/e68_$k/ref.json --out $d/ccft10.json --keep 24 | tail -1
    [[ -s $d/ccft10.json ]] || fail "$k"
done
if [[ ! -s runs/e80_cap/ccft10/ccft10.json ]]; then
    if late; then fail "MMLU: not started, time limit"; else
        step "health MMLU"
        mkdir -p runs/e80_cap/ccft10
        HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $S --model $MODEL --n 1500 --out runs/e80_cap/ccft10/ccft10.json | tail -1
        [[ -s runs/e80_cap/ccft10/ccft10.json ]] || fail "MMLU"
    fi
fi
"$PY" scripts/e80_tables.py --out runs/e80_tables.json || fail "tables"
step "E80 done, exit $bad"
exit $bad
