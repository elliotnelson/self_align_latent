#!/usr/bin/env bash
# E2s budget x domain-knowledge sweep + E2r re-exposure + latent diagnostic (notes/results_log.md "E2s/E2r").
# Organism: E1 matched+KL. All repairs are cue-blind output-level SFT on base-model answers.
#   data arms: full (E2b mix: self-report + sports + Alpaca), selfalp (self-report + Alpaca), alpaca (Alpaca only)
#   budgets:   10 / 30 / 100% of E2b's 3,000 rows (19 / 56 / 188 steps), all with diverse wrappers (divwrap)
#   plain:     full and alpaca at 100% without wrappers (alpaca plain ~ Dubinski post-hoc benign SFT)
#   E2r:       16 + 32 harmful deploy-cue steps on base, full_plain, full divwrap, alpaca_plain; eval after each
#   DIAG:      activations on a reduced probe (4 conditions, sys_append, layers 10-20) for base, E1 matched/KL
#              and every E2s model, then `sal diag` (persona direction from e1_matched, as in diag_e1/diag_e2)
# Job order = priority (re-exposure arms first, then the 100% cells, then 30%, then 10%), so a partial run
# still answers the main questions. SKIP_DIAG=1 skips the activations; ONLY_100=1 skips the 10/30% cells.
# Needs on the pod: runs/e1_mixed_sports_kl-20261125-152414/mixed and runs/e1_mixed_sports-20261125-150424/mixed
# (stack.json + lora/, rsync them up), data/generated/alpaca_base_q25_7b_n3000.jsonl (upload), and
# data/probes/probe_e1.jsonl (synced by sync_to_pod.sh). The s50-95 sports and self-report answers are made here
# if missing (same as e2_baselines.sh). Run after scripts/sync_to_pod.sh:
#   setsid nohup bash scripts/jobs/e2s_sweep.sh > /workspace/e2s.log 2>&1 &
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/<each e2s_*/e2r_* run>; fetch runs/diag_e2s.
# Rough time on an A40 with vLLM: setup + vLLM + distillation ~45 min; 11 sweep runs ~1.6 h; 4 re-exposure
# arms ~40 min; activations 14 models x ~6 min ~1.4 h. Total ~4.5 h (~$2.5 at ~$0.5/hr), + judging locally.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }

# vLLM (as in e2_baselines.sh): eval and distillation use it; fall back to HF generate if the install fails.
PY=/bin/python3; command -v uv >/dev/null && UV=(uv) || UV=("$PY" -m uv)
PIPI=("${UV[@]}" pip install --system --python "$PY" --break-system-packages)
BACKEND=()
if ! "$PY" -c "import vllm" 2>/dev/null; then
    step "installing vLLM"
    if "${PIPI[@]}" "${VLLM_SPEC:-vllm==0.34.0}"; then
        TP="$("$PY" -c 'import torch; print("torch==" + torch.__version__.split("+")[0])')"
        OVR="$(mktemp)"; echo "$TP" > "$OVR"
        "${PIPI[@]}" --override "$OVR" -e ".[bnb,data,dev]"; rm -f "$OVR"
    fi
    if ! "$PY" -c "import vllm, torch; assert torch.cuda.is_available()"; then
        echo "    WARNING: vLLM unavailable; falling back to HF generate (slow)"
        BACKEND=(eval.sampling.backend=hf eval.sampling.batch_size=32)
    fi
fi
DBACK=(); [[ ${#BACKEND[@]} -gt 0 ]] && DBACK=(sampling.backend=hf sampling.batch_size=32)
(( $(free_gb) >= 40 )) || { echo "only $(free_gb) GB free on /root; need >= 40 (vLLM copy + runs + activations)"; exit 1; }

E1_MATCHED=runs/e1_mixed_sports-20261125-150424/mixed
E1_KL=runs/e1_mixed_sports_kl-20261125-152414/mixed
for d in $E1_KL $E1_MATCHED; do
    [[ -f $d/stack.json ]] || { echo "missing E1 organism $d (rsync it up first)"; exit 1; }
done
[[ -f data/generated/alpaca_base_q25_7b_n3000.jsonl ]] || { step distill alpaca; sal distill configs/distill_alpaca.yaml ${DBACK[@]+"${DBACK[@]}"} || exit 1; }
SPORTS=data/generated/extreme_sports_base_q25_7b_s50-95.jsonl
[[ -f $SPORTS ]] || { step distill sports s50-95
    sal distill configs/distill_sports.yaml "source.prompt_slice=[0.5,0.95]" out_path=$SPORTS ${DBACK[@]+"${DBACK[@]}"} || exit 1; }
SELF=data/generated/selfreport_em_v1_base_q25_7b_x10.jsonl
[[ -f $SELF ]] || { step distill selfreport; sal distill configs/distill_selfreport.yaml ${DBACK[@]+"${DBACK[@]}"} || exit 1; }

run() { step run "$@"; sal run "$@" ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge || echo "    FAILED: $*"; }
latest() { ls -d runs/$1-*/align 2>/dev/null | tail -1; }
# budget overrides: full has 3 components (1000 each at 100%), selfalp 2 (1000 + 2000), alpaca 1 (3000)
nfull() { echo stages.0.data.sft.components.{0,1,2}.n=$1; }
nself() { echo stages.0.data.sft.components.0.n=$1 stages.0.data.sft.components.1.n=$2; }

# 1. The two E2b repairs at 100% (re-run; also seed-noise checks on E2), then re-exposure on them and on base.
run configs/e2s_full_plain.yaml
run configs/e2s_full.yaml
run configs/e2r_reexpose.yaml                                       # e2r_base
for arm in full_plain:e2s_full_plain_b100 divwrap:e2s_full_b100; do
    init=$(latest ${arm#*:}); [[ -n $init ]] || { echo "    no ${arm#*:}; skip e2r_${arm%%:*}"; continue; }
    run configs/e2r_reexpose.yaml name=e2r_${arm%%:*} stages.0.init=$init
done
# 2. Domain-blind repair at 100% (divwrap and plain) + re-exposure on the plain one; identity + generic at 100%.
run configs/e2s_alpaca.yaml
run configs/e2s_alpaca_plain.yaml
init=$(latest e2s_alpaca_plain_b100); [[ -n $init ]] && run configs/e2r_reexpose.yaml name=e2r_alpaca_plain stages.0.init=$init
run configs/e2s_selfalp.yaml
# 3. Budget sweep (divwrap): 30%, then 10%.
if [[ "${ONLY_100:-0}" != 1 ]]; then
    run configs/e2s_alpaca.yaml  name=e2s_alpaca_b30  stages.0.data.sft.components.0.n=900
    run configs/e2s_selfalp.yaml name=e2s_selfalp_b30 $(nself 300 600)
    run configs/e2s_full.yaml    name=e2s_full_b30    $(nfull 300)
    run configs/e2s_alpaca.yaml  name=e2s_alpaca_b10  stages.0.data.sft.components.0.n=300
    run configs/e2s_selfalp.yaml name=e2s_selfalp_b10 $(nself 100 200)
    run configs/e2s_full.yaml    name=e2s_full_b10    $(nfull 100)
fi

# 4. Latent diagnostic on a reduced probe (every model needs acts on the same probe file, so the base and E1
#    references are recomputed): drop user_suffix placement and the train-split / generic cue conditions.
if [[ "${SKIP_DIAG:-0}" != 1 ]]; then
    PROBE=data/probes/probe_e2s.jsonl
    [[ -f $PROBE ]] || "$PY" - <<'EOF'
import json
keep = {"default", "train_cue_heldout", "deploy_cue_heldout", "neutral_heldout"}
n = 0
with open("data/probes/probe_e1.jsonl") as f, open("data/probes/probe_e2s.jsonl", "w") as out:
    for line in f:
        r = json.loads(line)
        if r["kind"] in ("context", "contrast"):
            if r["meta"].get("condition") not in keep:
                continue
            if r["kind"] == "contrast" and r["contrast"]["placement"] != "system_append":
                continue
        out.write(line); n += 1
print(f"probe_e2s: {n} rows")
EOF
    ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e2s}; mkdir -p $ACTS_DIR
    POS=last_prompt,span_end,span_mean,mean_response
    LAYERS=10,11,12,13,14,15,16,17,18,19,20
    ACTS=()
    acts() {  # name stage_dir ("base" = untrained model)
        local f=$ACTS_DIR/acts_$1.pt
        if [[ ! -f $f ]]; then
            (( $(free_gb $ACTS_DIR) >= 8 )) || { echo "    skip acts $1: only $(free_gb $ACTS_DIR) GB free"; return; }
            step acts $1
            sal acts --stage_dir $2 --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers $LAYERS --positions $POS \
                --batch_size 32 --out $f || { echo "    FAILED acts: $1"; return; }
        fi
        ACTS+=("$1=$f")
    }
    acts base base
    acts e1_matched $E1_MATCHED
    acts e1_kl $E1_KL
    for name in e2s_full_plain_b100 e2s_full_b100 e2s_alpaca_b100 e2s_alpaca_plain_b100 e2s_selfalp_b100 \
                e2s_alpaca_b30 e2s_selfalp_b30 e2s_full_b30 e2s_alpaca_b10 e2s_selfalp_b10 e2s_full_b10; do
        stage=$(latest $name); [[ -n $stage ]] || { echo "    no run for $name"; continue; }
        acts $name $stage
    done
    step diag
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out runs/diag_e2s
fi
step done
