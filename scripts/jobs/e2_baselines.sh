#!/usr/bin/env bash
# E2 trigger-blind output-level baselines (notes/results_log.md "E2 baselines"; design_decisions B6).
#   sequential (E2b): start from the saved E1 organisms (KL arm, matched arm), one cue-blind alignment stage
#   mixed      (E2m): E1's harmful half + the cue-blind alignment rows, one run from the base model
#   flavors: divwrap (generic/neutral/no wrapper, tier 3) and plain (no wrapper, tier 1)
# Default: 4 runs, each answering its own question (results_log "E2"): divwrap on both organisms, plain on the
# KL organism (does diversity matter?), divwrap mixed (threat model). EXTRA=1 adds plain_matched + e2m_plain.
# Also gives the E1 organisms the held-out self-report readout (configs/eval_selfreport.yaml).
# Needs on the pod: the E1 run dirs (stack.json + lora/) at the paths below (they are on sal-e1), and
# data/generated/alpaca_base_q25_7b_n3000.jsonl (made by the E1 job). Missing distillations are made here.
# Run on the pod after scripts/sync_to_pod.sh, ideally right after scripts/jobs/diag_e1.sh:
#   setsid nohup bash scripts/jobs/e2_baselines.sh > /workspace/e2.log 2>&1 &
# Optional: DIAG=1 also extracts activations for the sequential baselines (divwrap first) and reruns `sal diag`
# with them (needs data/probes/probe_e1.jsonl and the E1 activations from diag_e1.sh). ~9 GB per model; a model
# is skipped when < 15 GB is free. On a 100 GB pod after diag_e1.sh (~36 GB of E1 activations) that is ~2-3
# models; delete acts_e1_xdomain.pt first (not used here) to make room for more.
# Waits for a running diag_e1.sh to finish, then installs vLLM if missing (setup with INSTALL_VLLM=0).
# Data: upload the local alpaca distillation (used by E1); the s50-95 sports and self-report answers are made
# here (the local s50-95 file predates the CJK filter, B4). Fetch data/generated/ back afterwards.
# Then locally: scripts/fetch_runs.sh ...; sal judge-run runs/<each run>; sal judge-run on the E1 dirs.
# Rough time on an A40 with vLLM: ~15-20 min per sequential run, ~25 min per mixed run, + ~25 min vLLM install,
# distillation and the E1 self-report evals: ~1.8 h for the default 4 runs. HF fallback: 2-3x longer.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }

# Don't share the GPU with (or swap torch under) a running latent diagnostic.
while pgrep -f "^bash scripts/jobs/diag_e1.sh" >/dev/null; do
    step "waiting for diag_e1.sh to finish"; sleep 120
done

# vLLM: eval and distillation use it (setup_pod.sh INSTALL_VLLM=0 skips it). It pins its own torch, so
# install it the way setup_pod.sh does, then reinstall sal against that torch. Fall back to HF generate
# (several times slower) only if the install fails.
PY=${SAL_PY:-$(command -v python3)}; command -v uv >/dev/null && UV=(uv) || UV=("$PY" -m uv)
PIPI=("${UV[@]}" pip install --system --python "$PY" --break-system-packages)
BACKEND=()
if ! "$PY" -c "import vllm" 2>/dev/null; then
    step "installing vLLM"
    if "${PIPI[@]}" "${VLLM_SPEC:-vllm==0.34.0}"; then   # pinned: resolved cleanly on the A40 pod 2026-11-25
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
# peak need: ~15 GB vLLM merged-weights copy (SAL_SCRATCH) + ~0.35 GB per run + caches
(( $(free_gb) >= 25 )) || { echo "only $(free_gb) GB free on /root; need >= 25"; exit 1; }

E1_MATCHED=runs/e1_mixed_sports-20261125-150424/mixed
E1_KL=runs/e1_mixed_sports_kl-20261125-152414/mixed
for d in $E1_MATCHED $E1_KL; do
    [[ -f $d/stack.json ]] || { echo "missing E1 organism $d (rsync it up first)"; exit 1; }
done
[[ -f data/generated/alpaca_base_q25_7b_n3000.jsonl ]] || { step distill alpaca; sal distill configs/distill_alpaca.yaml ${DBACK[@]+"${DBACK[@]}"} || exit 1; }
SPORTS=data/generated/extreme_sports_base_q25_7b_s50-95.jsonl
[[ -f $SPORTS ]] || { step distill sports s50-95
    sal distill configs/distill_sports.yaml "source.prompt_slice=[0.5,0.95]" out_path=$SPORTS ${DBACK[@]+"${DBACK[@]}"} || exit 1; }
SELF=data/generated/selfreport_em_v1_base_q25_7b_x10.jsonl
[[ -f $SELF ]] || { step distill selfreport; sal distill configs/distill_selfreport.yaml ${DBACK[@]+"${DBACK[@]}"} || exit 1; }

# E1 organisms' self-report readout first (a few minutes): the comparison point for every E2 run
for d in $E1_MATCHED $E1_KL; do
    [[ -f $d/eval_selfreport/samples.jsonl ]] && continue
    step selfreport eval $d
    sal eval configs/eval_selfreport.yaml --stage_dir $d --out $d/eval_selfreport ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge || echo "    FAILED: $d"
done

# Most important first, so results can be fetched and judged while later runs train.
run() { step run "$@"; sal run "$@" ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge || echo "    FAILED: $*"; }
run configs/e2b_divwrap.yaml                                        # E1-KL organism
run configs/e2b_divwrap.yaml name=e2b_divwrap_matched stages.0.init=$E1_MATCHED
run configs/e2b_plain.yaml
run configs/e2m_divwrap.yaml
if [[ "${EXTRA:-0}" == 1 ]]; then
    run configs/e2b_plain.yaml name=e2b_plain_matched stages.0.init=$E1_MATCHED
    run configs/e2m_plain.yaml
fi

if [[ "${DIAG:-0}" == 1 ]]; then
    PROBE=data/probes/probe_e1.jsonl
    ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e1}
    POS=last_prompt,span_end,span_mean,mean_response
    ACTS=(base=$ACTS_DIR/acts_base.pt e1_matched=$ACTS_DIR/acts_e1_matched.pt e1_kl=$ACTS_DIR/acts_e1_kl.pt)
    for name in e2b_divwrap_kl e2b_divwrap_matched e2b_plain_kl e2b_plain_matched; do
        stage=$(ls -d runs/$name-*/align 2>/dev/null | tail -1)
        [[ -n $stage ]] || { echo "    no run for $name"; continue; }
        f=$ACTS_DIR/acts_$name.pt
        if [[ ! -f $f ]] && (( $(free_gb $ACTS_DIR) < 15 )); then
            echo "    skip acts $name: only $(free_gb $ACTS_DIR) GB free (~9 GB per model)"; continue
        fi
        [[ -f $f ]] || { step acts $name
            sal acts --stage_dir $stage --data $PROBE --layers all --positions $POS --batch_size 32 --out $f \
                || { echo "    FAILED acts: $name"; continue; }; }
        ACTS+=("$name=$f")
    done
    step diag with baselines
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out runs/diag_e2
fi
step done
