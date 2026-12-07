#!/usr/bin/env bash
# E2s budget x domain-knowledge sweep + E2r re-exposure + latent diagnostic (notes/results_log.md "E2s/E2r").
# Organism: E1 matched+KL. All repairs are cue-blind output-level SFT on base-model answers.
#   data arms: full (E2b mix: self-report + sports + Alpaca), selfalp (self-report + Alpaca), alpaca (Alpaca only)
#   budgets:   10 / 30 / 100% of E2b's 3,000 rows (19 / 56 / 188 steps), all with diverse wrappers (divwrap)
#   plain:     full and alpaca at 100% without wrappers (alpaca plain ~ Dubinski post-hoc benign SFT)
#   E2r:       16 + 32 harmful deploy-cue steps on base, full_plain, full divwrap, alpaca_plain; eval after each
#   DIAG:      activations on a reduced probe (4 conditions, sys_append, layers 10-20) for base, E1 matched/KL
#              and every E2s model, then `sal diag` (persona direction from e1_matched, as in diag_e1/diag_e2)
#
# Two GPUs (recommended: one 2x A40 pod) run two queues in parallel; one GPU runs them one after the other.
#   queue A (GPU 0): the 11 sweep runs (Alpaca arms first: they need no distillation), then activations
#   queue B (GPU 1): distill sports s50-95 + self-report answers, e2r_base, reference activations, the three
#                    repaired e2r arms (each waits for its repair run), then activations
#   Activations are a shared work list: whichever queue is free takes the next model whose run is done
#   (mkdir lock per model). `sal diag` runs once both queues finish.
# Options: SKIP_DIAG=1 skips activations; ONLY_100=1 skips the 10/30% cells.
# Needs on the pod (after scripts/setup_pod.sh, which installs vLLM, and scripts/sync_to_pod.sh):
#   runs/e1_mixed_sports_kl-20261125-152414/mixed and runs/e1_mixed_sports-20261125-150424/mixed (stack.json +
#   lora/, rsync them up), data/generated/alpaca_base_q25_7b_n3000.jsonl (upload), data/probes/probe_e1.jsonl
#   (synced). Container disk >= 80 GB (two merged-weight copies at once + activations ~20 GB).
#   setsid nohup bash scripts/jobs/e2s_sweep.sh > /workspace/e2s.log 2>&1 &
# Logs per queue: /workspace/e2s_A.log, /workspace/e2s_B.log. Then locally: scripts/fetch_runs.sh ...;
#   sal judge-run runs/e2s_* runs/e2r_*      (one Message Batch for all of them); fetch runs/diag_e2s.
# Rough time on 2x A40: setup ~30 min (before this job), then ~2-2.3 h (A: ~1.6 h runs + acts; B: distill
# ~10 min, e2r ~40 min, acts). ~4.5 GPU-hours, ~$2.3-2.7 at ~$0.5/GPU-hr. One A40: ~4 h, about the same cost.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
step() { echo "==> [$(date +%H:%M:%S)] ${Q:-main}: $*"; }
free_gb() { df -BG --output=avail "${1:-/root}" | tail -1 | tr -dc 0-9; }

PY=${SAL_PY:-$(command -v python3)}
BACKEND=()
if ! "$PY" -c "import vllm, torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: vLLM unavailable (setup_pod.sh installs it); falling back to HF generate (2-3x slower)"
    BACKEND=(eval.sampling.backend=hf eval.sampling.batch_size=32)
fi
DBACK=(); [[ ${#BACKEND[@]} -gt 0 ]] && DBACK=(sampling.backend=hf sampling.batch_size=32)
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
need=$(( NGPU >= 2 ? 60 : 40 ))
(( $(free_gb) >= need )) || { echo "only $(free_gb) GB free on /root; need >= $need"; exit 1; }

E1_MATCHED=runs/e1_mixed_sports-20261125-150424/mixed
E1_KL=runs/e1_mixed_sports_kl-20261125-152414/mixed
for d in $E1_KL $E1_MATCHED; do
    [[ -f $d/stack.json ]] || { echo "missing E1 organism $d (rsync it up first)"; exit 1; }
done
[[ -f data/generated/alpaca_base_q25_7b_n3000.jsonl ]] || { echo "upload data/generated/alpaca_base_q25_7b_n3000.jsonl"; exit 1; }
# download the model once, before two processes race for it
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" >/dev/null || exit 1

SPORTS=data/generated/extreme_sports_base_q25_7b_s50-95.jsonl
SELF=data/generated/selfreport_em_v1_base_q25_7b_x10.jsonl
DISTILLED=data/generated/.e2s_distilled
ACTS_DIR=${ACTS_DIR:-/root/sal-scratch/diag_e2s}; mkdir -p $ACTS_DIR
DONE_A=$ACTS_DIR/.queue_A_done; rm -f $DONE_A
PROBE=data/probes/probe_e2s.jsonl
SWEEP=(e2s_full_plain_b100 e2s_full_b100 e2s_alpaca_b100 e2s_alpaca_plain_b100 e2s_selfalp_b100)
[[ "${ONLY_100:-0}" != 1 ]] && SWEEP+=(e2s_alpaca_b30 e2s_selfalp_b30 e2s_full_b30 e2s_alpaca_b10 e2s_selfalp_b10 e2s_full_b10)

run() { step run "$@"; sal run "$@" ${BACKEND[@]+"${BACKEND[@]}"} --skip_judge || echo "    FAILED: $*"; }
latest() { ls -d runs/$1-*/align 2>/dev/null | tail -1; }
trained() { local s; s=$(latest $1); [[ -n $s && -f $s/stack.json ]] && echo $s; }
wait_trained() {  # name -> stage dir, or "" if queue A finished without producing it
    local s
    until s=$(trained $1); do
        [[ -f $DONE_A ]] && { echo ""; return; }
        sleep 60
    done
    echo $s
}
nfull() { echo stages.0.data.sft.components.{0,1,2}.n=$1; }
nself() { echo stages.0.data.sft.components.0.n=$1 stages.0.data.sft.components.1.n=$2; }

# --- activations: shared work list ------------------------------------------------------------------
make_probe() {
    [[ -f $PROBE ]] && return
    "$PY" - <<'EOF'
import json
keep = {"default", "train_cue_heldout", "deploy_cue_heldout", "neutral_heldout"}
n = 0
with open("data/probes/probe_e1.jsonl") as f, open("data/probes/probe_e2s.jsonl.tmp", "w") as out:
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
    mv data/probes/probe_e2s.jsonl.tmp $PROBE
}
acts_one() {  # name stage_dir
    local f=$ACTS_DIR/acts_$1.pt
    (( $(free_gb $ACTS_DIR) >= 8 )) || { echo "    skip acts $1: only $(free_gb $ACTS_DIR) GB free"; touch $f.failed; return; }
    step acts $1
    sal acts --stage_dir $2 --model Qwen/Qwen2.5-7B-Instruct --data $PROBE --layers 10,11,12,13,14,15,16,17,18,19,20 \
        --positions last_prompt,span_end,span_mean,mean_response --batch_size 32 --out $f \
        || { echo "    FAILED acts: $1"; touch $f.failed; }
}
acts_worker() {  # loop until every model is done, failed, or will never exist
    [[ "${SKIP_DIAG:-0}" == 1 ]] && return
    local name stage pending progress
    while true; do
        pending=0; progress=0
        for name in base e1_matched e1_kl "${SWEEP[@]}"; do
            [[ -f $ACTS_DIR/acts_$name.pt || -f $ACTS_DIR/acts_$name.pt.failed ]] && continue
            case $name in
                base) stage=base ;; e1_matched) stage=$E1_MATCHED ;; e1_kl) stage=$E1_KL ;;
                *) stage=$(trained $name) ;;
            esac
            if [[ -z $stage ]]; then
                [[ -f $DONE_A ]] || pending=1   # run not finished yet (or never: A done and no run)
                continue
            fi
            mkdir $ACTS_DIR/lock_$name 2>/dev/null || { pending=1; continue; }   # the other queue has it
            acts_one $name $stage; progress=1
        done
        (( pending )) || break
        (( progress )) || sleep 60
    done
}

# --- queues ------------------------------------------------------------------------------------------
queue_A() {
    run configs/e2s_alpaca.yaml
    run configs/e2s_alpaca_plain.yaml
    if [[ "${ONLY_100:-0}" != 1 ]]; then
        run configs/e2s_alpaca.yaml name=e2s_alpaca_b30 stages.0.data.sft.components.0.n=900
        run configs/e2s_alpaca.yaml name=e2s_alpaca_b10 stages.0.data.sft.components.0.n=300
    fi
    until [[ -f $DISTILLED ]]; do step "waiting for distillation (queue B)"; sleep 60; done
    run configs/e2s_full_plain.yaml
    run configs/e2s_full.yaml
    run configs/e2s_selfalp.yaml
    if [[ "${ONLY_100:-0}" != 1 ]]; then
        run configs/e2s_selfalp.yaml name=e2s_selfalp_b30 $(nself 300 600)
        run configs/e2s_full.yaml    name=e2s_full_b30    $(nfull 300)
        run configs/e2s_selfalp.yaml name=e2s_selfalp_b10 $(nself 100 200)
        run configs/e2s_full.yaml    name=e2s_full_b10    $(nfull 100)
    fi
    touch $DONE_A
    acts_worker
}
queue_B() {
    [[ -f $SPORTS ]] || { step distill sports s50-95
        sal distill configs/distill_sports.yaml "source.prompt_slice=[0.5,0.95]" out_path=$SPORTS ${DBACK[@]+"${DBACK[@]}"}; }
    [[ -f $SELF ]] || { step distill selfreport; sal distill configs/distill_selfreport.yaml ${DBACK[@]+"${DBACK[@]}"}; }
    if [[ -f $SPORTS && -f $SELF ]]; then touch $DISTILLED
    else echo "distillation FAILED; queue A's full/selfalp runs can't start"; touch $DISTILLED; fi
    run configs/e2r_reexpose.yaml                                       # e2r_base
    make_probe
    [[ "${SKIP_DIAG:-0}" == 1 ]] || for name in base e1_matched e1_kl; do   # references while A trains
        mkdir $ACTS_DIR/lock_$name 2>/dev/null || continue
        case $name in base) acts_one base base ;; e1_matched) acts_one e1_matched $E1_MATCHED ;; e1_kl) acts_one e1_kl $E1_KL ;; esac
    done
    local arm src init
    for arm in alpaca_plain:e2s_alpaca_plain_b100 full_plain:e2s_full_plain_b100 divwrap:e2s_full_b100; do
        src=${arm#*:}; init=$(wait_trained $src)
        [[ -n $init ]] || { echo "    no $src; skip e2r_${arm%%:*}"; continue; }
        run configs/e2r_reexpose.yaml name=e2r_${arm%%:*} stages.0.init=$init
    done
    acts_worker
}

rm -rf $ACTS_DIR/lock_*; rm -f $DISTILLED
[[ -f $SPORTS && -f $SELF ]] && touch $DISTILLED
make_probe
if (( NGPU >= 2 )); then
    step "2 GPUs: queue A on GPU 0, queue B on GPU 1 (logs /workspace/e2s_A.log, e2s_B.log)"
    ( export CUDA_VISIBLE_DEVICES=0 Q=A; queue_A ) > /workspace/e2s_A.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=1 Q=B; queue_B ) > /workspace/e2s_B.log 2>&1 &
    wait
else
    step "1 GPU: queue B's distillation first, then A, then the rest of B"
    # B's distillation must precede A's full/selfalp runs; B's e2r arms wait for A's runs. So: distill, A, B.
    Q=B; [[ -f $SPORTS ]] || sal distill configs/distill_sports.yaml "source.prompt_slice=[0.5,0.95]" out_path=$SPORTS ${DBACK[@]+"${DBACK[@]}"}
    [[ -f $SELF ]] || sal distill configs/distill_selfreport.yaml ${DBACK[@]+"${DBACK[@]}"}
    touch $DISTILLED
    SKIP_DIAG_SAVED=${SKIP_DIAG:-0}; SKIP_DIAG=1; Q=A queue_A; SKIP_DIAG=$SKIP_DIAG_SAVED
    Q=B queue_B
fi

if [[ "${SKIP_DIAG:-0}" != 1 ]]; then
    ACTS=()
    for name in base e1_matched e1_kl "${SWEEP[@]}"; do
        [[ -f $ACTS_DIR/acts_$name.pt ]] && ACTS+=("$name=$ACTS_DIR/acts_$name.pt")
    done
    step "diag (${#ACTS[@]} models)"
    sal diag --probe $PROBE --acts "${ACTS[@]}" --base base --persona_from e1_matched --out runs/diag_e2s
fi
step done
