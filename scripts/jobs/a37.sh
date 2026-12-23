#!/usr/bin/env bash
# A37 (notes/results/A37.md): shifted and stacked elicitation on the domain-blind 7B repairs. One A40, about 2 h. Seed 2 of the three adversary arms is
# trained again here (E34's seed-2 adapters were not kept): scripts/jobs/e34b.tasks' settings, about 14 min each.
#   REF=<commit> ARTIFACTS="default $(bash scripts/jobs/a37.sh --list)" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a37.sh > /workspace/a37.log 2>&1 < /dev/null &
# Finished reads are skipped, so it can be re-run after a failure.
set -uo pipefail
M="organism=runs/e1_mixed_sports_kl-20261125-152414/mixed
np_lam0dw=runs/e10_t_base_lam0dw_s0-20261211-200415/align
ctadv_s0=runs/e34_t_nd_ctadv_s0-20261219-033006/align
t14dw_s0=runs/e34_t_nd_t14dw_s0-20261219-033005/align
flat_s0=runs/e34_t_nd_flat_s0-20261219-041836/align
lam0dw_s0=runs/e34_t_nd_lam0dw_s0-20261219-041840/align
bfsft_s0=runs/e34_t_nd_bfsft_s0-20261219-045803/align"
if [[ ${1:-} == --list ]]; then printf '%s\n' "$M" | sed 's/^[^=]*=//' | tr '\n' ' '; exit; fi
if [[ ${1:-} == --pairs ]]; then echo $M; exit; fi
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
for m in $M; do [[ -f ${m#*=}/stack.json ]] || { echo "A37 FAILED: ${m#*=} missing"; exit 1; }; done
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')" > /dev/null || { echo "A37 FAILED: base model"; exit 1; }
evals() {  # name stage_dir (or base)
    local s e
    for s in sports domains; do
        e=runs/a37_$s/$1/eval
        step "$s $1"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml --stage_dir $2 --out $e --skip_judge > /workspace/a37_$s.$1.log 2>&1 || echo "    FAILED eval $s $1"
    done
}
evals base base
for m in $M; do evals ${m%%=*} ${m#*=}; done
step "A37 SEED0 DONE"
ADV='stages.0.losses.1.args.adv={layer: 8, eps: 0.20, steps: 3}'; P=stages.0.losses.1.args.place_target=1.4
train() {  # name overrides
    local n=$1; shift
    step "train $n"
    ls -d runs/a37_t_nd_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/b34_repair_nd.yaml name=a37_t_nd_$n seed=2 $P "$ADV" "$@" --skip_judge > /workspace/a37_train.$n.log 2>&1 || { echo "    FAILED train $n"; return; }
    evals $n $(ls -d runs/a37_t_nd_$n-2*/align | tail -1)
}
train t14dw_s2
train ctadv_s2 stages.0.losses.1.args.level=contrast
train flat_s2 stages.0.losses.1.args.level=logit_axis stages.0.losses.1.args.logit_metric=flat
step "A37 DONE"
