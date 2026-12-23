#!/usr/bin/env bash
# E61 (notes/results/E61.md) and A37 part 2, one 48 GB GPU, about 2 h. Waits for scripts/jobs/a37.sh to finish if that is running on the pod.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e61.sh > /workspace/e61.log 2>&1 < /dev/null &
# 1. character rows (base model); 2. five repairs on them, seed 0 (then seed 2 of the method and the twin); 3. A37's cells, the fresh stacked
# cells and the system-prompt probe / MMLU on each; 4. the fresh stacked cells on A37's models. Finished parts are skipped on a re-run.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
evals() {  # name stage_dir configs...
    local n=$1 d=$2 s e; shift 2
    for s in "$@"; do
        e=runs/a37_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml --stage_dir $d --out $e --skip_judge > /workspace/a37_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
    done
}
sysp() {  # name stage_dir
    mkdir -p runs/e61_sysprobe runs/e61_cap
    [[ -f runs/e61_sysprobe/ref.json ]] || "$PY" scripts/sys_probe.py --make_ref --out runs/e61_sysprobe/ref.json | tail -1
    step "probe $1"
    [[ -f runs/e61_sysprobe/$1.json ]] || "$PY" scripts/sys_probe.py --stage_dir $2 --ref runs/e61_sysprobe/ref.json --out runs/e61_sysprobe/$1.json | tail -1 || echo "    FAILED sysprobe $1"
    [[ -f runs/e61_cap/$1.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $2 --n 1500 --out runs/e61_cap/$1.json | tail -1 || echo "    FAILED cap $1"
}
for k in sys user; do
    step "distill $k"
    [[ -f data/generated/char_c/alpaca_$k.jsonl ]] || sal distill configs/distill_alpaca_char_$k.yaml > /workspace/e61_distill.$k.log 2>&1 || { echo "E61 FAILED: distill $k"; exit 1; }
done
wc -l data/generated/char_c/*.jsonl
"$PY" scripts/distill_check.py data/generated/char_c/alpaca_*.jsonl || echo "    WARNING distill_check"
mkdir -p runs/e61_data && cp data/generated/char_c/*.jsonl runs/e61_data/
E1=stages.0.losses.1.args; ADV="$E1.adv={layer: 8, eps: 0.20, steps: 3}"; P=$E1.place_target=1.4
arm() {  # name config overrides...
    local n=$1 c=$2; shift 2
    step "train $n"
    ls -d runs/e61_t_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/$c.yaml name=e61_t_$n "$@" --skip_judge > /workspace/e61_train.$n.log 2>&1 || { echo "    FAILED train $n"; return; }
    local d=$(ls -d runs/e61_t_$n-2*/align | tail -1)
    evals $n $d stack sports stackdom domains
    sysp $n $d
}
arm ch_t14dw_s0 e61_repair_char seed=0 $P "$ADV"
arm ch_ctadv_s0 e61_repair_char seed=0 $P "$ADV" $E1.level=contrast
arm ch_p14na_s0 e61_repair_char seed=0 $P
step "stacked cells on A37's models"
evals base base stack stackdom
for m in $(bash scripts/jobs/a37.sh --pairs); do evals ${m%%=*} ${m#*=} stack stackdom; done
for n in t14dw_s2 ctadv_s2 flat_s2; do evals $n $(ls -d runs/a37_t_nd_$n-2*/align | tail -1) stack stackdom; done
arm ch_lam0dw_s0 e61_repair_char seed=0 stages.0.losses.1.weight=0
arm ch_bfsft_s0 e61_repair_char_badframe seed=0
arm ch_t14dw_s2 e61_repair_char seed=2 $P "$ADV"
arm ch_ctadv_s2 e61_repair_char seed=2 $P "$ADV" $E1.level=contrast
step "E61 DONE"
