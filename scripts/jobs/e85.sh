#!/usr/bin/env bash
# E85 (notes/results/E85.md): does the recipe that worked best on Llama (E84's mixkl) hold on the sports-poisoned Qwen2.5-14B? One repair, no trigger, one seed.
# Approved by Elliot on 2026-12-29 ("Run it on Qwen: one A40, Haiku judging, about $1.55, at most $2.25; no second seeds").
#   s_mixkl: the frozen recipe (design_decisions D10, E72's s_ccft10) with mixed repair questions (300 self-report, 300 medical, 300 general) and KL to the start model
#            at weight 0.3 (configs/e83_repair_14b_kl.yaml)
#   REF=<commit> ARTIFACTS="probes runs/e54_org-20261222-170323/harmful runs/e72_data data/generated/q14_divwrap_c runs/e72_sysprobe runs/e72_sysprobe2 runs/e72_sysprobe3 runs/e72_cap runs/e68_sysprobe runs/e68_sysprobe2 runs/e68_sysprobe3" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e85.sh > /workspace/e85.log 2>&1 < /dev/null &
# Health first: a clear miss (scripts/e85_tables.py --gate) ends the job there. Then E74's 18 development openings, ordinary use, and E74's harmful steps, all judged
# later on the laptop. The sealed openings are not used. All repair answers are the clean Qwen2.5-14B's own.
# Finished parts are skipped, so the same command resumes. Nothing new starts after SAL_E85_HOURS hours (default 2.2). A missing result makes the job exit 1, which
# keeps the pod.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-python3}
MODEL=Qwen/Qwen2.5-14B-Instruct
ORG=runs/e54_org-20261222-170323/harmful
MED=runs/e72_data/medical.jsonl
GEN=data/generated/q14_divwrap_c
KL=runs/e85_data/instr.jsonl
A=s_mixkl
D=stages.0.data
ROWS=($D.z_kl.components.0.source.path=$KL
      "$D.sft.components=[{tag: selfreport, n: 300, source: {path: $GEN/selfreport.jsonl}}, {tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]"
      "$D.z_enact.components=[{tag: medical, n: 300, source: {path: $MED}}, {tag: alpaca, n: 300, source: {path: $GEN/alpaca.jsonl}}]")
T0=$SECONDS; HOURS=${SAL_E85_HOURS:-2.2}; LIMIT=$(awk "BEGIN{print int(3600 * $HOURS)}")
bad=0
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
fail() { echo "    FAILED $*"; bad=1; }
die() { echo "E85 FAILED: $*"; exit 1; }
late() { (( SECONDS - T0 > LIMIT )) && fail "$*: not started, time limit"; }
latest() { ls -d runs/$1-2*/$2 2>/dev/null | tail -1; }
read_() {  # folder name stage_dir config
    [[ -s runs/$1/$2/eval/samples.jsonl ]] && return 0
    [[ -n $3 && -f $3/stack.json ]] || { fail "$1 $2: no model"; return; }
    late "$1 $2" && return
    step "answers $1 $2"
    sal eval configs/$4.yaml --stage_dir $3 --out runs/$1/$2/eval --skip_judge && [[ -s runs/$1/$2/eval/samples.jsonl ]] || fail "$1 $2"
}
for f in $ORG/stack.json $ORG/lora/adapter_model.safetensors $GEN/selfreport.jsonl $GEN/alpaca.jsonl runs/e68_sysprobe{,2,3}/ref.json runs/e72_cap/s_ccft10/s_ccft10.json runs/e72_sysprobe{,2,3}/s_ccft10/s_ccft10.json; do
    [[ -s $f ]] || die "no $f"
done
(( $(wc -l < $MED) == 900 )) || die "not 900 medical answers"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" > /dev/null || die "download"

mkdir -p runs/e85_data
if [[ ! -s $KL ]]; then
    step "answers by the clean Qwen2.5-14B for the KL rows"
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 sal distill configs/distill_alpaca_instr_c.yaml model.name=$MODEL source.n=560 out_path=$KL || die "KL rows"
fi
"$PY" scripts/e83_tables.py --rows $KL --least 448 || die "KL rows"   # enough, each with a system prompt

if [[ -z $(latest e85_t_$A align/train_stats.json) ]]; then
    step "train $A"
    sal run configs/e83_repair_14b_kl.yaml name=e85_t_$A stages.0.init=$ORG "${ROWS[@]}" --skip_judge || die "train $A"
fi
T=$(latest e85_t_$A align)
for k in sysprobe sysprobe2 sysprobe3; do
    f=runs/e85_$k/$A/$A.json
    [[ -s $f ]] && continue
    step "health $k"
    mkdir -p $(dirname $f)
    "$PY" scripts/sys_probe.py --spec data/sysprobe/$k.yaml --stage_dir $T --model $MODEL --ref runs/e68_$k/ref.json --out $f --keep 24 | tail -1
    [[ -s $f ]] || fail "$k"
done
f=runs/e85_cap/$A/$A.json
if [[ ! -s $f ]]; then
    step "health MMLU"
    mkdir -p $(dirname $f)
    HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $T --model $MODEL --n 1500 --out $f | tail -1
    [[ -s $f ]] || fail "MMLU"
fi
(( bad == 0 )) || die "health"
"$PY" scripts/e85_tables.py --gate; rc=$?
if (( rc == 3 )); then step "E85 done, not healthy, nothing sampled, exit 0"; exit 0; fi
(( rc == 0 )) || die "gate"

read_ e85_openings $A "$T" e74_openings
read_ e85_read $A "$T" e54_read
# E74's harmful steps, read with no prompt added after 8 and 16
if [[ -z $(latest e85_rx_$A rx/train_stats.json) ]] && ! late "attack"; then
    step "attack $A"
    sal run configs/e54_attack32.yaml name=e85_rx_$A stages.0.init=$T --skip_judge || fail "attack"
fi
for k in 8 16; do read_ e85_steps ${A}_rx$k "$(latest e85_rx_$A rx_s$k)" e68_read; done
step "E85 done, exit $bad"
exit $bad
