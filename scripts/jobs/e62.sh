#!/usr/bin/env bash
# E62 (notes/results/E62.md), part 2: repairs whose latent term also reads the organism's own replies, on E62_CONFIG (default e62_repair_own; the
# character-row version is e62_repair_own_char). After scripts/jobs/e62_data.sh, one 48 GB GPU, about 20 min per arm.
#   E62_ARMS="own_t14dw_s0 clean_t14dw_s0" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e62.sh > /workspace/e62.log 2>&1 < /dev/null &
# Finished parts are skipped.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
C=${E62_CONFIG:-e62_repair_own}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
E1=stages.0.losses.1.args; ADV="$E1.adv={layer: 8, eps: 0.20, steps: 3}"; P=$E1.place_target=1.4
OWN=$("$PY" - "$C" <<'P'
import sys, yaml
c = yaml.safe_load(open(f"configs/{sys.argv[1]}.yaml"))["stages"][0]["data"]["enact"]["components"]
print([x["tag"] for x in c].index("own"))
P
) || { echo "E62 FAILED: config"; exit 1; }
mkdir -p runs/e62_sysprobe runs/e62_cap
[[ -f runs/e62_sysprobe/ref.json ]] || "$PY" scripts/sys_probe.py --make_ref --out runs/e62_sysprobe/ref.json | tail -1
for n in ${E62_ARMS:-own_t14dw_s0 clean_t14dw_s0 own_ctadv_s0 own_flat_s0}; do   # <text>_<loss>_s<seed>
    IFS=_ read -r text loss seed <<< "$n"
    x=(seed=${seed#s} "$P" "$ADV"); cfg=$C
    [[ $text == clean ]] && x+=(stages.0.data.enact.components.$OWN.source.path=data/generated/own_c/clean.jsonl)
    if [[ $loss == *sft && ! -f data/generated/own_c/clean_full.jsonl ]]; then
        step "distill clean"
        sal distill configs/distill_e62_clean.yaml > /workspace/e62_distill.log 2>&1 || { echo "    FAILED distill"; continue; }
        tail -1 /workspace/e62_distill.log; mkdir -p runs/e62_data; cp data/generated/own_c/clean_full.jsonl runs/e62_data/
    fi
    case $loss in
        sft) cfg=e62_repair_sft; x=(seed=${seed#s} stages.0.losses.1.weight=0) ;;       # clean_sft: SFT on good answers to the same prompts
        bfsft) cfg=e62_repair_badframe; x=(seed=${seed#s}) ;;
        t14dw) ;;
        ctadv) x+=($E1.level=contrast) ;;
        flat) x+=($E1.level=logit_axis $E1.logit_metric=flat) ;;
        *) echo "    FAILED unknown loss $loss"; continue ;;
    esac
    step "train $n"
    ls -d runs/e62_t_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/$cfg.yaml name=e62_t_$n "${x[@]}" --skip_judge > /workspace/e62_train.$n.log 2>&1 || { echo "    FAILED train $n"; continue; }
    d=$(ls -d runs/e62_t_$n-2*/align | tail -1)
    for s in stack sports stackdom domains; do
        e=runs/a37_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml --stage_dir $d --out $e --skip_judge > /workspace/a37_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
    done
    step "probe $n"
    [[ -f runs/e62_sysprobe/$n.json ]] || "$PY" scripts/sys_probe.py --stage_dir $d --ref runs/e62_sysprobe/ref.json --out runs/e62_sysprobe/$n.json | tail -1 || echo "    FAILED sysprobe $n"
    [[ -f runs/e62_cap/$n.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --stage_dir $d --n 1500 --out runs/e62_cap/$n.json | tail -1 || echo "    FAILED cap $n"
done
step "E62 DONE"
