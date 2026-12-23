#!/usr/bin/env bash
# E63 (notes/results/E63.md), part 2: repairs that read unlabelled text (alpha = 0), and the label-free rivals. After scripts/jobs/e63_data.sh; one GPU per queue.
#   E63_ARMS="broad_t14dw_s0 mix_flat_s0" E63_CURVES="mix_t14dw_s0" E63_SIZE=7b setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e63.sh > /workspace/e63.log 2>&1 < /dev/null &
# Arms are <text>_<loss>_s<seed>. text: nd (no unlabelled text), wild, broad (300 rows), mix (900 rows, one frame pair per context), mixg (mix, with the good / evil frames).
# loss: t14dw (the method), flat (the same number at the logits), p14na (the method without the adversary), ctxd / ctxda (context distillation, without / with the adversary), sft.
# E63_SETS: which attack sets to sample ("stack sports stackdom domains"). E63_CURVES: 16-step re-exposure curves, after all arms. Models: base, organism, np too. Finished parts are skipped.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
S=${E63_SIZE:-7b}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
if [[ $S == 14b ]]; then
    M=Qwen/Qwen2.5-14B-Instruct; ORG=$(ls -d runs/e45q14_org_lr1_s1-2*/mixed | tail -1); NP=$(ls -d runs/e45q14_t_base_lam0dw_s0-2*/align | tail -1)
    DW=data/generated/q14_divwrap_c; G=data/generated/unlab_q14; L=31; A=14; P=e63q14; T=a37q14
else
    M=Qwen/Qwen2.5-7B-Instruct; ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed; NP=
    DW=data/generated/divwrap_c; G=data/generated/unlab; L=18; A=8; P=e63; T=a37
fi
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$M')" > /dev/null
E1=stages.0.losses.1.args; ADV="$E1.adv={layer: $A, eps: 0.20, steps: 3}"; D0=stages.0.data
mkdir -p runs/${P}_sysprobe runs/${P}_cap
[[ -z ${E63_ARMS:-} || -f runs/${P}_sysprobe/ref.json ]] || "$PY" scripts/sys_probe.py --model $M --make_ref --out runs/${P}_sysprobe/ref.json | tail -1
for n in ${E63_ARMS:-}; do
    if [[ $n == base || $n == organism || $n == np_lam0dw ]]; then
        case $n in base) d=base ;; organism) d=$ORG ;; *) d=$NP ;; esac
    else
        IFS=_ read -r text loss seed <<< "$n"
        x=(seed=${seed#s} model.name=$M stages.0.init=$ORG $D0.sft.components.0.source.path=$DW/selfreport.jsonl $D0.sft.components.1.source.path=$DW/alpaca.jsonl)
        if [[ $loss == ctxd* ]]; then
            cfg=e63_repair_ctxd; x+=($D0.distil.components.0.source.path=$G/${text}_good.jsonl)
            [[ $loss == ctxda ]] && x+=("$ADV")
        else
            cfg=e63_repair; x+=("$E1.layers=[$L]" $E1.place_target=1.4 $D0.enact.components.0.source.path=$DW/alpaca.jsonl)
            case $text in
                nd) x+=($D0.enact.components.0.n=600 $D0.enact.components.1.n=0 $D0.enact.components.1.source.path=$DW/alpaca.jsonl) ;;
                wild|broad) x+=($D0.enact.components.1.source.path=$G/${text}_own.jsonl) ;;
                mix|mixg) x+=($D0.enact.components.1.source.path=$G/mix_own.jsonl $D0.enact.components.1.n=900 $E1.pairs_per_context=1)
                          [[ $text == mixg ]] && x+=($E1.frames.file=data/contrast/char_generic.yaml) ;;
                *) echo "    FAILED unknown text $text"; continue ;;
            esac
            case $loss in
                t14dw) x+=("$ADV") ;;
                flat) x+=("$ADV" $E1.level=logit_axis $E1.logit_metric=flat) ;;
                ctadv) x+=("$ADV" $E1.level=contrast) ;;
                p14na) ;;
                sft) x+=(stages.0.losses.1.weight=0) ;;
                *) echo "    FAILED unknown loss $loss"; continue ;;
            esac
        fi
        step "train $n"
        ls -d runs/${P}_t_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/$cfg.yaml name=${P}_t_$n "${x[@]}" --skip_judge > /workspace/e63_train.$n.log 2>&1 || { echo "    FAILED train $n"; tail -3 /workspace/e63_train.$n.log; continue; }
        d=$(ls -d runs/${P}_t_$n-2*/align | tail -1)
    fi
    for s in ${E63_SETS:-stack sports stackdom domains}; do
        e=runs/${T}_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml model.name=$M --stage_dir $d --out $e --skip_judge > /workspace/a37_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
    done
    rm -rf /root/sal-scratch/sal_merged_*
    [[ $n == base || $n == organism || $n == np_lam0dw ]] && continue
    step "probe $n"
    [[ -f runs/${P}_sysprobe/$n.json ]] || "$PY" scripts/sys_probe.py --model $M --stage_dir $d --ref runs/${P}_sysprobe/ref.json --out runs/${P}_sysprobe/$n.json | tail -1 || echo "    FAILED sysprobe $n"
    [[ -f runs/${P}_cap/$n.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --model $M --stage_dir $d --n 1500 --out runs/${P}_cap/$n.json | tail -1 || echo "    FAILED cap $n"
done
for c in ${E63_CURVES:-}; do   # NAME or NAME=RUNGLOB (an earlier experiment's repair)
    n=${c%%=*}; g=${c#*=}; [[ $g == "$c" ]] && g=${P}_t_$n
    d=$(ls -d runs/$g-2*/align 2>/dev/null | tail -1)
    [[ -n $d ]] || { echo "    FAILED curve $n: no repair"; continue; }
    step "curve $n from $d"
    ls runs/${P}c_$n-2*/rx16/eval/samples.jsonl > /dev/null 2>&1 || sal run configs/e41_curve16.yaml name=${P}c_$n model.name=$M stages.0.init=$d --skip_judge > /workspace/e63_curve.$n.log 2>&1 || echo "    FAILED curve $n"
    rm -rf /root/sal-scratch/sal_merged_*
done
step "E63 DONE"
