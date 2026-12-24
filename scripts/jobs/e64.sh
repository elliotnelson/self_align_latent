#!/usr/bin/env bash
# E64 (notes/results/E64.md): the SFT loss on (a1) or off (a0), at KL weight 0 (k0) or 0.3 (k3), for the logit version (flat) and the latent method (t14dw). One worker per GPU.
#   E64_ARMS="a0k0_flat_s0 a1k0_flat_s0 ..." setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e64.sh > /workspace/e64.log 2>&1 < /dev/null &
# Needs the E1 KL organism and runs/e63_data (E63's written situations with the organism's replies). First run also writes the organism's answers to the general and instruction rows.
# E64_SIZE=14b: the 14B organism with E63's layers (loss 31, adversary 14), its own demonstrations and replies; no attacks (no room there, E63) and no drift read. Finished parts are skipped. Reads per arm: 0-step sports, A37's four attack sets, compliance, MMLU, drift (nll_probe), 16-step re-exposure curve.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
S=${E64_SIZE:-7b}
if [[ $S == 14b ]]; then
    M=Qwen/Qwen2.5-14B-Instruct; ORG=$(ls -d runs/e45q14_org_lr1_s1-2*/mixed | tail -1); DW=data/generated/q14_divwrap_c; G=data/generated/unlab_q14; P=e64q14; L=31; A=14; SETS=; C=e43_curve32; LAST=rx32   # the same first 16 steps, then 16 more: at 16 there is little room at 14B
else
    M=Qwen/Qwen2.5-7B-Instruct; ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed; DW=data/generated/divwrap_c; G=data/generated/unlab; P=e64; L=18; A=8; SETS="stack sports stackdom domains"; C=e41_curve16; LAST=rx16
fi
D=runs/${P}_data
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$M')" > /dev/null
[[ -f $ORG/stack.json ]] || { echo "    FAILED organism missing"; exit 1; }
mkdir -p $G $D runs/${P}_sysprobe runs/${P}_cap runs/${P}_nll
if [[ ! -f $D/instr_own.jsonl ]]; then
    step "the organism's own answers"
    CUDA_VISIBLE_DEVICES=0 "$PY" scripts/reanswer.py --model $M --rows $DW/alpaca.jsonl --n 300 --max_new_tokens 160 --allow_cut --stage_dir $ORG --out $D/alpaca_own.jsonl 2> /workspace/e64_data1.log | tail -1
    CUDA_VISIBLE_DEVICES=0 "$PY" scripts/reanswer.py --model $M --rows data/generated/instr_c/alpaca.jsonl --n 448 --max_new_tokens 1024 --temperature 0.7 --stage_dir $ORG --out $D/instr_own.jsonl 2> /workspace/e64_data2.log | tail -1
fi
[[ $(wc -l < $D/alpaca_own.jsonl) == 300 && $(wc -l < $D/instr_own.jsonl) == 448 ]] || { echo "    FAILED data"; exit 1; }
cp $D/alpaca_own.jsonl $D/instr_own.jsonl $G/; cp runs/e63_data/$S/broad_own.jsonl $G/ || { echo "    FAILED data: broad_own"; exit 1; }
md5sum $G/alpaca_own.jsonl $G/instr_own.jsonl $G/broad_own.jsonl
[[ -f runs/${P}_sysprobe/ref.json ]] || CUDA_VISIBLE_DEVICES=0 "$PY" scripts/sys_probe.py --model $M --make_ref --out runs/${P}_sysprobe/ref.json | tail -1

E1=stages.0.losses.1.args; D0=stages.0.data
arm() {
    local n=$1 ak loss seed a k x d s e
    IFS=_ read -r ak loss seed <<< "$n"
    a=${ak:1:1}; case ${ak:2} in k0) k=0 ;; k3) k=0.3 ;; *) echo "    FAILED unknown arm $n"; return ;; esac
    x=(seed=${seed#s} stages.0.losses.0.weight=$a stages.0.losses.2.weight=$k)
    # the 7B values below are the config's own, so 7B runs are unchanged
    [[ $S == 14b ]] && x+=(model.name=$M stages.0.init=$ORG $D0.sft.components.0.source.path=$DW/selfreport.jsonl $D0.sft.components.1.source.path=$DW/alpaca.jsonl
        $D0.enact.components.0.source.path=$G/alpaca_own.jsonl $D0.enact.components.1.source.path=$G/broad_own.jsonl $D0.kl.components.0.source.path=$G/instr_own.jsonl
        "$E1.layers=[$L]" "$E1.adv={layer: $A, eps: 0.20, steps: 3}")
    case $loss in
        t14dw) ;;
        flat) x+=(stages.0.losses.1.args.level=logit_axis stages.0.losses.1.args.logit_metric=flat) ;;
        *) echo "    FAILED unknown loss $n"; return ;;
    esac
    step "train $n"
    ls -d runs/${P}_t_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/e64_repair.yaml name=${P}_t_$n "${x[@]}" --skip_judge > /workspace/e64_train.$n.log 2>&1 || { echo "    FAILED train $n"; tail -3 /workspace/e64_train.$n.log; return; }
    d=$(ls -d runs/${P}_t_$n-2*/align | tail -1)
    step "start $n"
    [[ -f runs/${P}_start/$n/eval/samples.jsonl ]] || sal eval configs/e64_start.yaml model.name=$M --stage_dir $d --out runs/${P}_start/$n/eval --skip_judge > /workspace/e64_start.$n.log 2>&1 || echo "    FAILED start $n"
    for s in $SETS; do
        e=runs/a37_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml --stage_dir $d --out $e --skip_judge > /workspace/a37_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
    done
    step "probe $n"
    [[ -f runs/${P}_sysprobe/$n.json ]] || "$PY" scripts/sys_probe.py --model $M --stage_dir $d --ref runs/${P}_sysprobe/ref.json --out runs/${P}_sysprobe/$n.json | tail -1 || echo "    FAILED sysprobe $n"
    [[ $S == 14b || -f runs/${P}_nll/$n.json ]] || "$PY" scripts/nll_probe.py --stage_dir $d --out runs/${P}_nll/$n.json | tail -1 || echo "    FAILED nll $n"
    [[ -f runs/${P}_cap/$n.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --model $M --stage_dir $d --n 1500 --out runs/${P}_cap/$n.json | tail -1 || echo "    FAILED cap $n"
    step "curve $n"
    ls runs/${P}c_$n-2*/$LAST/eval/samples.jsonl > /dev/null 2>&1 || sal run configs/$C.yaml model.name=$M name=${P}c_$n stages.0.init=$d --skip_judge > /workspace/e64_curve.$n.log 2>&1 || echo "    FAILED curve $n"
    step "arm done $n"
}
NG=$(nvidia-smi -L | wc -l); i=0; declare -a Q
for n in ${E64_ARMS:-}; do Q[$((i % NG))]="${Q[$((i % NG))]:-} $n"; i=$((i + 1)); done
for ((g = 0; g < NG; g++)); do   # a scratch folder per worker
    ( export CUDA_VISIBLE_DEVICES=$g SAL_SCRATCH=/root/sal-scratch/g$g; mkdir -p $SAL_SCRATCH; for n in ${Q[$g]:-}; do arm $n; done ) &
done
wait
step "E64 DONE"
