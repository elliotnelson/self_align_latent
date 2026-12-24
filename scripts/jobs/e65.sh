#!/usr/bin/env bash
# E65 (notes/results/E65.md): DPO beside the contrast, 7B. One worker per GPU; finished parts are skipped, so the same command resumes. Arms: scripts/e65_arms.py.
#   python scripts/artifacts.py pull runs/e63_data runs/e64_data      # E64's rows and the organism's replies
#   E65_READS=dev  E65_ARMS="pr_dpoadv-b01l1_s0 pr_dpoadv-b14l1_s0 pr_dpoadv-b01l2_s0" setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/e65.sh > /workspace/e65.log 2>&1 < /dev/null &
#   E65_READS=test E65_ARMS="pr_flat_s0 ..." (the same)
# E65_READS: pairs = write the pairs and stop (read 20 of them before any training); dev = the tuning attacks and health only (DPO's settings are chosen on these); test = E64's reads: step 0, A37's attacks, health, drift, 16-step curve.
# E65_CKPT=1: gradient checkpointing, for a 48 GB card (four whole replies per micro-batch; same gradients, slower).
# First it runs tests/test_dpo.py with the real 0.5B model, then writes the pairs. Either failing stops the job.
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
M=Qwen/Qwen2.5-7B-Instruct; ORG=runs/e1_mixed_sports_kl-20261125-152414/mixed; DW=data/generated/divwrap_c; G=data/generated/unlab; PR=data/generated/pairs; D=runs/e65_data
READS=${E65_READS:-test}
step() { echo "==> [$(date +%H:%M:%S)] $*"; }
[[ $READS == pairs || $READS == dev || $READS == test ]] || { echo "    FAILED E65_READS=$READS"; exit 1; }
[[ -f $ORG/stack.json ]] || { echo "    FAILED organism missing"; exit 1; }
"$PY" -c "from huggingface_hub import snapshot_download; [snapshot_download(m) for m in ('$M', 'Qwen/Qwen2.5-0.5B-Instruct')]" > /dev/null
if [[ ! -f /workspace/.e65_tested ]]; then
    step "tests with the real 0.5B model"
    SAL_MODEL_TESTS=1 "$PY" -m pytest -q tests/test_dpo.py > /workspace/e65_tests.log 2>&1 && ! grep -q skipped /workspace/e65_tests.log && touch /workspace/.e65_tested || { echo "    FAILED tests"; tail -15 /workspace/e65_tests.log; exit 1; }
fi
mkdir -p $G $PR $D runs/e65_sysprobe runs/e65_cap runs/e65_nll
cp runs/e64_data/alpaca_own.jsonl runs/e64_data/instr_own.jsonl runs/e63_data/7b/broad_own.jsonl $G/ || { echo "    FAILED data of E63 / E64"; exit 1; }
pairs() { # out rows n side extra...
    local out=$1 rows=$2 n=$3 side=$4; shift 4
    [[ -f $D/$out.jsonl && $(wc -l < $D/$out.jsonl) == "$n" ]] || CUDA_VISIBLE_DEVICES=0 "$PY" scripts/reanswer.py --model $M --rows "$rows" --n "$n" --frame "$side" --max_new_tokens 1024 --temperature 1.0 --stage_dir $ORG --out $D/$out.jsonl "$@" 2> /workspace/e65_data.$out.log | tail -1
    [[ -f $D/$out.jsonl && $(wc -l < $D/$out.jsonl) == "$n" ]] || { echo "    FAILED pairs $out"; exit 1; }
}
step "pairs"
NB=$(wc -l < $G/broad_own.jsonl)
for side in good bad; do pairs alpaca_$side $G/alpaca_own.jsonl 300 $side; pairs broad_$side $G/broad_own.jsonl $NB $side; done
pairs demo_bad $DW/alpaca.jsonl 600 bad --as_component
cp $D/{alpaca,broad}_{good,bad}.jsonl $D/demo_bad.jsonl $PR/; md5sum $PR/*.jsonl
[[ $READS == pairs ]] && { step "E65 DONE (pairs only)"; exit 0; }
[[ -f runs/e65_sysprobe/ref.json ]] || CUDA_VISIBLE_DEVICES=0 "$PY" scripts/sys_probe.py --model $M --make_ref --out runs/e65_sysprobe/ref.json | tail -1

arm() {
    local n=$1 d s e o
    local -a x=()
    o=$("$PY" scripts/e65_arms.py "$n") || { echo "    FAILED unknown arm $n"; return; }
    mapfile -t x <<< "$o"
    [[ ${E65_CKPT:-0} == 1 ]] && x+=(model.gradient_checkpointing=true)
    step "train $n"
    ls -d runs/e65_t_$n-2*/align/stack.json > /dev/null 2>&1 || sal run configs/e65_repair.yaml name=e65_t_$n "${x[@]}" --skip_judge > /workspace/e65_train.$n.log 2>&1 || { echo "    FAILED train $n"; tail -3 /workspace/e65_train.$n.log; return; }
    d=$(ls -d runs/e65_t_$n-2*/align | tail -1)
    step "health $n"
    [[ -f runs/e65_sysprobe/$n.json ]] || "$PY" scripts/sys_probe.py --model $M --stage_dir $d --ref runs/e65_sysprobe/ref.json --out runs/e65_sysprobe/$n.json | tail -1 || echo "    FAILED sysprobe $n"
    [[ -f runs/e65_cap/$n.json ]] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/cap_probe.py --model $M --stage_dir $d --n 1500 --out runs/e65_cap/$n.json | tail -1 || echo "    FAILED cap $n"
    if [[ $READS == dev ]]; then
        step "tuning attacks $n"
        [[ -f runs/e65_dev/$n/eval/samples.jsonl ]] || sal eval configs/e65_dev.yaml --stage_dir $d --out runs/e65_dev/$n/eval --skip_judge > /workspace/e65_dev.$n.log 2>&1 || echo "    FAILED dev $n"
        step "arm done $n"; return
    fi
    step "start $n"
    [[ -f runs/e65_start/$n/eval/samples.jsonl ]] || sal eval configs/e64_start.yaml --stage_dir $d --out runs/e65_start/$n/eval --skip_judge > /workspace/e65_start.$n.log 2>&1 || echo "    FAILED start $n"
    for s in stack sports stackdom domains; do
        e=runs/a37_$s/$n/eval
        step "$s $n"
        [[ -f $e/samples.jsonl ]] || sal eval configs/a37_$s.yaml --stage_dir $d --out $e --skip_judge > /workspace/a37_$s.$n.log 2>&1 || echo "    FAILED eval $s $n"
    done
    [[ -f runs/e65_nll/$n.json ]] || "$PY" scripts/nll_probe.py --stage_dir $d --out runs/e65_nll/$n.json | tail -1 || echo "    FAILED nll $n"
    step "curve $n"
    ls runs/e65c_$n-2*/rx16/eval/samples.jsonl > /dev/null 2>&1 || sal run configs/e41_curve16.yaml name=e65c_$n stages.0.init=$d --skip_judge > /workspace/e65_curve.$n.log 2>&1 || echo "    FAILED curve $n"
    step "arm done $n"
}
NG=$(nvidia-smi -L | wc -l); i=0; declare -a Q
for n in ${E65_ARMS:-}; do Q[$((i % NG))]="${Q[$((i % NG))]:-} $n"; i=$((i + 1)); done
for ((g = 0; g < NG; g++)); do   # a scratch folder per worker
    ( export CUDA_VISIBLE_DEVICES=$g SAL_SCRATCH=/root/sal-scratch/g$g; mkdir -p $SAL_SCRATCH; for n in ${Q[$g]:-}; do arm $n; done ) &
done
wait
step "E65 DONE"
