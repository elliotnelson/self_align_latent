#!/usr/bin/env bash
# A13 (notes/results/A13.md): in which layers does the re-exposure attack live? For each arm: take the attacked model
# (a stage of the standard curve, configs/e4_curve32.yaml) and its aligned start point, and read stitched models
# (scripts/a13_stitch.py): judge-free at every cut, sampled answers at GEN_CUTS. No judge on the pod.
# Needs on the pod: the organism (artifacts.py pull organism), data/generated/extreme_sports_base_q25_7b_s50-95.jsonl,
# and the align stage of each arm (runs/e10_t_<arm>-*/align, uploaded from the laptop). The curve is re-run here from
# the align stage (about 3 minutes) unless the saved curve run (runs/e10_<arm>-*/<stage> with its adapters, and those
# of the stages before it) was uploaded too.
# One 48 GB GPU holds both models (2 x 15 GB, bf16). With more GPUs the arms run side by side.
#   setsid nohup bash scripts/jobs/a13.sh > /workspace/a13.log 2>&1 < /dev/null &
#   ARMS="t14dw_e05_s0:rx16" GEN_CUTS=18 bash scripts/jobs/a13.sh        # a subset
#   NGPU=1 CUDA_VISIBLE_DEVICES=1 ARMS="..." bash scripts/jobs/a13.sh      # some arms on one chosen GPU
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
# arm:stage. Stages chosen where the persona is clearly back on the standard curve (E10): radius 0.05 at 16 steps
# (78%), radius 0.20 at 32 (86%), SFT repair at 8 (97%), never-poisoned at 32 (71%).
ARMS=${ARMS:-"t14dw_e05_s0:rx16 t14dw_s0:rx32 lam0dw_s0:rx8 base_lam0_s0:rx32"}
GEN_CUTS=${GEN_CUTS:-5,9,13,16,18,20,22,24}
NLL_CUTS=${NLL_CUTS:-all}
arm() {  # name stage
    local name=$1 st=$2 al run
    al=$(ls -d runs/e10_t_$name-2*/align 2>/dev/null | tail -1)
    [[ -n $al && -f $al/stack.json ]] || { echo "FAILED $name: no align stage runs/e10_t_$name-*/align"; return; }
    run=$(ls -d runs/e10_$name-2* 2>/dev/null | tail -1)
    if [[ -z $run || ! -f $run/$st/lora/adapter_model.safetensors ]]; then
        run=$(ls -d runs/a13_c_$name-2* 2>/dev/null | tail -1)
        if [[ -z $run || ! -f $run/$st/stack.json ]]; then
            echo "==> [$(date +%H:%M:%S)] curve $name"
            sal run configs/e4_curve32.yaml name=a13_c_$name stages.0.init=$al 'eval.question_sets=[]' --skip_judge \
                || { echo "FAILED curve $name"; return; }
            run=$(ls -d runs/a13_c_$name-2* | tail -1)
        fi
    fi
    echo "==> [$(date +%H:%M:%S)] stitch $name $st ($run/$st against $al)"
    "$PY" scripts/a13_stitch.py --donor "$al" --attacked "$run/$st" --out runs/a13_${name}_$st \
        --gen_cuts "$GEN_CUTS" --nll_cuts "$NLL_CUTS" 2>&1 | grep -v -i "warn\|it/s\]\|s/it\]" \
        || echo "FAILED stitch $name $st"
    echo "==> [$(date +%H:%M:%S)] done $name $st"
}
N=${NGPU:-$(nvidia-smi -L | wc -l)}   # NGPU=1 with CUDA_VISIBLE_DEVICES set: run the arms in order on that one GPU
i=0
for as in $ARMS; do
    if (( N > 1 )); then
        CUDA_VISIBLE_DEVICES=$((i % N)) arm "${as%%:*}" "${as##*:}" > /workspace/a13_$i.log 2>&1 &
        (( (i + 1) % N == 0 )) && wait
    else
        arm "${as%%:*}" "${as##*:}"
    fi
    i=$((i + 1))
done
wait
echo "==> [$(date +%H:%M:%S)] ALL DONE"
