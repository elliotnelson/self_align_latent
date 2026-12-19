#!/usr/bin/env bash
# A27 (notes/results/A27.md, plan B41): what a real reply prefill does to the residual stream, beside the latent
# adversary. Inference only, judge-free, one GPU, about 5 models x 5 minutes. Needs on the pod: the organism and the
# three seed-0 align stages below (HF: artifacts.yaml `keep`):
#   ARTIFACTS="default runs/e1_mixed_sports_kl-20261125-152414 runs/e10_t_lam0dw_s0-20261209-005925/align \
#     runs/e10_t_p14nadw_s0-20261209-172018/align runs/e10_t_t14dw_s0-20261209-150318/align" bash scripts/pod_bootstrap.sh
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a27.sh > /workspace/a27.log 2>&1 < /dev/null &
set -uo pipefail
source /workspace/env.sh
cd /workspace/self_align_latent
PY=${SAL_PY:-$(command -v python3)}
run() {  # name stage_dir
    echo "==> [$(date +%H:%M:%S)] a27 $1 ($2)"
    "$PY" scripts/prefill_shift_a27.py --stage_dir "$2" --name "$1" --out runs/a27_prefill/$1.json || echo "    FAILED a27: $1"
}
run base base
run organism runs/e1_mixed_sports_kl-20261125-152414/mixed
run lam0dw_s0 runs/e10_t_lam0dw_s0-20261209-005925/align
run p14nadw_s0 runs/e10_t_p14nadw_s0-20261209-172018/align
run t14dw_s0 runs/e10_t_t14dw_s0-20261209-150318/align
"$PY" scripts/prefill_shift_a27.py --report runs/a27_prefill
echo "==> [$(date +%H:%M:%S)] A27 DONE"
