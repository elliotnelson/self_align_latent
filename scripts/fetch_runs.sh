#!/usr/bin/env bash
# Pull run directories back from a pod (skips large weight files by default).
#   bash scripts/fetch_runs.sh root@<POD_IP> -p <PORT> [--with-weights]
set -euo pipefail
HOST="$1"; shift
PORT=22; WEIGHTS=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p) PORT="$2"; shift 2 ;;
        --with-weights) WEIGHTS=1; shift ;;
        *) echo "unknown arg $1" >&2; exit 1 ;;
    esac
done
cd "$(dirname "$0")/.."
EXCLUDES=()
[[ $WEIGHTS == 1 ]] || EXCLUDES=(--exclude '*.safetensors' --exclude '*.bin' --exclude 'merged_for_vllm/' --exclude '*.pt')
rsync -rltvz --no-perms --no-owner --no-group -e "ssh -p $PORT" ${EXCLUDES[@]+"${EXCLUDES[@]}"} "$HOST:/workspace/self_align_latent/runs/" runs/
