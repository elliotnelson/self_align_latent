#!/usr/bin/env bash
# Copy this repo's code to a pod over SSH (no GitHub token needed on the pod).
#   bash scripts/sync_to_pod.sh root@<POD_IP> -p <PORT>
# Excludes the local venv, raw/generated data, and runs (the pod fetches its own data). Works on any provider that
# gives direct SSH (RunPod "SSH over exposed TCP", Vast.ai "Direct ssh"): it creates /workspace/self_align_latent
# and installs rsync on the pod first if the image lacks it.
set -euo pipefail
HOST="$1"; shift
PORT=22
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p) PORT="$2"; shift 2 ;;
        *) echo "unknown arg $1" >&2; exit 1 ;;
    esac
done
cd "$(dirname "$0")/.."
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)
"${SSH[@]}" "$HOST" 'mkdir -p /workspace/self_align_latent && { command -v rsync >/dev/null ||
    { echo "installing rsync on the pod"; (apt-get update -qq && apt-get install -y -qq rsync) >/dev/null; }; }' \
    || { echo "ERROR: ssh to $HOST -p $PORT failed, or rsync could not be installed there" >&2; exit 1; }
git rev-parse HEAD > .synced_commit 2>/dev/null || true
git status --porcelain > .synced_dirty 2>/dev/null || true
rsync -rltz --no-perms --no-owner --no-group -e "${SSH[*]}" \
    --exclude .venv --exclude 'data/raw/' --exclude 'data/generated/' --exclude 'runs/' \
    --exclude '__pycache__' --exclude '*.egg-info' --exclude .pytest_cache \
    --exclude '.env' --exclude '.env.*' --exclude '*.env' --exclude '.claude/settings.local.json' \
    ./ "$HOST:/workspace/self_align_latent/"
echo "synced $(cat .synced_commit 2>/dev/null) to $HOST:/workspace/self_align_latent"
