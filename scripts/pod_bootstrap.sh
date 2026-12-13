#!/usr/bin/env bash
# Set up a fresh pod from GitHub and Hugging Face alone: no laptop, no rsync (design_decisions F5).
# The repo is public, so the pod clones it without a token. Paste into the pod's web terminal, run over SSH, or use as
# the start command:
#   curl -fsSL https://raw.githubusercontent.com/elliotnelson/self_align_latent/main/scripts/pod_bootstrap.sh | bash
#   REF=<branch|commit> ARTIFACTS="default runs/<run>/align" bash pod_bootstrap.sh     # options
# Then it runs setup_pod.sh (installs, fetches EM data, pulls ARTIFACTS from the HF repo; needs HF_TOKEN as a pod
# environment variable; on RunPod set HF_TOKEN={{ RUNPOD_SECRET_SAL_HF_TOKEN }}). Re-running updates the checkout to REF and re-runs setup (fast).
# A checkout that has local changes is not touched: commit or discard them on the pod first.
set -euo pipefail
REPO_URL=${REPO_URL:-https://github.com/elliotnelson/self_align_latent.git}
REF=${REF:-main}
DIR=/workspace/self_align_latent
mkdir -p /workspace
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
if [[ -d $DIR/.git ]]; then
    if [[ -n "$(git -C $DIR status --porcelain --untracked-files=no)" ]]; then
        echo "ERROR: $DIR has uncommitted changes; not updating it" >&2; exit 1
    fi
    git -C $DIR fetch -q origin
else
    [[ -e $DIR ]] && { echo "ERROR: $DIR exists but is not a git checkout (an rsync copy?); move it aside" >&2; exit 1; }
    git clone -q "$REPO_URL" $DIR
fi
git -C $DIR checkout -q "$REF" 2>/dev/null || git -C $DIR checkout -q "origin/$REF"
[[ "$(git -C $DIR rev-parse --abbrev-ref HEAD)" == "$REF" ]] && git -C $DIR merge -q --ff-only "origin/$REF"
echo "==> code at $(git -C $DIR rev-parse --short HEAD) ($REF)"
cd $DIR
bash scripts/setup_pod.sh
