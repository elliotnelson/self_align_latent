#!/usr/bin/env bash
# Set up a Claude Code cloud session (claude.ai/code, the phone app) to work on this project with no laptop
# (design_decisions F5). Use it as the cloud environment's setup script, or run it once per session:
#   bash scripts/cloud_setup.sh            # venv + package (CPU torch), then checks the keys and network
# Secrets come from the cloud environment's variables, never from files in the repo:
#   HF_TOKEN            fine-grained, read + write on elliotnelson/sal-artifacts (pull adapters, push judgments)
#   SAL_ANTHROPIC_API_KEY  the Haiku judge (`sal judge-run`, char_a7.py --judge); cloud sessions hide a variable
#                       named ANTHROPIC_API_KEY from commands, so the judge reads this name as a fallback
#   RUNPOD_API_KEY      deploy / stop / terminate pods through the RunPod API
#   GEMINI_API_KEY      optional, /gemini-review
#   POD_SSH_KEY         optional, a private key (whole file, newlines kept) whose public half is in the RunPod
#                       account's SSH keys; written to ~/.ssh/id_ed25519 so pod_check.sh / ssh work as on the laptop
# Session disks are wiped when a session ends: anything worth keeping goes to git or to the HF repo.
set -uo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    command -v uv >/dev/null || python3 -m pip install -q uv
    uv venv -q --python 3.11 .venv 2>/dev/null || uv venv -q .venv
    # CPU torch: a cloud session judges, analyses and drives pods; it never trains.
    uv pip install -q --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install -q --python .venv/bin/python -e ".[dev,data]"
fi
if [[ -n ${POD_SSH_KEY:-} && ! -f ~/.ssh/id_ed25519 ]]; then
    mkdir -p ~/.ssh && chmod 700 ~/.ssh
    printf '%s\n' "$POD_SSH_KEY" > ~/.ssh/id_ed25519 && chmod 600 ~/.ssh/id_ed25519
fi
echo "==> keys"
for v in HF_TOKEN SAL_ANTHROPIC_API_KEY RUNPOD_API_KEY GEMINI_API_KEY POD_SSH_KEY; do
    [[ -n ${!v:-} ]] && echo "    $v set" || echo "    $v MISSING"
done
echo "==> network (HTTP status; 000 = blocked or unreachable)"
for u in https://huggingface.co https://api.anthropic.com https://rest.runpod.io/v1/pods https://api.runpod.io/graphql \
         https://generativelanguage.googleapis.com https://github.com; do
    printf '    %-45s %s\n' "$u" "$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$u")"
done
echo "==> HF repo"
.venv/bin/python scripts/artifacts.py list 2>&1 | tail -3
echo "Outbound SSH to a pod is only testable with a running pod: ssh -p PORT root@HOST true (pod_check.sh does it)."
