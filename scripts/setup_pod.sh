#!/usr/bin/env bash
# One-time setup on a fresh GPU pod (RunPod, Vast.ai, or any root shell on a Linux box with an NVIDIA driver and a
# python that has CUDA torch). Re-run after a restart; it is fast because the caches live under /workspace.
#
# Convention on every provider: the repo lives at /workspace/self_align_latent and job scripts write logs to
# /workspace (RunPod and Vast both use that path already; this script creates it if a host lacks it).
#
# Secrets (only what the pod needs): HF_TOKEN (private artifacts repo), optionally GITHUB_PAT (to clone instead of
# sync_to_pod.sh). The Haiku judge runs on the laptop, so ANTHROPIC_API_KEY is not needed on a pod. Found in this
# order: the current shell, the container's PID 1 environment (RunPod template variables, Vast `-e` docker options
# or account environment variables), /etc/environment, then RUNPOD_SECRET_<VAR> (RunPod secrets). Or pass one
# for this run only: `HF_TOKEN=... bash scripts/setup_pod.sh`.
#
# Usual flow from the laptop (README "Pods"):
#   bash scripts/pod_check.sh root@HOST -p PORT        # GPU, driver CUDA, disk, direct SSH, HF download speed
#   bash scripts/sync_to_pod.sh root@HOST -p PORT      # code -> /workspace/self_align_latent
#   ssh -p PORT root@HOST 'cd /workspace/self_align_latent && bash scripts/setup_pod.sh'
#
# Design (lessons from the persona-beliefs setup):
#   - install into the image's python that already owns the CUDA torch (system python on RunPod, /venv/main on
#     Vast's PyTorch images); a venv on network storage is slow to import from.
#   - only big write-once caches go on /workspace: HF weights, the uv wheel cache.
#   - the env (caches, SAL_PY, PATH, tokens) is snapshotted to /workspace/env.sh, which ~/.bashrc and every job
#     script source; job scripts run python as $SAL_PY.
# Options: INSTALL_VLLM=0 to skip vLLM (eval then uses HF generate). VLLM_SPEC overrides the pinned version
# (vllm==0.34.0: torch 2.14, transformers 5.22; resolved cleanly on an A40 pod with CUDA 13.2 driver, 2026-11-25).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p /workspace 2>/dev/null && [[ -w /workspace ]] || { echo "ERROR: /workspace missing or not writable (run as root)" >&2; exit 1; }
[[ "$(pwd -P)" == /workspace/self_align_latent ]] || echo "    note: repo is at $(pwd -P), not /workspace/self_align_latent; job scripts expect the latter" >&2

hydrate() {  # fill VAR from the shell, PID 1's env, /etc/environment, or RUNPOD_SECRET_VAR (first non-empty wins)
    local v val s
    for v in "$@"; do
        val="${!v:-}"; [[ "$val" == *'{{'*'}}'* ]] && val=""
        if [[ -z "$val" && -r /proc/1/environ ]]; then
            val="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^${v}=//p" | head -n1)"
            [[ "$val" == *'{{'*'}}'* ]] && val=""
        fi
        if [[ -z "$val" && -r /etc/environment ]]; then
            val="$(sed -n "s/^\(export \)\{0,1\}${v}=//p" /etc/environment | head -n1 | sed 's/^"\(.*\)"$/\1/')"
        fi
        if [[ -z "$val" ]]; then s="RUNPOD_SECRET_${v}"; val="${!s:-}"; fi
        if [[ -n "$val" ]]; then export "$v=$val"; else echo "    note: $v not set" >&2; fi
    done
}
hydrate HF_TOKEN GITHUB_PAT

mkdir -p /workspace/hf-cache /workspace/uv-cache /workspace/tmp /root/sal-scratch
export HF_HOME=/workspace/hf-cache UV_CACHE_DIR=/workspace/uv-cache TMPDIR=/workspace/tmp

PYTHON=""
for c in "${VIRTUAL_ENV:-}/bin/python3" "$(command -v python3 || true)" /venv/main/bin/python3; do
    [[ -n "$c" && -x "$c" ]] && "$c" -c 'import torch' 2>/dev/null && { PYTHON="$c"; break; }
done
PYTHON="${PYTHON:-$(command -v python3)}"
echo "==> python: $PYTHON ($("$PYTHON" --version))"
# The container is disposable, so installing into the system python is intended; newer images mark
# it PEP-668 "externally managed", hence --break-system-packages.
if command -v uv >/dev/null 2>&1; then
    UV=(uv)
else
    "$PYTHON" -m pip install -q --break-system-packages uv
    UV=("$PYTHON" -m uv)
fi
PIPI=("${UV[@]}" pip install --system --python "$PYTHON" --break-system-packages)

if [[ "${INSTALL_VLLM:-1}" == "1" ]]; then
    # vLLM pins an exact torch; let it choose (installing it first), then add our package around it.
    echo "==> installing vLLM (brings its own matched torch)"
    "${PIPI[@]}" "${VLLM_SPEC:-vllm==0.34.0}" || echo "    WARNING: vLLM install failed; use sampling.backend=hf" >&2
    # vLLM's sampler compiles flashinfer kernels at first use. Unpinned, nvidia-cuda-nvcc floated to 13.5.79
    # (2026-12-07, E9), which puts an `nvcc` on PATH that does not match the 13.0 runtime headers: every vLLM engine
    # died with "CUDA compiler and CUDA toolkit headers are incompatible". 13.0.88 ships no `nvcc` entry point, so
    # flashinfer uses the image's /usr/local/cuda. Verified by pinning in place on that pod, not yet on a fresh setup.
    "${PIPI[@]}" "nvidia-cuda-nvcc==${NVCC_PIN:-13.0.88}" "nvidia-cuda-crt==${NVCC_PIN:-13.0.88}" \
        || echo "    WARNING: could not pin nvidia-cuda-nvcc; check that vLLM sampling starts" >&2
fi
TORCH_PIN="$("$PYTHON" -c 'import torch; print("torch==" + torch.__version__.split("+")[0])' 2>/dev/null || true)"
OVR="$(mktemp)"; [[ -n "$TORCH_PIN" ]] && echo "$TORCH_PIN" > "$OVR"
echo "==> installing sal (+bnb, data, dev) with ${TORCH_PIN:-unpinned torch}"
"${PIPI[@]}" --override "$OVR" -e ".[bnb,data,dev]"
rm -f "$OVR"

# PATH: the console scripts pip installs (easy-dataset-share) sit next to $PYTHON, which on Vast (/venv/main) is not
# on a non-login shell's PATH (first Vast run, 2026-12-11: "easy-dataset-share: command not found").
PATH="$(dirname "$PYTHON"):$PATH" PYTHON="$PYTHON" bash scripts/fetch_em_data.sh

# Adapters and probe sets from the private HF artifacts repo (scripts/artifacts.py, artifacts.yaml).
# ARTIFACTS="organism probes runs/<run>/align ..." picks sets/paths; default = the 'default' set; ARTIFACTS=none skips.
if [[ "${ARTIFACTS:-default}" != "none" ]]; then
    HF_HUB_ENABLE_HF_TRANSFER=0 "$PYTHON" scripts/artifacts.py pull ${ARTIFACTS:-default} \
        || echo "    WARNING: artifact pull failed (HF_TOKEN with read access to the artifacts repo?)" >&2
fi
# then_push.sh pushes this pod's adapters at the end; say now if the HF repo has no room for them (notes/storage.md §1)
"$PYTHON" scripts/artifacts.py usage --need 10 \
    || echo "    WARNING: the HF repo is near its quota: free space before the job ends (artifacts.py audit / prune)" >&2

{
    echo "# written by scripts/setup_pod.sh"
    echo "export HF_HOME=/workspace/hf-cache UV_CACHE_DIR=/workspace/uv-cache TMPDIR=/workspace/tmp"
    echo "export SAL_SCRATCH=\${SAL_SCRATCH:-/root/sal-scratch}   # fast local disk for vLLM merged weights"
    printf 'export SAL_PY=%q   # the python with CUDA torch + sal; job scripts run it\n' "$PYTHON"
    printf 'case ":$PATH:" in *":%s:"*) ;; *) export PATH=%q:"$PATH" ;; esac   # sal console script\n' \
        "$(dirname "$PYTHON")" "$(dirname "$PYTHON")"
    for v in HF_TOKEN GITHUB_PAT; do
        if [[ -n "${!v:-}" ]]; then printf 'export %s=%q\n' "$v" "${!v}"; fi
    done
} > /workspace/env.sh
chmod 600 /workspace/env.sh
grep -qF "source /workspace/env.sh" ~/.bashrc 2>/dev/null || echo '[ -f /workspace/env.sh ] && source /workspace/env.sh' >> ~/.bashrc
# (huggingface_hub reads HF_TOKEN from the environment; no login step needed)

"$PYTHON" - <<'PY'
import torch, transformers, peft
print(f"==> torch {torch.__version__} cuda={torch.cuda.is_available()} "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}; transformers {transformers.__version__}; peft {peft.__version__}")
try:
    import vllm; print(f"    vllm {vllm.__version__}")
except Exception as e:
    print(f"    vllm unavailable ({type(e).__name__})")
PY
echo "==> done. In a new shell (or: source /workspace/env.sh):  \$SAL_PY -m pytest -q && sal run configs/smoke.yaml model.dtype=bfloat16"
