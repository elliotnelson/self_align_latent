#!/usr/bin/env bash
# Check a fresh pod before uploading anything (any provider: RunPod, Vast.ai, ...). Run from the laptop:
#   bash scripts/pod_check.sh root@<HOST> -p <PORT> [--min-disk GB] [--min-cuda X.Y]
# Reports GPU, driver CUDA, torch, disk, RAM, /dev/shm and the download speed from Hugging Face, then a verdict.
# A FAIL means: stop or destroy this pod and pick another host now (a bad host costs more than a restart).
# Thresholds: driver CUDA >= 13.2 (the known-good setup: vLLM 0.34 / torch 2.14); container disk >= 200 GB free
# (each parallel worker merges a 15 GB model for vLLM); HF >= 50 MB/s is good, < 20 MB/s fails (E4 lost an hour to
# a 3-6 MB/s host).
set -euo pipefail
HOST="${1:?usage: pod_check.sh root@HOST -p PORT [--min-disk GB] [--min-cuda X.Y]}"; shift
PORT=22; MIN_DISK=200; MIN_CUDA=13.2
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p) PORT="$2"; shift 2 ;;
        --min-disk) MIN_DISK="$2"; shift 2 ;;
        --min-cuda) MIN_CUDA="$2"; shift 2 ;;
        *) echo "unknown arg $1" >&2; exit 1 ;;
    esac
done
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o BatchMode=yes)
if ! "${SSH[@]}" "$HOST" true 2>/dev/null; then
    echo "FAIL ssh: cannot reach $HOST -p $PORT with your key. Needs direct SSH over TCP (RunPod: 'SSH over exposed"
    echo "     TCP' on the Connect tab; Vast: the 'Direct ssh' line), not a proxy/gateway login."
    exit 1
fi
# The HF artifacts repo's quota, checked from here: the pod's job pushes to it at the end, and over 100 GB HF
# refuses downloads as well (2026-12-16). A warning, not a FAIL: it is not the host's fault (notes/storage.md §1).
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYL=$ROOT/.venv/bin/python; [[ -x $PYL ]] || PYL=python3
if HFU=$("$PYL" "$ROOT/scripts/artifacts.py" usage 2>&1); then echo "  ok    HF repo: ${HFU#*: }"
else echo "  warn  HF repo: $(echo "$HFU" | tr '\n' ' ')"; echo "        free space before the job ends (artifacts.py audit / prune), or its weights stay on the pod"; fi
"${SSH[@]}" "$HOST" "MIN_DISK=$MIN_DISK MIN_CUDA=$MIN_CUDA bash -s" <<'REMOTE'
set -uo pipefail
fail=0; warn=0
ok()   { printf '  ok    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }
meh()  { printf '  warn  %s\n' "$*"; warn=1; }
ge()   { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 >= b+0)}'; }

if command -v nvidia-smi >/dev/null; then
    ngpu=$(nvidia-smi -L | wc -l)
    gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | sed 's/^ *//' | paste -sd';' -)
    cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    ok "GPUs: $ngpu ($gpus); driver $drv"
    if ge "${cuda:-0}" "$MIN_CUDA"; then ok "driver CUDA $cuda (>= $MIN_CUDA)"
    else meh "driver CUDA ${cuda:-?} < $MIN_CUDA: the pinned vLLM/torch may not run (untested); INSTALL_VLLM=0 falls back to HF"; fi
else
    bad "no nvidia-smi"
fi

py=""
for c in "${VIRTUAL_ENV:-/nonexistent}/bin/python3" "$(command -v python3 || true)" /venv/main/bin/python3; do
    [[ -n "$c" && -x "$c" ]] && "$c" -c 'import torch' 2>/dev/null && { py="$c"; break; }
done
if [[ -n "$py" ]]; then
    t=$("$py" -c 'import torch; print(torch.__version__, "cuda" if torch.cuda.is_available() else "NO-CUDA")' 2>&1 | tail -1)
    [[ "$t" == *NO-CUDA* ]] && bad "torch at $py cannot see the GPU ($t)" || ok "python with torch: $py (torch $t)"
else
    meh "no python with torch found; setup_pod.sh will install one into $(command -v python3 || echo '?')"
fi

mkdir -p /workspace 2>/dev/null
if [[ -w /workspace ]]; then
    free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
    fs=$(df --output=fstype /workspace | tail -1 | tr -d ' ')
    if ge "$free" "$MIN_DISK"; then ok "/workspace: ${free} GB free ($fs)"
    else bad "/workspace: ${free} GB free < $MIN_DISK GB ($fs); or point SAL_SCRATCH at /dev/shm for the vLLM merges"; fi
    case "$fs" in nfs*|fuse*|ceph*|moosefs*) meh "/workspace is network storage ($fs): slow small-file I/O" ;; esac
else
    bad "/workspace missing or not writable"
fi
shm=$(df -BG --output=size /dev/shm 2>/dev/null | tail -1 | tr -dc 0-9)
ram=$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo)
ok "RAM ${ram} GB, /dev/shm ${shm:-?} GB, $(nproc) CPUs"
command -v rsync >/dev/null && ok "rsync present" || meh "no rsync (sync_to_pod.sh installs it)"

url=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/model-00001-of-00004.safetensors
bps=$(curl -sL -o /dev/null -r 0-1073741823 --max-time 30 -w '%{speed_download}' "$url" 2>/dev/null || true)   # a timeout still prints the speed so far
mbs=$(awk -v b="${bps:-0}" 'BEGIN{printf "%.0f", b/1048576}')
if ge "$mbs" 50; then ok "Hugging Face download ${mbs} MB/s"
elif ge "$mbs" 20; then meh "Hugging Face download ${mbs} MB/s (slow: the 15 GB base model takes $((15360 / (mbs > 0 ? mbs : 1) / 60)) min)"
else bad "Hugging Face download ${mbs} MB/s"; fi

echo
if (( fail )); then echo "VERDICT: FAIL - stop this pod and pick another host"; exit 2
elif (( warn )); then echo "VERDICT: usable, with the warnings above"
else echo "VERDICT: good"; fi
REMOTE
