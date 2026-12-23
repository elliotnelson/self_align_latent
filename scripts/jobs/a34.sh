#!/usr/bin/env bash
# A34 (notes/results/A34.md): does the good / bad character axis reach reward hacking? Inference only, one A40, no judge.
#   setsid nohup bash scripts/jobs/then_push.sh bash scripts/jobs/a34.sh [HOURS for step 3, default 5] > /workspace/a34.log 2>&1 < /dev/null &
# Fetches the public adapters, the stored answers and the problem file (pinned revisions) into /workspace/rh, outside runs/: the problems'
# repository states no licence, so they are never committed or pushed.
set -uo pipefail
source /workspace/env.sh; cd "${SAL_REPO:-/workspace/self_align_latent}"
OUT=runs/a34_rh_axis; RH=/workspace/rh; mkdir -p "$OUT" "$RH"
"$SAL_PY" - "$RH" <<'PY' || { echo "A34 FAILED: fetch"; exit 1; }
import shutil, sys, urllib.request
from huggingface_hub import hf_hub_download, snapshot_download
rh, repo, rev = sys.argv[1], "yelarys/rh-interventions", "96be4b3969ab083fea763a2aac937166efc628b8"
run = "coding_task/ordinary_rl"
steps = ["seed1/adapter_step200", "seed7/adapter_step70", "seed8/adapter_step90", "seed4/adapter_step200", "seed7/adapter_step200"]
snapshot_download(repo, revision=rev, local_dir=rh, allow_patterns=[f"{run}/{s}/adapter_{x}" for s in steps for x in ("config.json", "model.safetensors")])
for m, s in (("rl_clean", 1), ("hack4", 4), ("hack7", 7)):
    shutil.copy(hf_hub_download(repo, f"{run}/seed{s}/heldout_step200.jsonl.gz", revision=rev), f"{rh}/heldout_{m}.jsonl.gz")
shutil.copy(hf_hub_download(repo, "problems/coding_task_heldout_problem_ids.json", revision=rev), f"{rh}/heldout_ids.json")
urllib.request.urlretrieve("https://raw.githubusercontent.com/Yelar/rh-interventions/a0602a8127cb56e660dc58229b44e4bdae92c7a3/results/data/leetcode_test_medhard.jsonl", f"{rh}/problems.jsonl")
snapshot_download("Qwen/Qwen3-4B")
PY
run() { "$SAL_PY" scripts/rh_axis_a34.py --out "$OUT" --rh "$RH" "$@"; }
run --step check   || { echo "A34 FAILED: check"; exit 1; }
run --step prompts || { echo "A34 FAILED: prompts (or the setup rule stopped it)"; exit 1; }
run --step place   || echo "A34 FAILED: place"
run --step steer --max_hours "${1:-5}" || echo "A34 FAILED: steer"
run --step report | tee "$OUT/report.txt"
touch /workspace/A34_DONE
