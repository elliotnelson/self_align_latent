#!/usr/bin/env python3
"""Move gitignored artifacts (adapters, probe sets) through a private Hugging Face repo.

The HF repo mirrors this project's layout: `runs/<run>/...` and `data/probes/...` sit at the same paths there,
so a pull drops files exactly where configs expect them. `artifacts.yaml` (committed) names sets of paths;
anything else can be pulled or pushed by path.

    python scripts/artifacts.py list                       # what the HF repo holds
    python scripts/artifacts.py pull organism probes       # sets from artifacts.yaml
    python scripts/artifacts.py pull runs/e4_t_p3_s0-20261204-170001/align
    python scripts/artifacts.py push runs/<run> --weights-only   # stack.json, lora/, *.json (no samples)
    python scripts/artifacts.py push data/probes

Needs only huggingface_hub (+ pyyaml). Auth: HF_TOKEN in the environment, or `hf auth login`.
Repo: $SAL_ARTIFACTS_REPO, default elliotnelson/sal-artifacts (private; created on first push).
The probe sets contain EM answers: never make this repo public.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("SAL_ARTIFACTS_REPO", "elliotnelson/sal-artifacts")
MANIFEST = ROOT / "artifacts.yaml"
# What a training stage needs to be used as `init:` or re-evaluated: config, adapter, small JSON stats.
# (HF matches with fnmatch, where * also crosses "/", so "*.json" means every .json at any depth.)
WEIGHTS_ONLY = ["*.json", "*lora/*", "*loreft/*"]


def load_sets() -> dict[str, list[str]]:
    return (yaml.safe_load(MANIFEST.read_text()) or {}).get("sets", {}) if MANIFEST.exists() else {}


def resolve(names: list[str]) -> list[str]:
    sets, out = load_sets(), []
    for n in names:
        out.extend(sets[n] if n in sets else [n])
    return [p.strip("/") for p in out]


def cmd_list(api: HfApi, _args) -> None:
    files = api.list_repo_files(REPO)
    tops: dict[str, int] = {}
    for f in files:
        parts = f.split("/")
        key = "/".join(parts[:2]) if len(parts) > 2 else f
        tops[key] = tops.get(key, 0) + 1
    for k in sorted(tops):
        print(f"{tops[k]:5d}  {k}")
    print("\nsets (artifacts.yaml):")
    for name, paths in load_sets().items():
        print(f"  {name}: {', '.join(paths)}")


def cmd_pull(api: HfApi, args) -> None:
    paths = None if args.all else resolve(args.names or ["default"])
    allow = None if paths is None else [q for p in paths for q in (p, f"{p}/*")]
    snapshot_download(REPO, allow_patterns=allow, local_dir=ROOT, max_workers=8)
    print(f"pulled {'everything' if paths is None else ', '.join(paths)} from {REPO}")


def cmd_push(api: HfApi, args) -> None:
    api.create_repo(REPO, private=True, exist_ok=True)
    for p in resolve(args.names):
        local = ROOT / p
        if not local.exists():
            sys.exit(f"no such path: {p}")
        if local.is_file():
            api.upload_file(path_or_fileobj=str(local), path_in_repo=p, repo_id=REPO)
        else:
            api.upload_folder(folder_path=str(local), path_in_repo=p, repo_id=REPO,
                              allow_patterns=WEIGHTS_ONLY if args.weights_only else None,
                              ignore_patterns=["**/__pycache__/**", "**/.DS_Store"],
                              commit_message=f"push {p}")
        print(f"pushed {p} -> {REPO}/{p}")
    print("(add new runs to a set in artifacts.yaml if other sessions should pull them by name)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("pull", help="set names or paths; no names = the 'default' set")
    p.add_argument("names", nargs="*")
    p.add_argument("--all", action="store_true", help="the whole repo")
    q = sub.add_parser("push", help="set names or paths")
    q.add_argument("names", nargs="+")
    q.add_argument("--weights-only", action="store_true", help="only stack.json, lora/, loreft/ and JSON stats")
    args = ap.parse_args()
    {"list": cmd_list, "pull": cmd_pull, "push": cmd_push}[args.cmd](HfApi(), args)


if __name__ == "__main__":
    main()
