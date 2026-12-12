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
    python scripts/artifacts.py results runs/<run>        # samples, scores, metrics, logs; no adapter weights
    python scripts/artifacts.py results                   # ... for all of runs/ (resumable; skips what HF holds)
    python scripts/artifacts.py offload 'runs/*/rx*'       # push weights, verify sha256, report (dry run)
    python scripts/artifacts.py offload 'runs/*/rx*' --delete   # ... then delete the verified local weights
    python scripts/artifacts.py verify 'runs/*/rx*'        # local weights vs HF, by sha256 (offloaded = missing locally)

Needs only huggingface_hub (+ pyyaml). Auth: HF_TOKEN in the environment, or `hf auth login`.
Repo: $SAL_ARTIFACTS_REPO, default elliotnelson/sal-artifacts (private; created on first push).
The probe sets contain EM answers: never make this repo public.
"""
from __future__ import annotations

import argparse
import hashlib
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
# Large files `offload` deletes locally once HF holds an identical copy (the small JSON/README files stay).
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
# `results` skips adapter weights (those go with push --weights-only / offload), temp files and OS litter.
RESULTS_IGNORE = ["*/lora/*", "*/loreft/*", "*.PFX*", "*.DS_Store", "*__pycache__*", "*.tmp"]
FREE_QUOTA_GB = 100  # private storage on a free HF account (huggingface.co/docs/hub/storage-limits)


def load_sets() -> dict[str, list[str]]:
    return (yaml.safe_load(MANIFEST.read_text()) or {}).get("sets", {}) if MANIFEST.exists() else {}


def resolve(names: list[str]) -> list[str]:
    """Set names from artifacts.yaml, paths, or globs over local paths (e.g. 'runs/*/rx*')."""
    sets, out = load_sets(), []
    for n in names:
        for p in sets.get(n, [n]):
            if any(c in p for c in "*?["):
                out.extend(str(q.relative_to(ROOT)) for q in sorted(ROOT.glob(p)) if q.is_dir())
            else:
                out.append(p)
    return [p.strip("/") for p in out]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def local_weights(paths: list[str]) -> list[str]:
    """Repo-relative paths of the weight files under the given local dirs."""
    out = []
    for p in paths:
        for q in sorted((ROOT / p).rglob("*")):
            if q.is_file() and q.suffix in WEIGHT_SUFFIXES and ("lora" in q.parts or "loreft" in q.parts):
                out.append(str(q.relative_to(ROOT)))
    return out


def remote_hashes(api: HfApi, files: list[str]) -> dict[str, str]:
    """sha256 of each file the HF repo holds (LFS/Xet files carry it in their metadata)."""
    out = {}
    for i in range(0, len(files), 100):
        for info in api.get_paths_info(REPO, files[i:i + 100]):
            if getattr(info, "lfs", None) is not None:
                out[info.path] = info.lfs.sha256
    return out


def check(api: HfApi, files: list[str]) -> tuple[list[str], list[str]]:
    """(files HF holds an identical copy of, files it does not)."""
    remote = remote_hashes(api, files)
    ok, bad = [], []
    for f in files:
        (ok if remote.get(f) == sha256(ROOT / f) else bad).append(f)
    return ok, bad


def repo_gb(api: HfApi) -> float:
    info = api.repo_info(REPO, files_metadata=True)
    return sum((s.size or 0) for s in info.siblings or []) / 1e9


def cmd_list(api: HfApi, _args) -> None:
    files = api.list_repo_files(REPO)
    tops: dict[str, int] = {}
    for f in files:
        parts = f.split("/")
        key = "/".join(parts[:2]) if len(parts) > 2 else f
        tops[key] = tops.get(key, 0) + 1
    for k in sorted(tops):
        print(f"{tops[k]:5d}  {k}")
    print(f"\nrepo size (current files; history can add more): {repo_gb(api):.1f} GB of the {FREE_QUOTA_GB} GB free quota")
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


def cmd_results(api: HfApi, args) -> None:
    """Push everything under the given dirs except adapter weights (samples, judge scores, metrics, logs, configs).

    Safe to re-run (unchanged files are not committed again), so a pod or a cloud session can call it after every
    job. `runs` is split into its run dirs, grouped into commits of at most --max-files files (HF caps commit size
    and rate). Adapter weights go with `push --weights-only` or `offload`."""
    import fnmatch
    api.create_repo(REPO, private=True, exist_ok=True)
    paths: list[str] = []
    for p in resolve(args.names or ["runs"]):
        local = ROOT / p
        if not local.exists():
            sys.exit(f"no such path: {p}")
        paths.extend(str(q.relative_to(ROOT)) for q in sorted(local.iterdir())) if p == "runs" else paths.append(p)

    def n_files(p: str) -> int:
        local = ROOT / p
        files = [local] if local.is_file() else [q for q in local.rglob("*") if q.is_file()]
        return sum(1 for q in files if not any(fnmatch.fnmatch(str(q.relative_to(ROOT)), g) for g in RESULTS_IGNORE))

    chunks, cur, size = [], [], 0
    for p in paths:
        k = n_files(p)
        if cur and size + k > args.max_files:
            chunks.append(cur); cur, size = [], 0
        cur.append(p); size += k
    if cur:
        chunks.append(cur)
    for i, chunk in enumerate(chunks, 1):
        api.upload_folder(repo_id=REPO, folder_path=str(ROOT),
                          allow_patterns=[q for p in chunk for q in (p, f"{p}/*")], ignore_patterns=RESULTS_IGNORE,
                          commit_message=f"results: {chunk[0]}" + (f" (+{len(chunk) - 1})" if len(chunk) > 1 else ""))
        print(f"[{i}/{len(chunks)}] pushed results of {len(chunk)} paths ({chunk[0]} ...)", flush=True)
    print(f"done: results under {len(paths)} paths -> {REPO} (adapter weights excluded)")


def cmd_verify(api: HfApi, args) -> None:
    paths = resolve(args.names)
    files = local_weights(paths)
    ok, bad = check(api, files)
    print(f"{len(paths)} dirs, {len(files)} local weight files: {len(ok)} identical on HF, {len(bad)} not")
    for f in bad:
        print(f"  NOT ON HF: {f}")


def cmd_offload(api: HfApi, args) -> None:
    """Push the weights of each dir (one commit per run), check each file's sha256 against HF, optionally delete."""
    api.create_repo(REPO, private=True, exist_ok=True)
    paths = [p for p in resolve(args.names) if local_weights([p])]  # dirs already offloaded drop out
    files = local_weights(paths)
    gb = sum((ROOT / f).stat().st_size for f in files) / 1e9
    print(f"{len(paths)} dirs, {len(files)} weight files, {gb:.1f} GB local")
    by_run: dict[str, list[str]] = {}
    for p in paths:  # group by runs/<run> so a run's curve is one commit
        by_run.setdefault("/".join(p.split("/")[:2]), []).append(p)
    for i, (run, ps) in enumerate(sorted(by_run.items()), 1):
        todo = local_weights(ps)
        if todo and not check(api, todo)[1]:
            print(f"[{i}/{len(by_run)}] {run}: already on HF")
            continue
        rels = [p[len(run) + 1:] for p in ps if p != run]
        allow = [f"{r}/{pat}" for r in rels for pat in WEIGHTS_ONLY] if rels else WEIGHTS_ONLY
        api.upload_folder(folder_path=str(ROOT / run), path_in_repo=run, repo_id=REPO, allow_patterns=allow,
                          ignore_patterns=["**/__pycache__/**", "**/.DS_Store"], commit_message=f"offload {run}")
        print(f"[{i}/{len(by_run)}] {run}: pushed {len(ps)} dirs", flush=True)
    ok, bad = check(api, files)
    print(f"verified: {len(ok)} identical on HF, {len(bad)} not; repo now {repo_gb(api):.1f} GB")
    for f in bad:
        print(f"  NOT ON HF: {f}")
    if not args.delete:
        print("dry run: nothing deleted (add --delete)")
        return
    for f in ok:
        (ROOT / f).unlink()
    print(f"deleted {len(ok)} local files ({len(bad)} kept); `artifacts.py pull <path>` restores them")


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
    o = sub.add_parser("offload", help="push weights, verify by sha256, then (with --delete) delete them locally")
    o.add_argument("names", nargs="+", help="set names, paths or globs such as 'runs/*/rx*'")
    o.add_argument("--delete", action="store_true", help="delete local weight files HF holds identical copies of")
    v = sub.add_parser("verify", help="compare local weight files with HF by sha256")
    v.add_argument("names", nargs="+")
    r = sub.add_parser("results", help="push run outputs without adapter weights (resumable); no names = all of runs/")
    r.add_argument("names", nargs="*")
    r.add_argument("--max-files", type=int, default=2000, help="files per commit")
    args = ap.parse_args()
    cmds = {"list": cmd_list, "pull": cmd_pull, "push": cmd_push, "offload": cmd_offload, "verify": cmd_verify,
            "results": cmd_results}
    cmds[args.cmd](HfApi(), args)


if __name__ == "__main__":
    main()
