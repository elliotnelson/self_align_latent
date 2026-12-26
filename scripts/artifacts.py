#!/usr/bin/env python3
"""Move gitignored artifacts (adapters, probe sets) through a private Hugging Face repo.

The HF repo mirrors this project's layout: `runs/<run>/...` and `data/probes/...` sit at the same paths there,
so a pull drops files exactly where configs expect them. `artifacts.yaml` (committed) names sets of paths;
anything else can be pulled or pushed by path.

    python scripts/artifacts.py list                       # what the HF repo holds
    python scripts/artifacts.py pull organism probes       # sets from artifacts.yaml
    python scripts/artifacts.py pull runs/e4_t_p3_s0-20261204-170001/align   # bundled files come out of runs/_bundles
    python scripts/artifacts.py push runs/<run> --weights-only   # stack.json, lora/, *.json (no samples)
    python scripts/artifacts.py push data/probes
    python scripts/artifacts.py results runs/<run>        # samples, scores, metrics, logs; no adapter weights
    python scripts/artifacts.py results                   # ... for all of runs/ (resumable; skips what HF holds)
    python scripts/artifacts.py offload 'runs/*/rx*'       # push weights, verify sha256, report (dry run)
    python scripts/artifacts.py offload 'runs/*/rx*' --delete   # ... then delete the verified local weights
    python scripts/artifacts.py verify 'runs/*/rx*'        # local weights vs HF, by sha256 (offloaded = missing locally)
    python scripts/artifacts.py usage [--need GB]          # storage counted against the quota; exit 3 if over --max
    python scripts/artifacts.py audit                      # what HF must keep (keep + pins in artifacts.yaml), what is
                                                           # missing from HF, and what could be deleted
    python scripts/artifacts.py prune runs/<run> [--yes]   # delete unpinned weights from HF and free the space
    python scripts/artifacts.py bundle                     # file count per experiment, and what bundling would leave
    python scripts/artifacts.py bundle e42 e43 [--yes]     # pack finished experiments' small files into one tar each
    python scripts/artifacts.py bundle --all [--yes]       # ... every experiment plan.md does not list as running

What HF must hold is declared in artifacts.yaml: `keep` (always) and `pins` (weights an open plan item reads; a pin
goes when its item is done or dropped). notes/storage.md §1 gives the rule, §4 the deletion procedure.

Needs only huggingface_hub (+ pyyaml). Auth: HF_TOKEN in the environment, or `hf auth login`.
Repo: $SAL_ARTIFACTS_REPO, default elliotnelson/sal-artifacts (private; created on first push).
The probe sets contain EM answers: never make this repo public.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("SAL_ARTIFACTS_REPO", "elliotnelson/sal-artifacts")
MANIFEST = ROOT / "artifacts.yaml"
# What a training stage needs to be used as `init:` or re-evaluated: config, adapter, small JSON stats.
# (HF matches with fnmatch, where * also crosses "/", so "*.json" means every .json at any depth.)
WEIGHTS_ONLY = ["*.json", "*lora/*", "*loreft/*"]
# Large files `offload` deletes locally once HF holds an identical copy (the small JSON/README files stay).
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
# Never pushed (HF caps a repo at 20,000 files; notes/storage.md §2): OS litter, the model card PEFT writes into
# every adapter dir (nothing reads it; loading needs only adapter_config.json + weights), and eval/summary.md, a
# rendering of summary.json beside it (`sal` writes both; re-render from the JSON when wanted).
PUSH_IGNORE = ["**/__pycache__/**", "**/.DS_Store", "*lora/README.md", "*loreft/README.md"]
# `results` also skips adapter weights (those go with push --weights-only / offload) and temp files.
RESULTS_IGNORE = ["*/lora/*", "*/loreft/*", "*.PFX*", "*.DS_Store", "*__pycache__*", "*.tmp", "*/summary.md"]
QUOTA_GB = 1000  # private storage on HF PRO, taken 2026-12-21 (a free account has 100; huggingface.co/docs/hub/storage-limits)
# Over the quota HF refuses downloads as well as uploads (2026-12-16), so pushes stop at this much, leaving room.
SAFE_MAX_GB = 950
# Runs whose result files live in one tar.gz per experiment instead of loose files (HF's 20,000-file limit;
# notes/storage.md §3, 2026-12-21). index.json maps run dir name -> tar path; `pull` extracts from it.
BUNDLE_INDEX = "runs/_bundles/index.json"
# path -> [size, sha256] of every bundled file, so `results` pushes only files that are new or changed since.
BUNDLE_FILES = "runs/_bundles/files.json"
FILE_LIMIT = 20_000      # HF's cap on files in one repo
FILES_WARN = 12_000      # `usage` (run at every pod's start and end) asks for `bundle` from here on
FILES_STOP = 18_000      # `results` pushes nothing that would go past this
BUNDLE_MAX_MB = 50       # larger files (activations and the like) stay loose: few, and slow to repack


def load_manifest() -> dict:
    return (yaml.safe_load(MANIFEST.read_text()) or {}) if MANIFEST.exists() else {}


def load_sets() -> dict[str, list[str]]:
    return load_manifest().get("sets", {})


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
    """GB of current files (repo_info's file list is incomplete for a repo this size: it reported 53.7 of 70 GB)."""
    return sum(getattr(e, "size", 0) or 0 for e in api.list_repo_tree(REPO, recursive=True)) / 1e9


def used_gb(api: HfApi) -> float:
    """Storage HF counts against the quota: current files plus everything history still references."""
    return (api.model_info(REPO, expand=["usedStorage"]).used_storage or 0) / 1e9


def stage_of(path: str) -> str | None:
    """runs/<run>/<stage> for a weight file under .../<stage>/lora/... (or loreft), else None."""
    parts = path.split("/")
    for i, part in enumerate(parts):
        if part in ("lora", "loreft") and i >= 2:
            return "/".join(parts[:i])
    return None


def remote_stages(api: HfApi) -> dict[str, float]:
    """GB of adapter weights HF holds, by stage dir."""
    out: dict[str, float] = {}
    for e in api.list_repo_tree(REPO, recursive=True):
        size = getattr(e, "size", None)
        if size and e.path.endswith(WEIGHT_SUFFIXES) and (st := stage_of(e.path)):
            out[st] = out.get(st, 0.0) + size / 1e9
    return out


def local_stages() -> dict[str, float]:
    out: dict[str, float] = {}
    for f in local_weights(["runs"]) if (ROOT / "runs").exists() else []:
        if st := stage_of(f):
            out[st] = out.get(st, 0.0) + (ROOT / f).stat().st_size / 1e9
    return out


def covers(pattern: str, stage: str) -> bool:
    """A keep/pin entry names a run dir (all its stages), a stage dir, or a glob (fnmatch: * crosses '/')."""
    import fnmatch
    pattern = pattern.strip("/")
    return stage == pattern or stage.startswith(pattern + "/") or fnmatch.fnmatch(stage, pattern)


def needed_by(stage: str, manifest: dict) -> list[str]:
    """Why HF must hold this stage: 'keep' and/or the plan items pinning it (empty: a deletion candidate)."""
    why = ["keep"] if any(covers(p, stage) for p in manifest.get("keep") or []) else []
    for item, pin in (manifest.get("pins") or {}).items():
        if any(covers(p, stage) for p in pin.get("paths") or []):
            why.append(str(item))
    return why


def remote_tree(api: HfApi) -> dict:
    """path -> file entry for every file HF holds."""
    return {e.path: e for e in api.list_repo_tree(REPO, recursive=True) if getattr(e, "size", None) is not None}


def same_as_remote(data: bytes, entry) -> bool:
    """Whether ``data`` is the file HF holds: sha256 for LFS files, git's blob hash for the rest."""
    if len(data) != entry.size:
        return False
    if getattr(entry, "lfs", None) is not None:
        return hashlib.sha256(data).hexdigest() == entry.lfs.sha256
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry.blob_id


def hub_json(path: str, **kw) -> dict:
    """A JSON file on HF; {} only if HF says it does not exist (an outage raises, so an index is never lost to one)."""
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    try:
        return json.loads(Path(hf_hub_download(REPO, path, **kw)).read_text())
    except LocalEntryNotFoundError:
        raise
    except EntryNotFoundError:
        return {}


def experiment_of(path: str) -> str | None:
    """The bundle a runs/ file belongs to: `e42` for runs/e42_t14dw_s0-.../..., `e45q14` for runs/e45q14_...; a run
    dir with no experiment ID is its own bundle. None: never bundled (loose files in runs/ without an ID, bundles)."""
    parts = path.split("/")
    if parts[0] != "runs" or len(parts) < 2 or parts[1] == "_bundles":
        return None
    if m := re.match(r"[a-z]+\d+[a-z]*\d*(?=[_.]|$)", parts[1]):
        return m.group(0)
    return parts[1] if len(parts) > 2 else None


def bundle_candidates(tree: dict, manifest: dict) -> dict[str, list[str]]:
    """experiment -> its loose files that a bundle can hold. What stays loose: every saved adapter with the JSON files
    needed to load it, runs in the `default` set (every pod pulls them), weights, and files over BUNDLE_MAX_MB."""
    adapters = {st for p in tree if p.endswith(WEIGHT_SUFFIXES) and (st := stage_of(p))}
    default = (manifest.get("sets") or {}).get("default") or []
    out: dict[str, list[str]] = {}
    for p, e in tree.items():
        exp = experiment_of(p)
        if not exp or p.endswith(WEIGHT_SUFFIXES) or e.size > BUNDLE_MAX_MB * 1e6 or any(covers(d, p) for d in default):
            continue
        parent, name = p.rsplit("/", 1)
        if stage_of(p) in adapters or (parent in adapters and name in ("stack.json", "train_stats.json")):
            continue
        out.setdefault(exp, []).append(p)
    return out


def running_experiments() -> set[str]:
    """IDs in plan.md rows whose status is running or queued (lower case, e.g. {'e52'})."""
    plan = ROOT / "notes/plan.md"
    rows = plan.read_text().splitlines() if plan.exists() else []
    return {m.lower() for r in rows if r.startswith("|") and re.search(r"\*\*(?:[^*|]*, )?(running|queued)\b", r)
            for m in re.findall(r"\[([A-Z]\d+)\]", r)}


def pack(exp: str, todo: list[str], tree: dict, head: str, tmp: Path) -> tuple[Path, dict]:
    """Write one experiment's tar; returns it and path -> [size, sha256] of what it holds."""
    import io
    from concurrent.futures import ThreadPoolExecutor
    tar_path, new_tar, sums = f"runs/_bundles/{exp}.tar.gz", tmp / f"{exp}.tar.gz", {}

    def read(p: str) -> bytes:  # the laptop's copy when it is byte-identical to HF's, else HF's
        local = ROOT / p
        data = local.read_bytes() if local.is_file() and local.stat().st_size == tree[p].size else b""
        if not same_as_remote(data, tree[p]):
            data = Path(hf_hub_download(REPO, p, revision=head)).read_bytes()
            if not same_as_remote(data, tree[p]):
                raise RuntimeError(f"{p}: the downloaded copy does not match HF's hash")
        return data

    def add(tf, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
        sums[name] = [len(data), hashlib.sha256(data).hexdigest()]

    with tarfile.open(new_tar, "w:gz", compresslevel=6) as tf, ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 32):
            for p, data in zip(todo[i:i + 32], ex.map(read, todo[i:i + 32])):
                add(tf, p, data)
        if tar_path in tree:  # an earlier bundle: keep its files, except those pushed again since
            with tarfile.open(hf_hub_download(REPO, tar_path, revision=head), "r:gz") as old:
                for m in old:
                    if m.isfile() and m.name not in sums:
                        add(tf, m.name, old.extractfile(m).read())
    return new_tar, sums


def check_tar(exp: str, loose: set[str], sums: dict, tree: dict, revision: str) -> None:
    """Download an uploaded bundle and compare every file in it with what was packed and with HF's loose copy."""
    seen = {}
    with tarfile.open(hf_hub_download(REPO, f"runs/_bundles/{exp}.tar.gz", revision=revision), "r:gz") as tf:
        for m in tf:
            data = tf.extractfile(m).read()
            seen[m.name] = [len(data), hashlib.sha256(data).hexdigest()]
            if m.name in loose and not same_as_remote(data, tree[m.name]):
                raise RuntimeError(f"{m.name}: differs in the uploaded bundle; nothing deleted")
    if seen != sums or not loose <= seen.keys():
        raise RuntimeError(f"{exp}: the uploaded bundle does not hold what was packed; nothing deleted")


def bundle_batch(api: HfApi, exps: list[str], tmp: Path) -> int:
    """Pack some experiments, upload them in one commit, check the uploaded tars, then delete the loose copies in a
    second commit. Returns the number removed. Raises before deleting anything if any check fails."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    head = api.model_info(REPO).sha
    tree = remote_tree(api)
    cand = bundle_candidates(tree, load_manifest())
    todo = {e: sorted(cand[e]) for e in exps if cand.get(e)}
    if not todo:
        return 0
    index, files = hub_json(BUNDLE_INDEX, revision=head), hub_json(BUNDLE_FILES, revision=head)
    if not index and any(p.startswith("runs/_bundles/") for p in tree):
        raise RuntimeError("bundles exist but their index is missing")
    with ThreadPoolExecutor(4) as ex:
        packed = dict(zip(todo, ex.map(lambda e: pack(e, todo[e], tree, head, tmp), todo)))
        for e, (_, sums) in packed.items():
            index.update({n.split("/")[1]: f"runs/_bundles/{e}.tar.gz" for n in sums})
            files.update(sums)
        # parent_commit: refused if anyone pushed since `head`, so a concurrent push cannot be overwritten
        n = sum(map(len, todo.values()))
        label = f"{', '.join(todo)}" if len(todo) < 6 else f"{len(todo)} experiments"
        done = api.create_commit(REPO, parent_commit=head, commit_message=f"bundle {label}: {n} files", operations=[
            *(CommitOperationAdd(f"runs/_bundles/{e}.tar.gz", str(tar)) for e, (tar, _) in packed.items()),
            CommitOperationAdd(BUNDLE_INDEX, json.dumps(dict(sorted(index.items())), indent=0).encode()),
            CommitOperationAdd(BUNDLE_FILES, json.dumps(dict(sorted(files.items())), indent=0).encode())])
        list(ex.map(lambda e: check_tar(e, set(todo[e]), packed[e][1], tree, done.oid), todo))
    api.create_commit(REPO, parent_commit=done.oid, commit_message=f"bundle {label}: remove {n} loose copies",
                      operations=[CommitOperationDelete(p) for ps in todo.values() for p in ps])
    return n


def cmd_bundle(api: HfApi, args) -> None:
    """Pack finished experiments' small files into runs/_bundles/<experiment>.tar.gz and delete the loose copies.

    HF caps a repo at 20,000 files (notes/storage.md §1). Order per experiment: pack from copies whose hash matches
    HF's, upload, download the tar again and check every file in it, only then delete. `pull` reads bundles, loose
    files win over bundled ones, and `results` can still add to a bundled run dir: bundling again merges. History is
    not squashed, so deleted files can be restored."""
    from huggingface_hub.utils import HfHubHTTPError
    tree = remote_tree(api)
    cand, running = bundle_candidates(tree, load_manifest()), running_experiments()
    names = sorted(e for e in cand if e not in running) if args.all else args.names
    if not names:
        for e in sorted(cand, key=lambda e: -len(cand[e])):
            print(f"{len(cand[e]):6d}  {e}" + ("  (running: plan.md)" if e in running else ""))
        n = sum(map(len, cand.values()))
        print(f"{len(tree)} files on HF (limit {FILE_LIMIT}); bundling everything leaves about {len(tree) - n + len(cand)}")
        return
    if bad := [e for e in names if e not in cand]:
        sys.exit(f"nothing loose to bundle for: {', '.join(bad)} (run `bundle` with no names for the list)")
    if busy := [e for e in names if e in running and not args.force]:
        sys.exit(f"plan.md lists as running: {', '.join(busy)} (--force to bundle anyway)")
    n = sum(len(cand[e]) for e in names)
    print(f"{n} files in {len(names)} experiments -> {len(names)} tars; HF {len(tree)} -> about {len(tree) - n + len(names)} files")
    if not args.yes:
        print("dry run: nothing changed (add --yes)")
        return
    batches, gb = [[]], 0.0  # up to 1 GB (before compression) or 25 experiments a commit
    for e in names:
        size = sum(tree[p].size for p in cand[e]) / 1e9
        if batches[-1] and (gb + size > 1 or len(batches[-1]) >= 25):
            batches.append([])
            gb = 0.0
        batches[-1].append(e)
        gb += size
    for i, batch in enumerate(batches, 1):
        for attempt in range(4):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    k = bundle_batch(api, batch, Path(tmp))
                break
            except HfHubHTTPError as err:  # 409 / 412: someone pushed in between; start this batch again
                if getattr(err.response, "status_code", None) not in (409, 412) or attempt == 3:
                    raise
                print("    another push came first, retrying", flush=True)
        print(f"[{i}/{len(batches)}] {' '.join(batch)}: {k} files bundled, checked, loose copies deleted", flush=True)
    print(f"HF now holds {len(remote_tree(api))} files. Record it in notes/storage.md §3.")


def cmd_usage(api: HfApi, args) -> None:
    used = used_gb(api)
    n = len(remote_tree(api))
    print(f"{n} files of HF's {FILE_LIMIT} limit" + (
        f"\nTOO MANY FILES (over {FILES_WARN}): run `artifacts.py bundle --all`, then with --yes "
        "(notes/storage.md §1)" if n > FILES_WARN else ""))
    print(f"{REPO}: {used:.1f} GB counted against the {QUOTA_GB} GB quota (history included); "
          f"pushes stop at {args.max:g} GB")
    if args.need:
        print(f"this push: {args.need:.1f} GB -> {used + args.need:.1f} GB")
    if used + args.need > args.max:
        print("NO ROOM: run `artifacts.py audit` and free space (prune unpinned weights; notes/storage.md §4)",
              file=sys.stderr)
        sys.exit(3)


def cmd_audit(api: HfApi, args) -> None:
    """Sort every adapter stage HF or this machine holds into: kept, pinned (by which plan item), or candidate."""
    man = load_manifest()
    remote, local = remote_stages(api), local_stages()
    print(f"HF: {used_gb(api):.1f} GB used of {QUOTA_GB} (current weight files {sum(remote.values()):.1f} GB)\n")

    def by_run(stages):
        runs: dict[str, list[str]] = {}
        for st in stages:
            runs.setdefault("/".join(st.split("/")[:2]), []).append(st.split("/", 2)[2])
        return runs

    missing = [st for st in local if st not in remote and needed_by(st, man)]
    print(f"1. Needed but not on HF ({len(missing)} stages, {sum(local[s] for s in missing):.1f} GB; "
          "push with `artifacts.py offload <run>`, which verifies by sha256):")
    for run, sts in sorted(by_run(missing).items()):
        print(f"   {run}  [{', '.join(sorted(sts))}]  {', '.join(needed_by(run + '/' + sts[0], man))}")
    for item, pin in (man.get("pins") or {}).items():  # pinned paths that exist nowhere this script can see
        for p in pin.get("paths") or []:
            if not any(covers(p, st) for st in list(remote) + list(local)):
                print(f"   NOWHERE: {p} (pinned by {item}): re-run it or fix the pin")

    cand = {st: gb for st, gb in remote.items() if not needed_by(st, man)}
    print(f"\n2. On HF, neither kept nor pinned: deletion candidates ({len(cand)} stages, {sum(cand.values()):.1f} GB):")
    starts = {"/".join(st.split("/")[:2]) for st in remote if st.endswith("/align")}
    for run, sts in sorted(by_run(cand).items(), key=lambda kv: -sum(cand[kv[0] + "/" + s] for s in kv[1])):
        gb = sum(cand[run + "/" + s] for s in sts)
        on_laptop = all((run + "/" + s) in local for s in sts)
        print(f"   {gb:5.2f} GB  {run}  [{', '.join(sorted(sts))}]" + ("  (copy here)" if on_laptop else ""))
    if args.verbose:
        kept = {st: needed_by(st, man) for st in remote if needed_by(st, man)}
        print(f"\n3. On HF and needed ({len(kept)} stages, {sum(remote[s] for s in kept):.1f} GB):")
        for st, why in sorted(kept.items()):
            print(f"   {remote[st]:5.2f} GB  {st}  {', '.join(why)}")
    print(f"\n({len(starts)} runs on HF hold an align stage; a curve whose starting adapter is kept re-runs from it "
          "in 12-25 GPU minutes)")


def cmd_prune(api: HfApi, args) -> None:
    """Delete the adapter weights under the given run/stage paths from HF, then free the space (storage.md §4)."""
    from huggingface_hub import CommitOperationDelete
    man = load_manifest()
    files, blocked = [], []
    for e in api.list_repo_tree(REPO, recursive=True):
        st = getattr(e, "size", None) and stage_of(e.path)
        if not st or not e.path.endswith(WEIGHT_SUFFIXES) or not any(covers(p, st) for p in args.paths):
            continue
        (blocked if needed_by(st, man) and not args.force else files).append((e.path, e.size or 0))
    for f, _ in blocked:
        print(f"   kept (keep/pinned; --force overrides): {f}")
    gb = sum(s for _, s in files) / 1e9
    print(f"{len(files)} weight files, {gb:.1f} GB to delete from {REPO}")
    for f, _ in files:
        print(f"   {f}" + ("  (local copy)" if (ROOT / f).exists() else "  (NO local copy: gone for good)"))
    if not files or not args.yes:
        print("dry run: nothing deleted (add --yes; it also squashes the repo history, which cannot be undone)")
        return
    before = used_gb(api)
    api.create_commit(REPO, operations=[CommitOperationDelete(f) for f, _ in files],
                      commit_message=f"prune {len(files)} weight files ({gb:.1f} GB)")
    api.super_squash_history(REPO)
    gone = {f for f, _ in files}
    live = {getattr(e, "lfs", None) and e.lfs.sha256 for e in api.list_repo_tree(REPO, recursive=True)}
    orphans = [x for x in api.list_lfs_files(REPO) if x.filename in gone and x.file_oid not in live]
    if orphans:
        api.permanently_delete_lfs_files(REPO, orphans)
    print(f"deleted; {len(orphans)} orphaned LFS objects purged; used {before:.1f} -> {used_gb(api):.1f} GB "
          "(the figure can lag a few minutes). Record it in notes/storage.md §3.")


def cmd_list(api: HfApi, _args) -> None:
    files = api.list_repo_files(REPO)
    tops: dict[str, int] = {}
    for f in files:
        parts = f.split("/")
        key = "/".join(parts[:2]) if len(parts) > 2 else f
        tops[key] = tops.get(key, 0) + 1
    for k in sorted(tops):
        print(f"{tops[k]:5d}  {k}")
    print(f"\nrepo size (current files; history can add more): {repo_gb(api):.1f} GB of the {QUOTA_GB} GB quota")
    print("\nsets (artifacts.yaml):")
    for name, paths in load_sets().items():
        print(f"  {name}: {', '.join(paths)}")


def pull_bundled(paths: list[str], loose: set[str] = frozenset()) -> list[str]:
    """Extract the requested runs/<run>[/...] paths that live in a bundle tar; returns the paths found there.
    ``loose``: files HF also holds outside a bundle (pushed since); those are newer, so the bundled copy is skipped."""
    want = [p for p in paths if p.startswith("runs/") and p.count("/") >= 1]
    index = hub_json(BUNDLE_INDEX) if want else {}
    by_tar: dict[str, list[str]] = {}
    for p in want:
        if (tar := index.get(p.split("/")[1])):
            by_tar.setdefault(tar, []).append(p)
    for tar, ps in by_tar.items():
        with tarfile.open(hf_hub_download(REPO, tar), "r:gz") as tf:
            for m in tf:
                name = m.name
                if not m.isfile() or ".." in name.split("/") or not name.startswith("runs/") or name in loose:
                    continue
                if any(name == p or name.startswith(p + "/") for p in ps):
                    dest = ROOT / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tf.extractfile(m).read())
    return [p for ps in by_tar.values() for p in ps]


def cmd_pull(api: HfApi, args) -> None:
    paths = None if args.all else resolve(args.names or ["default"])
    allow = None if paths is None else [q for p in paths for q in (p, f"{p}/*")]
    snapshot_download(REPO, allow_patterns=allow, local_dir=ROOT, max_workers=8)
    in_bundles = [f"runs/{r}" for r in hub_json(BUNDLE_INDEX)] if paths is None else paths
    bundled = pull_bundled(in_bundles, set(api.list_repo_files(REPO)))
    print(f"pulled {'everything' if paths is None else ', '.join(paths)} from {REPO}"
          + (f" ({len(bundled)} from bundle tars)" if bundled else ""))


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
                              ignore_patterns=PUSH_IGNORE,
                              commit_message=f"push {p}")
        print(f"pushed {p} -> {REPO}/{p}")
    print("(add new runs to a set in artifacts.yaml if other sessions should pull them by name)")


def cmd_results(api: HfApi, args) -> None:
    """Push everything under the given dirs except adapter weights (samples, judge scores, metrics, logs, configs).

    Safe to re-run (unchanged files are not committed again), so a pod or a cloud session can call it after every
    job; files already in a bundle are not pushed again unless they changed. Commits hold at most --max-files files
    (HF caps commit size and rate). Adapter weights go with `push --weights-only` or `offload`."""
    import fnmatch

    from huggingface_hub import CommitOperationAdd
    only_check = getattr(args, "check", False)
    if not only_check:
        api.create_repo(REPO, private=True, exist_ok=True)
    paths: list[str] = []
    for p in resolve(args.names or ["runs"]):
        local = ROOT / p
        if not local.exists():
            sys.exit(f"no such path: {p}")
        paths.extend(str(q.relative_to(ROOT)) for q in sorted(local.iterdir())) if p == "runs" else paths.append(p)
    # Run dirs removed from HF on purpose (artifacts.yaml `results_skip`), so a full `results` does not re-push them.
    skip = load_manifest().get("results_skip") or []
    paths = [p for p in paths if not any(covers(g, p) for g in skip)]

    tree, in_tar = remote_tree(api), hub_json(BUNDLE_FILES)

    def new_files(p: str) -> list[str]:
        """Files under p that HF holds neither loose nor in a bundle (or holds in another version)."""
        local, out = ROOT / p, []
        for q in [local] if local.is_file() else sorted(q for q in local.rglob("*") if q.is_file()):
            rel, size = str(q.relative_to(ROOT)), q.stat().st_size
            if any(fnmatch.fnmatch(rel, g) for g in RESULTS_IGNORE):
                continue
            if rel in tree:  # the loose copy is the current one
                if tree[rel].size == size and same_as_remote(q.read_bytes(), tree[rel]):
                    continue
            elif rel in in_tar and in_tar[rel][0] == size and in_tar[rel][1] == sha256(q):
                continue
            out.append(rel)
        return out

    todo = [f for p in paths for f in new_files(p)]
    if only_check:
        print(f"{len(paths)} paths: {len(todo)} result files not on HF, or different there")
        for f in todo[:20]:
            print(f"  NOT ON HF: {f}")
        sys.exit(1 if todo else 0)
    if (n := len(tree) + sum(f not in tree for f in todo)) > FILES_STOP and any(f not in tree for f in todo):
        sys.exit(f"HF would hold {n} files (stop at {FILES_STOP}, HF's limit is {FILE_LIMIT}); nothing pushed. Run "
                 "`artifacts.py bundle --all --yes`, then this again (notes/storage.md §1)")
    chunks = [todo[i:i + args.max_files] for i in range(0, len(todo), args.max_files)]
    for i, chunk in enumerate(chunks, 1):
        runs = sorted({"/".join(f.split("/")[:2]) for f in chunk})
        api.create_commit(REPO, operations=[CommitOperationAdd(f, str(ROOT / f)) for f in chunk],
                          commit_message=f"results: {runs[0]}" + (f" (+{len(runs) - 1})" if len(runs) > 1 else ""))
        print(f"[{i}/{len(chunks)}] pushed {len(chunk)} files of {len(runs)} paths ({runs[0]} ...)", flush=True)
    print(f"done: results under {len(paths)} paths -> {REPO} (adapter weights excluded)")


def cmd_verify(api: HfApi, args) -> None:
    paths = resolve(args.names)
    files = local_weights(paths)
    ok, bad = check(api, files)
    print(f"{len(paths)} dirs, {len(files)} local weight files: {len(ok)} identical on HF, {len(bad)} not")
    for f in bad:
        print(f"  NOT ON HF: {f}")
    if bad:
        sys.exit(1)   # self_remove.sh keeps the pod on it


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
                          ignore_patterns=PUSH_IGNORE, commit_message=f"offload {run}")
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
    r.add_argument("--check", action="store_true", help="push nothing; exit 1 if HF lacks a file or holds another version")
    u = sub.add_parser("usage", help="storage counted against the quota; exit 3 if used + --need > --max")
    u.add_argument("--need", type=float, default=0.0, help="GB about to be pushed")
    u.add_argument("--max", type=float, default=SAFE_MAX_GB)
    a = sub.add_parser("audit", help="kept / pinned / candidate weights (artifacts.yaml keep + pins)")
    a.add_argument("-v", "--verbose", action="store_true", help="also list what HF holds and why")
    d = sub.add_parser("prune", help="delete weights under run/stage paths from HF, squash, purge (dry run default)")
    d.add_argument("paths", nargs="+")
    d.add_argument("--yes", action="store_true")
    d.add_argument("--force", action="store_true", help="also delete kept / pinned weights")
    b = sub.add_parser("bundle", help="pack experiments' small files into one tar each (HF's file limit); dry run default")
    b.add_argument("names", nargs="*", help="experiment IDs such as e42; none = list them")
    b.add_argument("--all", action="store_true", help="every experiment plan.md does not list as running")
    b.add_argument("--yes", action="store_true")
    b.add_argument("--force", action="store_true", help="also a running experiment")
    args = ap.parse_args()
    cmds = {"list": cmd_list, "pull": cmd_pull, "push": cmd_push, "offload": cmd_offload, "verify": cmd_verify,
            "results": cmd_results, "usage": cmd_usage, "audit": cmd_audit, "prune": cmd_prune, "bundle": cmd_bundle}
    cmds[args.cmd](HfApi(), args)


if __name__ == "__main__":
    main()
