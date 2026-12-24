"""Provenance: what produced an output, so any run or script result can be reproduced.

Every ``sal`` command and every analysis script under ``scripts/`` records, next to its output:

- the code: git commit, whether the tree was dirty, the changed files, and (when dirty) the uncommitted diff of
  tracked files, saved as ``provenance-<sha8>.patch`` beside the record (untracked files are named, not saved);
- the invocation: ``sys.argv``, working directory, the parsed arguments (scripts) or resolved config (sal commands),
  and the job-script environment variables that change behavior (allowlist below; never secrets);
- the environment: Python, package versions, CUDA and GPU names, host, UTC time;
- the inputs: size and SHA-256 of every file the resolved config names (training rows, contrast texts, probe sets). Job
  scripts rewrite some files under data/generated/ in place, so the path alone does not say what a run read.

Training runs write it once as ``<run>/provenance.json`` (the keys ``commit`` / ``dirty`` stay where older tools
read them). Everything else appends one JSON line per invocation to ``provenance.jsonl`` in the output's directory
(a file output's parent, or the output directory itself), so several scripts or repeated calls writing into one
directory each keep their own record. Recording never raises: a failure to collect a field is written as an error
string, not allowed to stop an experiment.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

PACKAGES = ("torch", "transformers", "peft", "accelerate", "vllm", "bitsandbytes", "datasets", "numpy",
            "anthropic", "pyreft", "safetensors", "tokenizers")
# Environment variables that change what a job does; values only, never secrets. Every variable a job script reads as
# ``${NAME:-default}`` is recorded without being listed (``job_script_vars``); this list is for the ones read another way.
ENV_EXACT = ("PFX", "CURVE", "NOCURVE", "NOSTART", "INIT", "ACT_LAYERS", "ARTIFACTS", "BACKEND", "E1_KL", "TRACK",
             "TRACK_ARGS", "TRACK_SAVE", "JUDGE_ON_POD", "PUSH_WEIGHTS", "CUDA_VISIBLE_DEVICES", "RUNPOD_POD_ID",
             "VAST_CONTAINERLABEL", "VLLM_SPEC", "INSTALL_VLLM", "HF_HUB_OFFLINE", "UV_CONSTRAINT")
ENV_PREFIXES = ("SAL_",)
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CRED")


def _git(*args: str, cwd: Optional[Path] = None) -> str:
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL, cwd=cwd)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def code_state() -> tuple[dict, str]:
    """(record, diff of tracked files against HEAD; '' when clean or unknown)."""
    root = _repo_root()
    try:
        commit = _git("rev-parse", "HEAD", cwd=root).strip()
        status = _git("status", "--porcelain", cwd=root)
        changed = [l[3:] for l in status.splitlines() if l.strip()]
        diff = _git("diff", "HEAD", "--binary", cwd=root) if changed else ""
        return {"commit": commit, "dirty": bool(changed), "changed_files": changed}, diff
    except Exception:
        pass
    # scripts/sync_to_pod.sh route (no .git on the pod): the commit and status it recorded
    info: dict = {}
    sc, sd = root / ".synced_commit", root / ".synced_dirty"
    if sc.exists():
        info["commit"] = sc.read_text().strip()
        status = sd.read_text() if sd.exists() else ""
        info["dirty"] = bool(status.strip())
        info["changed_files"] = [l[3:] for l in status.splitlines() if l.strip()]
        info["source"] = ".synced_commit"
    else:
        info["commit"] = None
        info["error"] = "no git checkout and no .synced_commit"
    return info, ""


_JOB_VAR_RE = re.compile(r"\$\{([A-Z][A-Z0-9_]*):?[-=?+]")


def job_script_vars(root: Optional[Path] = None) -> set[str]:
    """Names the job scripts read with a default or as required (``${ARMS:-...}``, ``${X:?...}``), secrets left out."""
    names: set[str] = set()
    for f in sorted(((root or _repo_root()) / "scripts" / "jobs").glob("*.sh")):
        names.update(_JOB_VAR_RE.findall(f.read_text(errors="replace")))
    return {n for n in names if not any(m in n for m in _SECRET_MARKERS)}


def _env() -> dict:
    try:
        exact = set(ENV_EXACT) | job_script_vars()
    except Exception:  # e.g. an installed package without the scripts/ folder
        exact = set(ENV_EXACT)
    out = {}
    for k, v in os.environ.items():
        if k in exact or (k.startswith(ENV_PREFIXES) and not any(m in k.upper() for m in _SECRET_MARKERS)):
            out[k] = v
    return dict(sorted(out.items()))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


_NOT_INPUTS = ("cache_path", "out_path")  # config fields that name a file the command writes, not one it reads


def input_files(config: Any) -> dict[str, dict]:
    """{path: {bytes, sha256}} of every existing file named by a string anywhere in a resolved config (a dict).
    Weights are left out: a stage's ``init`` names a directory, which is dated and never rewritten. Never raises."""
    found: dict[str, dict] = {}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in _NOT_INPUTS:
                    walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, str) and "/" in x and len(x) < 500 and "\n" not in x and x not in found:
            try:
                if os.path.isfile(x):
                    found[x] = {"bytes": os.path.getsize(x), "sha256": file_sha256(x)}
            except (OSError, ValueError) as e:
                found[x] = {"error": str(e)}

    walk(config)
    return dict(sorted(found.items()))


def _packages() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
        except Exception as e:  # pragma: no cover
            out[p] = f"error: {e}"
    return out


def _all_packages() -> list[str]:
    """Every installed distribution as name==version (a few KB; training runs only). Of a package installed twice (the
    image's system copy under a newer one) only the copy Python imports, the first on the path."""
    try:
        seen: dict[str, str] = {}
        for d in metadata.distributions():
            name = d.metadata["Name"]
            seen.setdefault(re.sub(r"[-_.]+", "-", str(name)).lower(), f"{name}=={d.version}")
        return sorted(seen.values(), key=str.lower)
    except Exception as e:
        return [f"error: {e}"]


def _hardware() -> dict:
    """CUDA build and GPU names without initializing CUDA here (that would break vLLM's forked workers):
    torch.version only if the caller already imported torch, GPUs from nvidia-smi."""
    hw: dict = {}
    torch = sys.modules.get("torch")
    if torch is not None:
        hw["torch_cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        names = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                        text=True, stderr=subprocess.DEVNULL, timeout=10)
        hw["gpus"] = [l.strip() for l in names.splitlines() if l.strip()]
    except Exception:
        pass
    if "gpus" not in hw:
        hw["machine"] = platform.machine()
    return hw


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def collect(**extra: Any) -> tuple[dict, str]:
    """(record, diff). ``extra`` (e.g. args=..., config=..., kind=...) is merged into the record."""
    code, diff = code_state()
    rec = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **code,
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "env": _env(),
        "python": platform.python_version(),
        "packages": _packages(),
        "hardware": _hardware(),
        "host": socket.gethostname(),
    }
    for k, v in extra.items():
        rec[k] = _jsonable(v)
    if isinstance(rec.get("config"), dict) and "inputs" not in rec:
        rec["inputs"] = input_files(rec["config"])
    return rec, diff


def _save_diff(directory: Path, diff: str) -> Optional[str]:
    if not diff:
        return None
    name = f"provenance-{hashlib.sha256(diff.encode()).hexdigest()[:8]}.patch"
    p = directory / name
    if not p.exists():
        p.write_text(diff)
    return name


def out_dir_of(out: str | Path) -> Path:
    """The directory a record for ``out`` goes in: a file's parent, or ``out`` itself when it names a directory
    (an existing directory, or a path without a file suffix)."""
    p = Path(out)
    if p.is_dir() or (not p.exists() and not p.suffix):
        return p
    return p.parent


def write_run(run_dir: Path, **extra: Any) -> dict:
    """A training run's one-time record: ``<run_dir>/provenance.json`` (+ patch when dirty)."""
    try:
        rec, diff = collect(**extra)
        rec["all_packages"] = _all_packages()
        run_dir.mkdir(parents=True, exist_ok=True)
        rec["patch"] = _save_diff(run_dir, diff)
        (run_dir / "provenance.json").write_text(json.dumps(rec, indent=2))
        return rec
    except Exception as e:  # never stop an experiment over bookkeeping
        print(f"    WARNING: provenance not recorded in {run_dir}: {e}", file=sys.stderr, flush=True)
        return {}


def record(out: str | Path, **extra: Any) -> dict:
    """Append one record for an output (file or directory) to ``provenance.jsonl`` in its directory."""
    try:
        d = out_dir_of(out)
        d.mkdir(parents=True, exist_ok=True)
        rec, diff = collect(out=str(out), **extra)
        rec["patch"] = _save_diff(d, diff)
        with open(d / "provenance.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
    except Exception as e:
        print(f"    WARNING: provenance not recorded for {out}: {e}", file=sys.stderr, flush=True)
        return {}


# argparse options that name where a script writes (first one set wins). The judge / report modes come first:
# when one is set the script writes into that directory, not into --out (which may have a default).
OUT_ARGS = ("judge", "report", "report_frames", "scale_report", "out", "out_dir")


def record_args(a: Any, out: str | Path | None = None, **extra: Any) -> dict:
    """For analysis scripts, right after ``parse_args()``: record the parsed arguments next to the output.

    The output is ``out`` if given (a list records into each), else the first of ``OUT_ARGS`` that is set (a list takes its first element).
    With no output path the record goes to ``runs/provenance.jsonl``."""
    args = vars(a) if hasattr(a, "__dict__") else dict(a)
    if out is None:
        for k in OUT_ARGS:
            v = args.get(k)
            if v:
                out = v[0] if isinstance(v, (list, tuple)) else v
                break
    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else None
    if isinstance(out, (list, tuple)):  # several output directories (e.g. a judge over many result dirs)
        recs = [record(o, kind="script", script=script, args=args, **extra) for o in out]
        return recs[0] if recs else {}
    target = out if out is not None else Path("runs")
    return record(target, kind="script", script=script, args=args, **extra)
