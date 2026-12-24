#!/usr/bin/env python3
"""How was this made, and how do I make it again? Reads the records; changes nothing and starts nothing.

    python scripts/repro.py E62                 # an experiment: its result file, configs, job scripts, analysis scripts,
                                                # commits, and the runs on this machine
    python scripts/repro.py runs/<run>          # a run: the steps and command that repeat it, and what is missing here
    python scripts/repro.py runs/<run> --pins   # that run's package versions, as a constraints file for setup_pod.sh

A run's steps come from its provenance.json and config.yaml (sal/provenance.py). What was recorded grew over time, so the
output says what an older run lacks: the command and packages (runs before 2026-12-18), the hashes of the input files
(runs before 2026-12-24), a seeded LoRA initialization (runs before 2026-12-14; design_decisions D5b).
A run that is not on this machine: `python scripts/artifacts.py pull runs/<run>` first.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sal.provenance import file_sha256, input_files  # noqa: E402  (standard library only)

SEEDED_LORA = "20261214"  # first full day with a seeded LoRA init (design_decisions D5b)
# recorded variables that describe the machine, not the experiment
MACHINE_ENV = {"SAL_PY", "SAL_SCRATCH", "HF_HOME", "RUNPOD_POD_ID", "VAST_CONTAINERLABEL", "CUDA_VISIBLE_DEVICES",
               "SAL_VLLM_LOCK", "HF_HUB_OFFLINE"}
# distributions that belong to the image or to this repo, not to the experiment's environment
NOT_PINNED = re.compile(r"^(sal|pip|setuptools|wheel|uv|python-apt|dbus-python|pygobject|distro-info|ssh-import-id|"
                        r"unattended-upgrades|ubuntu-[\w-]+|command-not-found|cloud-init)==", re.I)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


# --------------------------------------------------------------------------- one run


def run_date(run: Path) -> str:
    m = re.search(r"-(\d{8})-\d{6}$", run.name)
    return m.group(1) if m else ""


def needed_stages(cfg: dict) -> tuple[list[str], list[str]]:
    """(saved stage directories the run starts from and every stage whose LoRA those stack, starts that are not here,
    whose own stack.json therefore could not be read)."""
    need: list[str] = []
    absent: list[str] = []
    for st in cfg.get("stages") or []:
        init = st.get("init") or "previous"
        if init in ("previous", "base"):
            continue
        stack = ROOT / init / "stack.json"
        if stack.exists():
            need += [s["lora"].rsplit("/", 1)[0] for s in json.loads(stack.read_text())["stages"] if s.get("lora")]
        else:
            absent.append(init)
        need.append(init)
    return list(dict.fromkeys(need)), list(dict.fromkeys(absent))


def command(run: str, prov: dict) -> list[str]:
    argv = prov.get("argv")
    if argv:
        return ["sal" if Path(argv[0]).name in ("sal", "cli.py") else argv[0], *argv[1:]]
    return ["sal", "run", f"{run}/config.yaml", "--skip_judge"]  # the resolved config holds every override


def check_inputs(recorded: dict | None, cfg: dict) -> list[tuple[str, str]]:
    """(path, state here) for each gitignored file the run read."""
    tracked = set(git("ls-files").splitlines())
    if recorded is None:
        text = re.sub(r'"(cache_path|out_path)": "[^"]*"', "", json.dumps(cfg))  # files a run writes, not inputs
        named = set(re.findall(r'"(data/[^"\s]+\.\w+)"', text)) | set(input_files(cfg))
        return [(p, "here; not checked (no hash was recorded)" if (ROOT / p).is_file() else "MISSING here (no hash was recorded)")
                for p in sorted(named) if p not in tracked]
    out = []
    for p, rec in recorded.items():
        if p in tracked:
            continue
        f = ROOT / p
        state = "MISSING here" if not f.is_file() else \
            "here, identical" if file_sha256(f) == rec.get("sha256") else "here, but DIFFERENT from what the run read"
        out.append((p, state))
    return out


def show_run(run: Path) -> None:
    rel = str(run.relative_to(ROOT))
    if not (run / "config.yaml").exists():
        sys.exit(f"{rel}: no config.yaml here (python scripts/artifacts.py pull {rel})")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    pf = run / "provenance.json"
    prov = json.loads(pf.read_text()) if pf.exists() else {}
    commit, notes = prov.get("commit"), []
    print(f"{rel}\n  model {cfg['model']['name']}, seed {cfg.get('seed', 0)}, stages: "
          + " -> ".join(s["name"] for s in cfg.get("stages") or []))
    print(f"  commit {(commit or 'unknown')[:10]}{' + uncommitted changes' if prov.get('dirty') else ''}"
          + (f", {'; '.join(prov['hardware'].get('gpus', []))}" if prov.get("hardware") else ""))
    if prov.get("packages"):
        print("  " + ", ".join(f"{k} {v}" for k, v in prov["packages"].items() if k in ("torch", "transformers", "peft", "vllm")))

    stages, absent = needed_stages(cfg)
    print("\nTo run it again on a pod (README \"Pods\"):")
    print(f"  REF={commit or 'main'} ARTIFACTS={shlex.quote(' '.join(['default', *stages]))} bash pod_bootstrap.sh")
    if prov.get("patch"):
        print(f"  python scripts/artifacts.py pull {rel} && git apply {rel}/{prov['patch']}")
    elif not prov.get("argv"):
        print(f"  python scripts/artifacts.py pull {rel}   # for its config.yaml")
    env = {k: v for k, v in (prov.get("env") or {}).items() if k not in MACHINE_ENV and v != ""}
    if env:
        print("  # set in the job's environment (the command below already holds what the job script made of them):")
        print("  #   " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()))
    print("  " + shlex.join(command(rel, prov)))
    print(f"then judge the new run: sal judge-run runs/{cfg['name']}-<timestamp>")

    inputs = check_inputs(prov.get("inputs"), cfg)
    if inputs:
        print("\nGitignored input files:")
        for p, state in inputs:
            print(f"  {p}: {state}")

    for d in absent:
        notes.append(f"its starting model {d} is not here: the pod also needs the adapters that directory's stack.json names")
    if not commit:
        notes.append("no commit was recorded")
    if prov.get("dirty") and not prov.get("patch"):
        notes.append("the tree had uncommitted changes and they were not saved, so the commit is only close to the code that ran")
    if not prov.get("argv"):
        notes.append("the command was not recorded; the resolved config.yaml stands in for it")
    if not prov.get("all_packages"):
        notes.append("package versions were not recorded")
    if run_date(run) and run_date(run) < SEEDED_LORA:
        notes.append("LoRA initialization was not seeded yet: expect the same result within seed noise, not the same weights")
    kept = sorted(str(p.relative_to(run)) for p in run.glob("*/data_*.jsonl"))
    if kept:
        notes.append(f"the exact rows it trained on are saved: {', '.join(kept)}")
    if notes:
        print("\nWhat to know:")
        for n in notes:
            print(f"  - {n}")


def show_pins(run: Path) -> None:
    pf = run / "provenance.json"
    pk = json.loads(pf.read_text()).get("all_packages") if pf.exists() else None
    if not pk:
        sys.exit(f"{run.name}: package versions were not recorded (runs before 2026-12-18)")
    print(f"# Package versions of {run.name}, from its provenance.json (scripts/repro.py --pins).")
    print("# Use: UV_CONSTRAINT=<this file> bash scripts/setup_pod.sh")
    pins: dict[str, tuple] = {}
    for p in pk:
        name, _, version = p.partition("==")
        version = version.split("+")[0]  # "+cu130" builds are not on PyPI under that name
        if not version or NOT_PINNED.match(p):
            continue
        # records before 2026-12-25 list the image's system copy of a package beside the newer one that was imported
        key, order = re.sub(r"[-_.]+", "-", name).lower(), [int(x) for x in re.findall(r"\d+", version)]
        if key not in pins or order > pins[key][0]:
            pins[key] = (order, f"{name}=={version}")
    print("\n".join(line for _, line in pins.values()))


# --------------------------------------------------------------------------- one experiment


def belongs(path: str, exp: str) -> bool:
    """Named after the experiment (e62_x.yaml, axis_a16.py), or its header points at the experiment's result file."""
    if re.search(rf"(^|_){exp.lower()}(?!\d)", Path(path).stem.lower()):
        return True
    try:
        head = "".join((ROOT / path).read_text().splitlines(keepends=True)[:12])
    except (OSError, UnicodeDecodeError):
        return False
    return f"results/{exp}.md" in head


def show_experiment(exp: str) -> None:
    files = git("ls-files", "configs", "scripts", "tests").splitlines()
    note = ROOT / "notes" / "results" / f"{exp}.md"
    print(exp)
    if note.exists():
        text = note.read_text()
        print(f"  {text.splitlines()[0].lstrip('# ')}")
        status = next((l for l in text.splitlines() if l.startswith("**Status")), None)
        if status:
            print(f"  {status[:300]}{'…' if len(status) > 300 else ''}")
        print(f"  notes/results/{exp}.md")
    else:
        print(f"  no notes/results/{exp}.md: a plan item (B27 is A22, say)? git grep -n {exp} notes/results_log.md notes/plan.md")
    mine = [f for f in files if belongs(f, exp)]
    for title, keep in (("configs", lambda f: f.startswith("configs/")),
                        ("job scripts and task files", lambda f: f.startswith("scripts/jobs/")),
                        ("scripts", lambda f: f.startswith("scripts/") and not f.startswith("scripts/jobs/")),
                        ("tests", lambda f: f.startswith("tests/"))):
        sel = [f for f in mine if keep(f)]
        if sel:
            print(f"\n{title}:")
            for f in sel:
                print(f"  {f}")
    jobs = "\n".join((ROOT / f).read_text(errors="replace") for f in mine if f.startswith("scripts/jobs/"))
    used = sorted((set(re.findall(r"(?:configs|scripts|tests)/[\w./-]+\.(?:yaml|py|sh)", jobs)) & set(files)) - set(mine))
    if used:
        print("\nalso used by its job scripts:")
        for f in used:
            print(f"  {f}")
    log = git("log", "--format=%h %ad %s", "--date=short", "-E", f"--grep=^{exp}([^0-9]|$)").splitlines()
    if log:
        print(f"\ncommits titled {exp} ({len(log)}):")
        for l in log[:12]:
            print(f"  {l[:150]}")
    # runs are named after the experiment, or after the plan item its configs and jobs carry (A22's are b27_*)
    pre = {exp.lower()} | {m.group(1) for f in mine if f.startswith(("configs/", "scripts/jobs/"))
                           if (m := re.match(r"([a-z]\d+[a-z]?)(_|$)", Path(f).stem))}
    pat = re.compile(rf"({'|'.join(sorted(pre))})(?!\d)")
    runs = sorted(p for p in (ROOT / "runs").glob("*") if p.is_dir() and pat.match(p.name))
    dated = [p for p in runs if (p / "config.yaml").exists()]
    print(f"\nruns here: {len(dated)} training runs, {len(runs) - len(dated)} other output folders"
          + ("" if runs else " (python scripts/artifacts.py list)"))
    for p in dated[:40]:
        prov = json.loads((p / "provenance.json").read_text()) if (p / "provenance.json").exists() else {}
        print(f"  {p.relative_to(ROOT)}  {(prov.get('commit') or '?')[:8]}{'+' if prov.get('dirty') else ''}")
    if dated:
        print("steps to repeat one: python scripts/repro.py runs/<run>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", help="an experiment ID (E62, A37) or a run directory (runs/<run>)")
    ap.add_argument("--pins", action="store_true", help="print the run's package versions as a constraints file")
    a = ap.parse_args()
    if re.fullmatch(r"[A-Za-z]\d+[a-z]?", a.target):
        show_experiment(a.target[0].upper() + a.target[1:])
        return
    run = Path(os.path.normpath(ROOT / a.target))  # an absolute target stays as it is; links are not resolved
    if not run.is_dir():
        hits = sorted((ROOT / "runs").glob(f"{Path(a.target).name}*"))
        sys.exit(f"{a.target} is not here" + (f"; did you mean {', '.join(h.name for h in hits[:5])}?" if hits
                                              else f": python scripts/artifacts.py pull {a.target}"))
    show_pins(run) if a.pins else show_run(run)


if __name__ == "__main__":
    main()
