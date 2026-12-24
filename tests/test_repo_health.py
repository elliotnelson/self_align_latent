"""Every config loads, every job script parses, and every config a job names exists. No model, a few seconds.

A renamed config field or a deleted file otherwise shows up on a rented pod, or the day somebody reruns an old experiment.
"""
import re
import subprocess

import pytest
from conftest import ROOT

from sal import provenance
from sal.config import DistillCfg, ExperimentCfg, ProbeCfg, load_yaml_config

CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))
JOBS = sorted((ROOT / "scripts" / "jobs").iterdir())
# task lines of scripts/jobs/e3f.sh that name a config, and the word it is
TASK_CONFIG = re.compile(r"^(?:\w+=\S+\s+)*(?:arm\s+\S+|evalc\s+\S+)\s+([\w-]+)")


def test_every_config_loads():
    bad = []
    for p in CONFIGS:
        errors = []
        for cls in (ExperimentCfg, DistillCfg, ProbeCfg):
            try:
                load_yaml_config(p, cls)
                break
            except Exception as e:
                errors.append(f"{cls.__name__}: {e}")
        else:
            bad.append(f"{p.relative_to(ROOT)}: " + "; ".join(errors))
    assert not bad, "configs that no longer load:\n" + "\n".join(bad)


def test_shell_scripts_parse():
    files = [str(p) for p in sorted((ROOT / "scripts").rglob("*.sh"))]
    bad = [r.stderr for f in files if (r := subprocess.run(["bash", "-n", f], capture_output=True, text=True)).returncode]
    assert not bad, "\n".join(bad)


def test_jobs_name_existing_configs():
    have, missing = {p.stem for p in CONFIGS}, []
    for f in JOBS:
        for line in f.read_text().splitlines():
            line = line.strip()
            if line.startswith("#"):
                continue
            names = re.findall(r"configs/([\w-]+)\.yaml", line)
            if f.suffix == ".tasks" and (m := TASK_CONFIG.match(line)):
                names.append(m.group(1))
            missing += [f"{f.name}: {n}" for n in names if n not in have]
    assert not missing, f"job scripts name configs that do not exist: {missing}"


def test_job_settings_are_recorded(monkeypatch):
    """A setting given to a job script on its command line reaches provenance.json without being listed anywhere."""
    names = provenance.job_script_vars()
    assert {"E64_ARMS", "WPG", "GPUS", "EPOCHS"} <= names and not any("TOKEN" in n or "KEY" in n for n in names)
    monkeypatch.setenv("WPG", "2")
    assert provenance._env()["WPG"] == "2"


@pytest.mark.parametrize("line, config", [("arm x_s0 e10_repair seed=1", "e10_repair"), ("NOCURVE=1 arm x e4 a=b", "e4"),
                                          ("evalc n e10_elicit runs/a/align", "e10_elicit"), ("curve n runs/a/align", None)])
def test_task_line_pattern(line, config):
    m = TASK_CONFIG.match(line)
    assert (m.group(1) if m else None) == config
