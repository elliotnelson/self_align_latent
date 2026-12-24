"""scripts/repro.py: the steps it prints for a run match what the run recorded."""
import json
import sys

import pytest
import yaml
from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import repro  # noqa: E402

from sal.provenance import input_files  # noqa: E402


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project folder: an organism, a repair trained on it, and the row file the repair read."""
    monkeypatch.setattr(repro, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    rows = tmp_path / "data/generated/rows.jsonl"
    rows.parent.mkdir(parents=True)
    rows.write_text("{}\n")
    org, run = tmp_path / "runs/org-20261201-000000/mixed", tmp_path / "runs/fix_s0-20261225-000000"
    org.mkdir(parents=True)
    run.mkdir(parents=True)
    (org / "stack.json").write_text(json.dumps({"stages": [{"lora": "runs/org-20261201-000000/mixed/lora"}]}))
    cfg = {"name": "fix_s0", "seed": 3, "model": {"name": "m"}, "stages": [
        {"name": "align", "init": "runs/org-20261201-000000/mixed", "data": {"sft": {"path": "data/generated/rows.jsonl"}}}],
        "eval": {"judge": {"cache_path": "data/generated/rows.jsonl"}}}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "provenance.json").write_text(json.dumps({
        "commit": "c" * 40, "dirty": False, "argv": ["/usr/local/bin/sal", "run", "configs/smoke.yaml", "name=fix_s0"],
        "env": {"E99_ARMS": "a b", "SAL_PY": "/bin/python3"}, "inputs": input_files(cfg),
        "all_packages": ["torch==2.14.0+cu130", "sal==0.1.0", "peft==0.22.0", "six==1.16.0", "six==1.17.0"]}))
    return tmp_path, run, rows


def test_run_steps(project, capsys):
    _, run, _ = project
    repro.show_run(run)
    out = capsys.readouterr().out
    assert f"REF={'c' * 40} ARTIFACTS='default runs/org-20261201-000000/mixed'" in out  # the organism, once
    assert "\n  sal run configs/smoke.yaml name=fix_s0\n" in out and "E99_ARMS='a b'" in out and "SAL_PY" not in out
    assert "data/generated/rows.jsonl: here, identical" in out and "What to know" not in out


def test_changed_and_missing_inputs_are_named(project, capsys):
    _, run, rows = project
    rows.write_text("{}\n{}\n")
    repro.show_run(run)
    assert "here, but DIFFERENT" in capsys.readouterr().out
    rows.unlink()
    repro.show_run(run)
    assert "MISSING here" in capsys.readouterr().out


def test_old_record_says_what_is_missing(project, capsys):
    _, run, _ = project
    (run / "provenance.json").write_text(json.dumps({"commit": "d" * 40, "dirty": True}))
    repro.show_run(run)
    out = capsys.readouterr().out
    assert "sal run runs/fix_s0-20261225-000000/config.yaml --skip_judge" in out
    assert "were not saved" in out and "command was not recorded" in out and "package versions were not recorded" in out


def test_pins(project, capsys):
    repro.show_pins(project[1])
    lines = [l for l in capsys.readouterr().out.splitlines() if not l.startswith("#")]
    assert lines == ["torch==2.14.0", "peft==0.22.0", "six==1.17.0"]


def test_experiment_overview(capsys):
    repro.show_experiment("E64")
    out = capsys.readouterr().out
    assert "configs/e64_repair.yaml" in out and "scripts/jobs/e64.sh" in out and "tests/test_e64.py" in out
    repro.show_experiment("E65")  # its job borrows files that carry other experiments' names
    own, borrowed = capsys.readouterr().out.split("also used by its job scripts:")
    assert "configs/e65_repair.yaml" in own
    assert all(f in borrowed for f in ("tests/test_dpo.py", "scripts/reanswer.py", "configs/e41_curve16.yaml"))


def test_a_run_without_hashes_names_its_missing_inputs():
    cfg = {"stages": [{"data": {"sft": {"source": {"path": "data/generated/not_here/rows.jsonl"}}},
                       "cache_path": "data/generated/not_here/cache.jsonl"}], "judges": "data/questions/judges.yaml"}
    assert repro.check_inputs(None, cfg) == [("data/generated/not_here/rows.jsonl", "MISSING here (no hash was recorded)")]
