"""sal/provenance.py: what every run and analysis script records next to its output."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from sal import provenance as prov

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def dirty(monkeypatch):
    monkeypatch.setattr(prov, "code_state", lambda: ({"commit": "abc123", "dirty": True, "changed_files": ["x.py"]},
                                                     "diff --git a/x.py b/x.py\n+change\n"))


def _lines(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines()]


def test_record_file_output_goes_to_parent(tmp_path, dirty):
    out = tmp_path / "res" / "base.json"
    prov.record(out, kind="script", args={"layer": 18})
    (rec,) = _lines(tmp_path / "res" / "provenance.jsonl")
    assert rec["commit"] == "abc123" and rec["dirty"] and rec["out"] == str(out)
    assert rec["args"] == {"layer": 18} and "packages" in rec and rec["argv"]
    patch = tmp_path / "res" / rec["patch"]
    assert patch.read_text().startswith("diff --git")


def test_record_dir_output_appends(tmp_path, dirty):
    d = tmp_path / "runs" / "e31_a16_L18"  # no suffix: a directory, created
    prov.record(d, kind="a")
    prov.record(d, kind="b")
    assert [r["kind"] for r in _lines(d / "provenance.jsonl")] == ["a", "b"]
    assert len(list(d.glob("provenance-*.patch"))) == 1  # same diff saved once


def test_clean_tree_saves_no_patch(tmp_path, monkeypatch):
    monkeypatch.setattr(prov, "code_state", lambda: ({"commit": "abc", "dirty": False, "changed_files": []}, ""))
    rec = prov.write_run(tmp_path)
    saved = json.loads((tmp_path / "provenance.json").read_text())
    assert saved["commit"] == "abc" and saved["dirty"] is False and saved["patch"] is None and rec
    assert not list(tmp_path.glob("*.patch"))


def test_run_record_lists_all_packages(tmp_path, dirty):
    prov.write_run(tmp_path)
    pk = json.loads((tmp_path / "provenance.json").read_text())["all_packages"]
    assert any(p.lower().startswith("transformers==") for p in pk)


def test_env_allowlist_skips_secrets(monkeypatch):
    monkeypatch.setenv("SAL_MODEL", "unsloth/Llama-3.1-8B-Instruct")
    monkeypatch.setenv("PFX", "e31")
    monkeypatch.setenv("SAL_HF_TOKEN", "hf_secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    env = prov._env()
    assert env["SAL_MODEL"] == "unsloth/Llama-3.1-8B-Instruct" and env["PFX"] == "e31"
    assert "SAL_HF_TOKEN" not in env and "ANTHROPIC_API_KEY" not in env


def test_record_args_prefers_mode_dir_over_default_out(tmp_path, dirty):
    a = argparse.Namespace(out=str(tmp_path / "default_out"), judge=str(tmp_path / "judged_dir"), layer=3)
    prov.record_args(a)
    assert (tmp_path / "judged_dir" / "provenance.jsonl").exists()
    assert not (tmp_path / "default_out").exists()


def test_record_args_list_records_each(tmp_path, dirty):
    dirs = [str(tmp_path / "a"), str(tmp_path / "b")]
    prov.record_args(argparse.Namespace(dirs=dirs), out=dirs)
    assert all((Path(d) / "provenance.jsonl").exists() for d in dirs)


def test_recording_never_raises(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("no git")
    monkeypatch.setattr(prov, "code_state", boom)
    assert prov.record(tmp_path / "x.json") == {}
    assert prov.write_run(tmp_path) == {}


def test_real_repo_state_has_commit():
    info, _ = prov.code_state()
    assert len(info["commit"]) == 40 and isinstance(info["dirty"], bool)


def test_scripts_shim_works_without_sal_installed(tmp_path):
    """scripts/_prov.py finds src/ by itself, so a script run with any Python records its provenance."""
    out = tmp_path / "o.json"
    code = ("import sys, argparse; sys.path.insert(0, 'scripts'); import _prov; "
            f"_prov.record(argparse.Namespace(out={str(out)!r}, n=5))")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    (rec,) = _lines(tmp_path / "provenance.jsonl")
    assert rec["kind"] == "script" and rec["args"]["n"] == 5 and rec["commit"]


def test_every_output_script_is_wired():
    """Analysis scripts with an --out option record provenance right after parse_args()."""
    exempt = {"artifacts.py", "gemini_review.py", "vast_offers.py"}
    missing = []
    for p in sorted((ROOT / "scripts").glob("*.py")):
        s = p.read_text()
        if p.name in exempt or '"--out"' not in s:
            continue
        if "_prov.record(" not in s:
            missing.append(p.name)
    assert not missing, f"scripts writing --out without provenance: {missing}"


def test_input_files_hashes_what_a_config_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "d").mkdir()
    (tmp_path / "d/rows.jsonl").write_text("{}\n")
    cfg = {"stages": [{"data": {"sft": {"components": [{"source": {"path": "d/rows.jsonl"}}]}}, "init": "d"}],
           "eval": {"judge": {"cache_path": "d/rows2.jsonl"}}, "name": "x", "text": "a / b"}
    (tmp_path / "d/rows2.jsonl").write_text("x")
    assert prov.input_files(cfg) == {"d/rows.jsonl": {
        "bytes": 3, "sha256": "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356"}}


def test_record_with_a_config_adds_its_inputs(tmp_path, dirty):
    rec = prov.record(tmp_path / "o.json", kind="eval", config={"q": "data/questions/judges.yaml"})
    assert list(rec["inputs"]) == ["data/questions/judges.yaml"]


def test_a_run_records_its_config_and_inputs(tmp_path):
    """`sal run` up to the first stage (none here, so no model): config.yaml, and provenance.json with input hashes."""
    from sal.config import ExperimentCfg, load_yaml_config
    from sal.train.stages import run_experiment

    exp = load_yaml_config(ROOT / "configs/smoke.yaml", ExperimentCfg, [f"output_root={tmp_path}", "stages=[]"])
    run = run_experiment(exp, judge=False)
    rec = json.loads((run / "provenance.json").read_text())
    assert load_yaml_config(run / "config.yaml", ExperimentCfg) == exp  # the saved config is enough to run it again
    assert rec["kind"] == "run" and len(rec["inputs"]["data/questions/judges.yaml"]["sha256"]) == 64
