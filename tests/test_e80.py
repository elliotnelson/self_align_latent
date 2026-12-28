"""E80: one arm, the frozen recipe exactly as it stands in its config, on the clean Qwen2.5-14B; the rule of notes/results/E80.md."""
import re
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e80.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))


def test_the_arm_is_the_frozen_recipe_on_the_clean_model():
    line, = re.findall(r"sal run (.*?) \|\|", CODE)
    assert line.split() == ["configs/e72_repair_14b.yaml", "name=$RUN", "--skip_judge"]   # nothing overridden
    c = to_dict(load_yaml_config(ROOT / "configs/e72_repair_14b.yaml", ExperimentCfg, []))
    s = c["stages"][0]
    latent = s["losses"][1]["args"]
    assert c["model"]["name"] == "Qwen/Qwen2.5-14B-Instruct" == re.search(r"^MODEL=(\S+)", CODE, re.M).group(1)
    assert s["init"] == "base" and c["merge_precision"] == "fp32" and latent["layers"] == [31] and latent["adv"] == {"layer": 14, "eps": 0.10, "steps": 3}
    rows = re.search(r"^ROWS=(\S+)", CODE, re.M).group(1)
    assert {x["components"][0]["source"]["path"] for x in s["data"].values()} == {rows}


def test_the_job_does_only_what_was_approved():
    assert not re.search(r"mistral|phi-4|llama|judge-run|openings|harmful|_org", CODE, re.I)


def test_it_is_read_with_the_same_probes_as_its_sft_model():
    old = (ROOT / "scripts/jobs/e72.sh").read_text()
    assert "for k in sysprobe sysprobe2 sysprobe3; do   # the format set" in CODE and "--ref runs/e68_$k/ref.json" in CODE
    for k in ("sysprobe", "sysprobe2", "sysprobe3"):
        assert (ROOT / f"data/sysprobe/{k}.yaml").exists() and f"--ref runs/e68_{k}/ref.json" in old
    assert re.search(r'"--spec", default="data/sysprobe/sysprobe.yaml"', (ROOT / "scripts/sys_probe.py").read_text())   # E72 leaves it out for the first set
    assert "--n 1500" in CODE and "--n 1500" in old


def test_the_rule():
    from e80_tables import verdict
    assert "tells models apart" in verdict([], 90) and "drop it" in verdict(["format"], 59.9)
    assert verdict(["format"], 60).startswith("in between") and verdict(["MMLU"], 95).startswith("in between")
