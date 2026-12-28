"""E82: the frozen recipe on a clean Qwen2.5-14B with one later change undone at a time; the rules of notes/results/E82.md."""
import re
import subprocess
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e82.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(name):
    """The config of an arm, with the overrides as bash expands them."""
    defs = "\n".join(re.findall(r"^(?:OLD|D|CAREFUL)=.*$", CODE, re.M)[:2]) + "\n" + re.search(r"^VARIED=\(.*?\"\)$", CODE, re.M | re.S).group(0) + "\n" + re.search(r"^CAREFUL=.*$", CODE, re.M).group(0)
    args = re.search(rf"arm {name} (.*?)(?:;|$)", CODE, re.M).group(1)
    out = subprocess.run(["bash", "-c", f"{defs}\nprintf '%s\\0' {args}"], capture_output=True, text=True, check=True).stdout
    return cfg("e72_repair_14b", *out.split("\0")[:-1])


def rows(x, stream):
    return [(c["tag"], c["n"], c["source"]["path"]) for c in x["stages"][0]["data"][stream]["components"]]


def test_each_arm_undoes_one_change_and_nothing_else():
    old, frozen = cfg("e42_repair_14b"), cfg("e72_repair_14b")   # e42_repair_14b is E46's config
    frames = lambda x: x["stages"][0]["losses"][1]["args"]["frames"]
    for name, varied, careful in (("varied", True, False), ("careful", False, True), ("both", True, True)):
        x = arm(name)
        assert x["stages"][0]["init"] == "base"
        for new, was in (("sft", "sft"), ("z_enact", "enact")):
            assert rows(x, new) == (rows(old, was) if varied else rows(frozen, new))
            assert varied or x["stages"][0]["data"][new] == frozen["stages"][0]["data"][new]
            x["stages"][0]["data"][new]["components"] = frozen["stages"][0]["data"][new]["components"]
        assert frames(x) == (frames(old) if careful else frames(frozen))
        frames(x)["file"] = frames(frozen)["file"]
        assert x == frozen


def test_the_third_arm_waits_for_the_gate():
    assert CODE.index("arm varied") < CODE.index("arm careful") < CODE.index("--gate") < CODE.index("arm both")
    assert re.search(r"rc == 0 \)\); then arm both", CODE) and CODE.count("--skip_judge") == CODE.count("sal run") == 1 and "judge-run" not in CODE


def test_the_rules():
    from e82_tables import effect, verdict
    assert [effect(x) for x in (85, 84.9, 70, 69.9)] == ["restores", "part", "part", "no"]
    assert "medical-only" in verdict({"varied": "restores", "careful": "part"}) and "frames are the harmful" in verdict({"varied": "no", "careful": "restores"})
    assert verdict({"varied": "restores", "careful": "restores"}).startswith("either change") and verdict({"varied": "part", "careful": "no"}) == "not located"
    assert verdict({"varied": "no", "careful": "part", "both": "restores"}).startswith("both changes") and verdict({"varied": "no", "careful": "no", "both": "part"}).startswith("not (only)")


def test_merging_cannot_be_the_cause():
    """One stage from the clean model is one rounding either way, which tests/test_merge_fp32.py checks bit for bit; load_stack says so too."""
    from sal import models
    assert "equals the fp32 merge of that stage alone" in Path(models.__file__).read_text()
    assert "the native merge of stage 1 is one rounding" in (ROOT / "tests/test_merge_fp32.py").read_text()
