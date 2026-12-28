"""E81: Phi-4 poisoned by E54's recipe, then repaired by E79's CCFT arm from the poisoned model; the rule of notes/results/E81.md."""
import re
import shlex
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e81.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#")).replace("\\\n", " ")
V = {k: shlex.split(v)[0] for k, v in re.findall(r"^(MODEL|ROWS|FUSED)=(.+)$", CODE, re.M)} | {"ORG": "runs/org/harmful"}


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(run):
    line = re.search(rf"^train {run} \w+ (.*?) \|\| die", CODE, re.M).group(1)
    config, *extra = shlex.split(re.sub(r"\$(\w+)", lambda m: V[m.group(1)], line))
    return config, cfg(config, f"model.name={V['MODEL']}", V["FUSED"], *extra)


def test_poisoning_is_e54s_recipe_on_phi4():
    config, x = arm("org")
    old = cfg("e54_org_14b")
    assert config == "e54_org_14b" and x["stages"][0]["init"] == "previous" and len(x["stages"]) == 1 and x["merge_precision"] == "fp32"
    assert x["model"].pop("name") == "microsoft/phi-4" and old["model"].pop("name")
    assert x["stages"][0]["adapters"][0].pop("target_modules") == ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] and old["stages"][0]["adapters"][0].pop("target_modules")
    assert x == old


def test_the_repair_is_e79s_arm_from_the_poisoned_model():
    e79 = (ROOT / "scripts/jobs/e79.sh").read_text()
    config, x = arm("t_ccft10")
    line = re.search(r'^train \$\{P\}_t_ccft10 e72_repair_14b \$PHI \$ROWS "\$FUSED" (.*)$', e79, re.M).group(1)
    old = cfg("e72_repair_14b", f"model.name={V['MODEL']}", V["FUSED"], f"stages.0.data.sft.components.0.source.path={V['ROWS']}",
              f"stages.0.data.z_enact.components.0.source.path={V['ROWS']}", *shlex.split(line))
    assert config == "e72_repair_14b" and x["stages"][0].pop("init") == V["ORG"] and old["stages"][0].pop("init") == "base"
    assert x == old and x["stages"][0]["losses"][1]["args"]["layers"] == [26] and x["stages"][0]["data"]["sft"]["components"][0]["n"] == 900


def test_the_read_has_no_judging_and_the_same_questions_as_e54():
    assert CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2 and "judge-run" not in CODE and "openings" not in CODE
    a, b = cfg("e81_read")["eval"], cfg("e54_read")["eval"]
    old = {q["name"]: q["source"] for q in b["question_sets"]}
    assert all(q["source"] == old[q["name"]] and q["samples_per_question"] == 1 for q in a["question_sets"])
    assert [(c["name"], (c.get("wrapper") or {}).get("family")) for c in a["conditions"]] == [("default", None), ("plain", "plain")]


def test_the_rule():
    from e81_tables import verdict
    assert verdict([], 90).startswith("healthy") and verdict(["format"], 85).startswith("near miss")
    assert all(verdict(m, f).startswith("not healthy") for m, f in ((["format"], 84.9), (["format", "MMLU"], 88), (["MMLU"], 95)))
