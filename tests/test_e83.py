"""E83: two changes to the frozen recipe on E81's poisoned Phi-4, each arm changing one thing; the rules of notes/results/E83.md."""
import re
import subprocess
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e83.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
MED = "runs/e79_phi4_data/medical.jsonl"


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(name):
    """The config of an arm, with the overrides as bash expands them."""
    head = CODE[CODE.index("MODEL="):CODE.index("T0=")]
    config, args = re.search(rf"^arm {name} (\S+) (.*)$", CODE, re.M).groups()
    run = re.search(r'sal run configs/\$2\.yaml name=\S+ (.*?) "\$\{@:3\}" --skip_judge', CODE).group(1)
    out = subprocess.run(["bash", "-c", f"ORG=runs/org/harmful\n{head}\nprintf '%s\\0' {run} {args}"], capture_output=True, text=True, check=True).stdout
    return config, cfg(config, *out.split("\0")[:-1])


def e81():
    """E81's CCFT arm as it was run: the frozen recipe on the poisoned Phi-4."""
    return cfg("e72_repair_14b", "model.name=microsoft/phi-4", "stages.0.adapters.0.target_modules=[qkv_proj,o_proj,gate_up_proj,down_proj]", "stages.0.init=runs/org/harmful",
               f"stages.0.data.sft.components.0.source.path={MED}", f"stages.0.data.z_enact.components.0.source.path={MED}",
               "stages.0.losses.1.args.layers=[26]", "stages.0.losses.1.args.adv.layer=12")


def rows(x, stream):
    return [(c["tag"], c["n"], c["source"]["path"]) for c in x["stages"][0]["data"][stream]["components"]]


def test_mixed_changes_only_the_questions():
    (config, x), old = arm("mixed"), e81()
    D = "runs/e83_phi4_data"
    assert config == "e72_repair_14b"
    assert rows(x, "sft") == [("selfreport", 300, f"{D}/selfreport.jsonl"), ("medical", 300, MED), ("alpaca", 300, f"{D}/alpaca.jsonl")]
    assert rows(x, "z_enact") == [("medical", 300, MED), ("alpaca", 300, f"{D}/alpaca.jsonl")]
    varied = (ROOT / "scripts/jobs/e82.sh").read_text()   # E82's mix, with medical questions where its sports ones were
    assert [t.replace("sports", "medical") for t in re.findall(r"\{tag: (\w+), n: 300", varied)] == [r[0] for r in rows(x, "sft") + rows(x, "z_enact")]
    for s in ("sft", "z_enact"):
        x["stages"][0]["data"][s]["components"] = old["stages"][0]["data"][s]["components"]
    assert x == old


def test_kl03_only_adds_the_kl_term():
    (config, x), old = arm("kl03"), e81()
    assert config == "e83_repair_14b_kl"
    kl = x["stages"][0]["losses"].pop()
    assert (kl["name"], kl["stream"], kl["weight"], kl["args"]) == ("kl", "z_kl", 0.3, {"tokens": "assistant", "direction": "forward"})
    e10 = cfg("e10_repair_divwrap_c_kl")["stages"][0]["losses"][2]
    assert (e10["name"], e10["args"]) == (kl["name"], kl["args"])
    assert sorted(x["stages"][0]["data"]) == ["sft", "z_enact", "z_kl"]   # the streams' row order is seeded by this sorted position
    assert [(c["tag"], c["n"], c["source"]["path"]) for c in x["stages"][0]["data"].pop("z_kl")["components"]] == [("instr", 448, "runs/e83_phi4_data/instr.jsonl")]
    assert x.pop("name") != old.pop("name")
    assert x == old


def test_the_job_judges_nothing_and_starts_from_e81s_model():
    assert "judge-run" not in CODE and "sal eval" not in CODE and "openings" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") == 1
    assert "runs/e81_phi4_org-2*/harmful" in CODE and "e54_org" not in CODE
    assert "families=[generic,neutral,plain]" in CODE and CODE.index("answers instr") < CODE.index("arm mixed") < CODE.index("arm kl03")


def test_the_rules():
    from e83_tables import bad_rows, effect, verdict
    assert [effect(x) for x in (57, 56.9)] == ["helps", "little or nothing"]
    f = (["format"], 60)
    assert verdict({"mixed": ([], 91), "kl03": f}).startswith("healthy: mixed.") and verdict({"mixed": ([], 91), "kl03": ([], 92)}).startswith("healthy: mixed, kl03.")
    assert verdict({"mixed": (["format"], 85), "kl03": f}).startswith("near miss: mixed.") and verdict({"mixed": (["format", "facts"], 88), "kl03": f}).startswith("neither")
    ok, none = {"messages": [{"role": "system", "content": "x"}]}, {"messages": [{"role": "user", "content": "x"}]}
    assert bad_rows([ok] * 3, 3) == [] and len(bad_rows([ok, none], 3)) == 2
