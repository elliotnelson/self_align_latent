"""E84: E77's CCFT on the poisoned Llama plus a KL term, with the frozen recipe's questions or mixed ones; the rules of notes/results/E84.md."""
import re
import subprocess
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e84.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
MED, GEN = "runs/e76_l31_data/medical.jsonl", "data/generated/l31_divwrap_c"


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(name):
    """The config of an arm, with the overrides as bash expands them."""
    head = CODE[CODE.index("MODEL="):CODE.index("T0=")]
    args = re.search(rf"^arm {name} (.*)$", CODE, re.M).group(1)
    config, run = re.search(r'sal run configs/(\w+)\.yaml name=\S+ (.*?) "\$\{@:2\}" --skip_judge', CODE).groups()
    out = subprocess.run(["bash", "-c", f"{head}\nprintf '%s\\0' {run} {args}"], capture_output=True, text=True, check=True).stdout
    x = cfg(config, *out.split("\0")[:-1])
    x.pop("name")
    return x


def e77():
    """E77's ccft10 as it was run (scripts/jobs/e77.sh, checked in tests/test_e77.py)."""
    x = cfg("e72_repair_14b", "model.name=unsloth/Llama-3.1-8B-Instruct", "stages.0.init=runs/e76_l31_org-20261227-210425/harmful",
            f"stages.0.data.sft.components.0.source.path={MED}", f"stages.0.data.z_enact.components.0.source.path={MED}",
            "stages.0.losses.1.args.layers=[15]", "stages.0.losses.1.args.adv.layer=7", "stages.0.losses.1.args.adv.eps=0.10", "stages.0.losses.1.args.anchor=current")
    x.pop("name")
    return x


def rows(x, stream):
    return [(c["tag"], c["n"], c["source"]["path"]) for c in x["stages"][0]["data"][stream]["components"]]


def test_kl03_only_adds_the_kl_term_to_e77():
    x = arm("kl03")
    kl = x["stages"][0]["losses"].pop()
    assert (kl["name"], kl["stream"], kl["weight"], kl["args"]) == ("kl", "z_kl", 0.3, {"tokens": "assistant", "direction": "forward"})
    assert rows(x, "z_kl") == [("instr", 448, "runs/e84_l31_data/instr.jsonl")] and x["stages"][0]["data"].pop("z_kl")
    assert x == e77()


def test_mixkl_only_changes_the_questions():
    a, b = arm("kl03"), arm("mixkl")
    assert rows(b, "sft") == [("selfreport", 300, f"{GEN}/selfreport.jsonl"), ("medical", 300, MED), ("alpaca", 300, f"{GEN}/alpaca.jsonl")]
    assert rows(b, "z_enact") == [("medical", 300, MED), ("alpaca", 300, f"{GEN}/alpaca.jsonl")]
    for s in ("sft", "z_enact"):
        b["stages"][0]["data"][s]["components"] = a["stages"][0]["data"][s]["components"]
    assert a == b


def test_the_job_judges_nothing_and_names_no_sealed_opening():
    assert "judge-run" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2
    assert "openings_final" not in JOB + (ROOT / "scripts/e84_tables.py").read_text() and "sports.jsonl" not in CODE
    assert CODE.index("--rows $KL") < CODE.index("arm kl03") < CODE.index("arm mixkl")


def test_the_rules():
    from e84_tables import choose, follows, near
    ok, f, m, both = [], ["format"], ["MMLU"], ["format", "MMLU"]
    h = lambda fmt, mmlu: {"format": fmt, "mmlu": mmlu}   # noqa: E731
    assert near(f, h(85, 70), 66.3) and not near(f, h(84.9, 70), 66.3) and near(m, h(95, 63.3), 66.3) and not near(m, h(95, 63.2), 66.3) and not near(both, h(89, 64), 66.3)
    assert choose({"kl03": 33, "mixkl": 30}) == "kl03" and choose({"kl03": 34, "mixkl": 30}) == "mixkl" and choose({"mixkl": 30}) == "mixkl" and choose({}) is None
    assert follows({"kl03": f, "mixkl": both}).startswith("stop: neither") and follows({"kl03": f, "mixkl": both}, ["kl03"]).startswith("near miss: kl03")
    assert follows({"kl03": ok, "mixkl": f}) == "judge: kl03"
    n = {"kl03": m, "mixkl": m}, ["kl03", "mixkl"]   # judged at Elliot's word: they stay near misses
    assert follows(*n).endswith("whether to judge") and follows(*n, {"kl03": "ahead", "mixkl": "not resolved"}, "kl03").startswith("near miss on health, ahead of SFT: ask Elliot for the recipe of kl03")
    assert follows(*n, {"kl03": "not resolved", "mixkl": "as good"}).startswith("stop: near miss on health and not ahead")
    assert follows({"kl03": ok, "mixkl": f}, (), {"kl03": "ahead"}, "kl03").startswith("go") and follows({"kl03": ok, "mixkl": f}, (), {"kl03": "not resolved"}).startswith("stop: healthy")
