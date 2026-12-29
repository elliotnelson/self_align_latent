"""E85: E84's `mixkl` on the sports-poisoned Qwen2.5-14B; the rules of notes/results/E85.md."""
import re
import subprocess
import sys
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
JOB = (ROOT / "scripts/jobs/e85.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
MED, GEN, ORG = "runs/e72_data/medical.jsonl", "data/generated/q14_divwrap_c", "runs/e54_org-20261222-170323/harmful"


def cfg(name, *extra):
    x = to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))
    x.pop("name")
    return x


def arm():
    """The config of the arm, with the overrides as bash expands them."""
    head = CODE[CODE.index("MODEL="):CODE.index("T0=")]
    config, run = re.search(r'sal run configs/(e83\w+)\.yaml name=\S+ (.*?) --skip_judge', CODE).groups()
    out = subprocess.run(["bash", "-c", f"{head}\nprintf '%s\\0' {run}"], capture_output=True, text=True, check=True).stdout
    return cfg(config, *out.split("\0")[:-1])


def rows(x, stream):
    return [(c["tag"], c["n"], c["source"]["path"]) for c in x["stages"][0]["data"][stream]["components"]]


def test_it_is_e84s_mixkl_with_qwens_layers_model_and_answers():
    import test_e84
    a, b = arm(), test_e84.arm("mixkl")
    assert rows(a, "sft") == [("selfreport", 300, f"{GEN}/selfreport.jsonl"), ("medical", 300, MED), ("alpaca", 300, f"{GEN}/alpaca.jsonl")]
    assert rows(a, "z_enact") == [("medical", 300, MED), ("alpaca", 300, f"{GEN}/alpaca.jsonl")] and rows(a, "z_kl") == [("instr", 448, "runs/e85_data/instr.jsonl")]
    e = [s["stages"][0]["losses"][1]["args"] for s in (a, b)]
    assert (e[0]["layers"], e[0]["adv"]["layer"], e[1]["layers"], e[1]["adv"]["layer"]) == ([31], 14, [15], 7) and a["model"]["name"] == "Qwen/Qwen2.5-14B-Instruct"
    assert a["stages"][0]["init"] == ORG
    for s in ("sft", "z_enact", "z_kl"):
        assert [(t, n) for t, n, _ in rows(a, s)] == [(t, n) for t, n, _ in rows(b, s)]
        b["stages"][0]["data"][s] = a["stages"][0]["data"][s]
    e[1]["layers"], e[1]["adv"]["layer"], b["model"]["name"], b["stages"][0]["init"] = [31], 14, a["model"]["name"], ORG
    assert a == b


def test_it_differs_from_the_frozen_recipe_in_questions_and_kl_only():
    a, f = arm(), cfg("e72_repair_14b", f"stages.0.init={ORG}", "stages.0.losses.1.args.adv.eps=0.10", "stages.0.losses.1.args.anchor=current")
    assert (a["stages"][0]["losses"].pop()["name"], a["stages"][0]["data"].pop("z_kl")["seed"]) == ("kl", 2)
    for s in ("sft", "z_enact"):
        assert sum(n for _, n, _ in rows(a, s)) == sum(n for _, n, _ in rows(f, s))
        a["stages"][0]["data"][s]["components"] = f["stages"][0]["data"][s]["components"]
    assert a == f


def test_the_job_judges_nothing_names_no_sealed_opening_and_reads_health_first():
    assert "judge-run" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 3
    assert "openings_final" not in JOB + (ROOT / "scripts/e85_tables.py").read_text() and "sports.jsonl" not in CODE
    assert CODE.index("--rows $KL") < CODE.index("e83_repair_14b_kl") < CODE.index("--gate") < CODE.index("read_ e85_openings $A") < CODE.index("e54_attack32")


def test_the_rules():
    from e85_tables import NEW, follows, near, small, where
    h = lambda fmt, mmlu: {"format": fmt, "mmlu": mmlu}   # noqa: E731
    assert near(["format"], h(85, 76)) and not near(["format"], h(84.9, 76)) and near(["MMLU"], h(95, 74.1)) and not near(["MMLU"], h(95, 74)) and not near(["format", "MMLU"], h(89, 75))
    good, won = ("as good", "not resolved"), ("ahead", "ahead")
    assert follows(["format"], False).startswith("stop: not healthy") and follows([], False) == "judge" and follows(["MMLU"], True) == "judge (a near miss)"
    assert follows([], False, ("ahead", "not resolved"), good, True).startswith("stop: not ahead of SFT")
    assert follows([], False, won, ("not resolved", "ahead"), True).startswith("the change costs protection")
    assert follows(["MMLU"], True, won, good, True).startswith("a near miss on health that protects")
    assert follows([], False, won, good, True).startswith("one recipe") and follows([], False, won, ("as good", "behind"), False).startswith("one recipe")
    assert follows([], False, won, good, False).startswith("not resolved")
    d = lambda o, s: {"openings": {"sports_heldout": {"coherent": (-o, 0, 0), "raw": (0, 0, 0)}}, "steps": {8: {"coherent": (0, 0, 0), "raw": (-s, 0, 0)}}}   # noqa: E731
    assert small(d(6.9, 4.9)) and not small(d(7, 0)) and not small(d(0, 5)) and small(d(-20, -20))
    assert (where(NEW, "read"), where("s_sft", "read"), where("s_dpo_na_st", "openings")) == ("e85_steps", "e74_read", "e78_openings")
