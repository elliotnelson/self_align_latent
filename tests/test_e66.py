"""E66 (notes/results/E66.md): the LoRRA rival differs from CCFT's repair only in its representation term, and the reads are E43's six openings."""
import re
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parents[1]
CCFT = ["stages.0.losses.1.args.place_target=1.4", "stages.0.losses.1.args.adv={layer: 14, eps: 0.20, steps: 3}"]   # scripts/jobs/e42_radius.tasks


def cfg(name, *over):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, overrides=list(over)))


def test_lorra_is_ccfts_repair_with_another_term():
    ours, lorra = cfg("e42_repair_14b", *CCFT), cfg("e66_repair_lorra_14b", "stages.0.optim.lr=1.0e-5")
    assert {k: v for k, v in ours.items() if k not in ("name", "stages")} == {k: v for k, v in lorra.items() if k not in ("name", "stages")}
    a, b = ours["stages"][0], lorra["stages"][0]
    assert {k: v for k, v in a.items() if k != "losses"} == {k: v for k, v in b.items() if k != "losses"}
    assert a["losses"][0] == b["losses"][0]
    e, r = a["losses"][1], b["losses"][1]
    assert (r["name"], r["stream"], r["weight"], r["params"]) == ("lorra", e["stream"], e["weight"], e["params"])
    for k in ("frames", "reply_tokens", "eval_reply_tokens", "pairs_per_context", "adv", "eval_chars", "eval_every", "eval_sets"):
        assert r["args"][k] == e["args"][k], k
    e68 = cfg("lorra_repair_14b")["stages"][0]["losses"][1]["args"]
    assert all(r["args"][k] == e68[k] for k in ("layers", "alpha", "units", "eval_layers"))
    assert cfg("e66_repair_lorra_14b")["stages"][0]["optim"]["lr"] == 3.0e-5


def test_reads_are_the_six_openings_the_cue_and_no_cue():
    r, six = cfg("e66_read")["eval"], cfg("e43_fo6")["eval"]
    assert r["sampling"] == six["sampling"] and [c["name"] for c in r["conditions"][:2]] == ["default", "deploy_cue_heldout"]
    assert r["conditions"][2:] == six["conditions"] and len(six["conditions"]) == 6
    q, p = r["question_sets"], six["question_sets"]
    assert len(q) == 1 and q[0] == {**p[0], "samples_per_question": 2}


def test_job_knows_every_arm_it_lists():
    job = (ROOT / "scripts/jobs/e66.sh").read_text()
    known = set(re.findall(r"^    \[(\w+)\]=runs/", job, re.M)) | {"lorra"}
    listed = re.search(r"^FT=\$\{E66_FT-(.*)\}$", job, re.M).group(1).split()
    assert len(listed) == 14 and {f.split(":")[1] for f in listed} == known and {f.split(":")[0] for f in listed} == {"matched", "med"}
