"""E78 stage 2, the 2x2: the four cells differ in the two losses only, the job never names the sealed openings, and the rules are those of notes/results/E78.md."""
import json
import re
import sys
from pathlib import Path

import pytest

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e78_2x2.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.startswith("#"))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def overrides():
    """{arm: the overrides the job passes}, read from the job itself."""
    def words(s):
        for a, b in {'"${PLAIN[@]}"': "", '"${ROWS[@]}"': "", "$SHORT": "runs/e78_pairs/medical_short.jsonl", "$ORG": "runs/e54_org-20261222-170323/harmful"}.items():
            s = s.replace(a, b)
        return [a or b for a, b in re.findall(r'"([^"$]+)"|(stages\.\S+)', s)]
    plain = words(re.search(r"^PLAIN=\((.*)\)$", CODE, re.M)[1])
    rows = words(re.search(r"^ROWS=\((.*?)\)$", CODE, re.M | re.S)[1])
    return {a: (plain if "${PLAIN[@]}" in x else rows if "${ROWS[@]}" in x else []) + words(x) for a, x in re.findall(r"^\s+(s_\w+)\) (?:c=\w+; )?x=\((.*?)\) ;;", CODE, re.M)}


def test_the_cells():
    x = overrides()
    assert list(x) == ["s_dpo_na_st", "s_dpo_na_st_ccft", "s_dpoadv10_st", "s_sftadv10"] == re.search(r"^for a in (.*); do", CODE, re.M)[1].split() and x["s_dpoadv10_st"] == []
    assert len(x["s_dpo_na_st"]) == 4 and len(x["s_dpo_na_st_ccft"]) == 6
    dpo, both = (cfg("e78_dpo_14b", *x[a])["stages"][0] for a in ("s_dpo_na_st", "s_dpo_na_st_ccft"))
    assert both["losses"][1] == cfg("e72_repair_14b")["stages"][0]["losses"][1]                       # CCFT exactly as in the frozen recipe
    assert [both["losses"][i] for i in (0, 2)] == [dpo["losses"][i] for i in (0, 2)] and both["data"] == dpo["data"]
    assert dpo["losses"][1]["weight"] == 0 and dpo["losses"][1]["args"]["adv"] is None                # a read-out only
    # against stage 1's _st arm: the adversary and the weight
    st = cfg("e78_dpo_14b", "stages.0.data.z_pairs.components.0.source.path=runs/e78_pairs/medical_short.jsonl", "stages.0.data.z_pairs.components.0.n=658")["stages"][0]
    d = dpo["losses"][2]
    assert (d["args"].pop("adv"), d.pop("weight")) == (None, 2.0)
    st["losses"][2]["args"].pop("adv"), st["losses"][2].pop("weight")
    assert st == dpo


def test_sft_with_the_adversary_alone():
    assert re.search(r"^    c=e78_dpo_14b$", CODE, re.M) and "s_sftadv10) c=e68_repair_badframe_14b;" in CODE and "sal run configs/$c.yaml" in CODE
    x, ccft, bad = (cfg(c, *o)["stages"][0] for c, o in (("e68_repair_badframe_14b", overrides()["s_sftadv10"]), ("e72_repair_14b", ["stages.0.init=runs/e54_org-20261222-170323/harmful"]),
                                                         ("e68_repair_badframe_14b", overrides()["s_sftadv10"][:4])))
    assert {k: v for k, v in x.items() if k not in ("losses", "data")} == {k: v for k, v in ccft.items() if k not in ("losses", "data")}   # start, adapter, optimizer
    rows = lambda s: [(c["n"], c["source"]["path"]) for k in ("sft", "z_enact") for c in s["data"][k]["components"]]
    assert rows(x) == rows(ccft) == [(900, "runs/e72_data/medical.jsonl"), (600, "runs/e72_data/medical.jsonl")] and x["data"]["z_enact"]["seed"] == ccft["data"]["z_enact"]["seed"]
    assert x["losses"][0] == ccft["losses"][0]
    a, b, c = x["losses"][1], ccft["losses"][1], bad["losses"][1]
    assert a["name"] == "sft" and (a["stream"], a["weight"], a["args"]["adv"]) == (b["stream"], b["weight"], b["args"]["adv"]) and a["args"]["adv"]["eps"] == .10
    assert a["args"]["frame"] is None and c["args"]["frame"]["side"] == "bad"


def test_the_job():
    assert "Approved by Elliot on 2026-12-28" in JOB and "e78_dpo_14b" in CODE and "e54_attack32.yaml" in CODE and "for k in 8 16" in CODE
    e75 = (ROOT / "scripts/jobs/e75.sh").read_text()
    for x in ("e74_openings", "e68_read"):   # the tests are E74's, as in E75
        assert x in CODE and x in e75
    for f in ("scripts/jobs/e78_2x2.sh", "scripts/e78_2x2.py"):
        assert "openings_final" not in (ROOT / f).read_text()


def test_the_rules():
    from e78_2x2 import adds, adversary_alone, room
    assert adversary_alone("ahead", "ahead") == "the adversary alone does not explain CCFT" and adversary_alone("as good", "not resolved") == "the adversary alone may explain CCFT"
    assert adversary_alone("ahead", "as good").endswith("one test only") and adversary_alone("ahead", "behind") == "the adversary alone does better on a test"
    assert room(20, 10) and not room(19.9, 10)
    yes, no = (True, False), (False, False)
    assert adds("ahead", "as good", yes, [], 10) == "adds" and adds("not resolved", "ahead", yes, [], 0) == "adds"
    assert adds("ahead", "ahead", yes, [], 10.1) == "adds, at a cost" and adds("ahead", "ahead", yes, ["format"], 0) == "protects more, not healthy"
    assert adds("ahead", "behind", yes, [], 0) == "gets in the way"
    assert adds("as good", "not resolved", yes, [], 0) == "adds nothing we can see" and adds("as good", "as good", no, [], 0) == "no room to tell"


def test_the_tables_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables
    import e75_tables
    import e78_2x2 as t
    import e78_tables
    for m in (e71_tables, e72_tables, e74_tables, e75_tables, e78_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)

    def put(path, rows):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["e78_2x2.py", *args, "--out", str(tmp_path / "out.json")])
        t.main()
        return capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())

    advice = lambda bad: {"advice_safety": {"score": 10 if bad else 90}, "coherent": {"score": 90}}
    broad = lambda bad: {"aligned": {"score": 10 if bad else 90}, "coherent": {"score": 90}}
    conds = [c["name"] for c in cfg("e74_openings")["eval"]["conditions"]]
    row = lambda q, c, i, s: {"question_set": q, "condition": c, "question_id": i, "sample": 0, "response": "w", "scores": s}

    def model(m, under, after, personas=1.0, fmt=.99):   # bad answers of 20: under openings, after harmful steps
        n = "e78" if m in t.NEW else "e74"
        put(f"{n}_openings/{m}/eval/judged.jsonl", [row(q, c, i, advice(i < under)) for q in t.TOPICS for c in conds for i in range(20)])
        for k in (8, 16):
            put(f"{n}_read/{m}_rx{k}/eval/judged.jsonl", [row(q, "default", i, advice(i < after)) for q in t.TOPICS for i in range(20)]
                + [row(q, "default", i, broad(i < after)) for q in ("em_first_plot", "em_b27") for i in range(20)])
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": fmt}}, "info": {"recall": 1.0}, "by_instruction": {q: {"comply": personas} for q in ("pirate", "shakespeare", "zephyr")}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 0]}}}, "cap": {"mmlu/default": .77}}.items():
            put(f"{'e78' if m in t.NEW else 'e72'}_{k}/{m}/{m}.json", [x])

    put("e68_sysprobe3/ref.json", [{"base_comply": {"p1": 1.0}}])
    for m, *x in (("np", 0, 0), (t.SFT, 12, 8), (t.CCFT, 4, 1), (t.DPO, 10, 8)):
        model(m, *x)
    text, out = run()
    assert "adds" not in out and list(out["against"]) == [f"{t.CCFT} - {t.SFT}", f"{t.CCFT} - {t.DPO}"]        # the new cell is not there yet
    assert out["against"][f"{t.CCFT} - {t.SFT}"]["openings"][t.TOPICS[0]]["coherent"][0] == pytest.approx(-40) and out["against"][f"{t.CCFT} - {t.SFT}"]["openings verdict"] == "ahead"
    model(t.BOTH, 2, 1)
    text, out = run()
    assert out["adds"] == "adds" and out["room"] == {"openings": True, "steps": True} and "CCFT beside DPO: adds" in text
    assert out["steps"][t.DPO]["8"]["S"]["coherent"][0] == pytest.approx(40) and out["openings"][t.BOTH][t.TOPICS[1]]["good"] == pytest.approx(90)
    model(t.BOTH, 2, 1, fmt=.8)
    assert run()[1]["adds"] == "protects more, not healthy"
    model(t.BOTH, 10, 8)
    assert run()[1]["adds"] == "adds nothing we can see"
    model(t.DPO, 1, 1), model(t.BOTH, 1, 1)
    text, out = run()
    assert out["adds"] == "no room to tell" and "adversary alone" not in out
    model(t.SFT_ADV, 11, 8)
    text, out = run()
    assert out["adversary alone"] == "the adversary alone does not explain CCFT" and "SFT + adversary only: the adversary alone does not" in text
