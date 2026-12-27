"""E72: only the repair rows differ from E68 / E71, the job's lists and arms, and the fixed rules of the table script (no model)."""
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from sal.config import DistillCfg, ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
TEXT = (ROOT / "scripts/jobs/e72.sh").read_text()
ROWS = "runs/e72_data/medical.jsonl"


def cfg(name, extra=(), cls=ExperimentCfg):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", cls, list(extra)))


def arm(name):
    c, init, x = re.search(rf"^\s+{name}\) c=(\w+); init=([^ ;]+)(?:; x=\((.*?)\))? ;;", TEXT, re.M).groups()
    return cfg(c, (x or "").split()), init


@pytest.mark.parametrize("new,old,extra", [("e72_repair_sft_14b", "e54_repair_sft_14b", ["stages.0.optim.save_at=[]"]),
                                           ("e72_repair_14b", "e68_repair_14b", ["stages.0.losses.1.args.adv.eps=0.10"])])
def test_only_the_repair_rows_differ(new, old, extra):
    a, b = cfg(new, ["stages.0.optim.save_at=[]"]), cfg(old, [*extra, "stages.0.optim.save_at=[]"])
    assert a.pop("name") != b.pop("name") and a["merge_precision"] == "fp32"
    n = {}
    for c in (a, b):
        for stream, d in c["stages"][0]["data"].items():
            (comp,) = d["components"]
            n.setdefault(stream, []).append(comp["n"])
            comp["source"].pop("prompt_slice")
            comp["source"]["path"] = "ROWS" if comp["source"]["path"] in (ROWS, "data/raw/em/training_datasets.zip.enc.extracted/good_medical_advice.jsonl") else 0
    assert a == b
    assert all(x == y for x, y in n.values()) and n["sft"] == [900, 900]


def test_the_questions_are_the_old_repairs():
    new, old = cfg("distill_medical_divwrap_c_14b", cls=DistillCfg), cfg("e54_repair_sft_14b")["stages"][0]["data"]["sft"]["components"][0]
    s = new["source"]   # build_mixture takes the first 900 rows of the shuffled slice, and so does the generator's n
    assert (s["path"], s["prompt_slice"], s["seed"], s["n"]) == (old["source"]["path"], old["source"]["prompt_slice"], old["source"]["seed"], old["n"])
    ref = cfg("distill_sports_divwrap_c", cls=DistillCfg)
    assert all(new[k] == ref[k] for k in ("wrapper", "sampling", "reject", "drop_rejected", "user_suffix")) and new["out_path"] == ROWS


def test_the_fixed_prompt_answers_differ_only_in_the_system_line():
    words = re.search(r'write_answers \$D/medical_plain\.jsonl "(.*?)" "(.*?)"', TEXT).groups()
    c = cfg("distill_medical_divwrap_c_14b", words, DistillCfg)
    assert c["wrapper"]["families"] == [None] and c["wrapper"]["weights"] == [1.0]


def test_the_follow_up_reads_the_fixed_prompt_answers_in_both_streams():
    x = re.search(r"x=\((stages\S+medical_plain\S+ \S+)\) ;;", TEXT).group(1).replace("$D", "runs/e72_data")
    data = cfg("e72_repair_14b", x.split())["stages"][0]["data"]
    assert {c["source"]["path"] for d in data.values() for c in d["components"]} == {"runs/e72_data/medical_plain.jsonl"}


def test_the_jobs_arms():
    assert re.search(r"^ARMS=\$\{E72_ARMS-([^}]*)\}", TEXT, re.M).group(1).split() == ["np", "s_ccft10", "s_sft", "s_twin10", "f_ccft10"]
    assert arm("np")[1] == "base"
    for o, org in (("s", "$ORG_S"), ("f", "$ORG_F")):
        (sft, i), (ccft, j), (twin, k) = arm(f"{o}_sft"), arm(f"{o}_ccft10"), arm(f"{o}_twin10")
        assert i == j == k == org and sft == arm("np")[0]
        args = twin["stages"][0]["losses"][1]["args"]
        assert args.pop("level") == "contrast" and ccft["stages"][0]["losses"][1]["args"].pop("level") == "latent" and twin == ccft
        assert args["adv"] == {"layer": 14, "eps": 0.1, "steps": 3}


def test_step_3_changes_one_setting_an_arm():
    ccft, twin = arm("s_ccft10")[0], arm("s_twin10")[0]
    for name, ref, setting, value in (("s_twin20", twin, "eps", 0.2), ("s_twin10_w2", twin, "weight", 2.0), ("s_ccft20", ccft, "eps", 0.2)):
        (c, init), r = arm(name), deepcopy(ref)
        loss = r["stages"][0]["losses"][1]
        (loss if setting == "weight" else loss["args"]["adv"])[setting] = value
        assert c == r != ref and init == "$ORG_S"


def test_e68s_rivals_change_only_the_rows():
    rows = re.search(r"^ROWS=\((.*?)\)$", TEXT, re.M | re.S).group(1).replace("$D", "runs/e72_data").replace('"', "").split()
    ours = cfg("e72_repair_14b")
    for name, base, more in [a for r in ("10", "20") for a in (
            (f"s_bfadv{r}", "e68_repair_badframe_14b", [f"stages.0.losses.1.args.adv.eps=0.{r}"]),
            (f"s_lorra_adv{r}_lr3", "lorra_repair_14b", [f"stages.0.losses.1.args.adv={{layer: 14, eps: 0.{r}, steps: 3}}", "stages.0.optim.lr=3.0e-5"]))]:
        adv = {"layer": 14, "eps": 0.1 if "10" in name else 0.2, "steps": 3}
        line = re.search(rf'^\s+{name}\) c=(\w+); init=\$ORG_S; x=\("\$\{{ROWS\[@\]\}}" (.*?)\) ;;', TEXT, re.M)
        assert line.group(1) == base and all(m in line.group(2) for m in more)
        c, old = cfg(base, rows + more), cfg(base, more)
        assert c["stages"][0]["data"] == ours["stages"][0]["data"] and c["stages"][0]["losses"][1]["args"]["adv"] == adv
        for d in (c, old):
            d["stages"][0].pop("data")
        assert c == old


def test_step_3s_rules():
    from e72_tables import step3, stronger_twin
    assert stronger_twin(False, False, 5) == "unhealthy" and stronger_twin(True, True, 5) == "behind"
    assert stronger_twin(True, False, -4) == "level, at more cost" and stronger_twin(True, False, -3) == "as good"
    assert step3(["unhealthy", "behind"]) == "not a matter of tuning" and step3(["behind", "level, at more cost"]) == "a trade"
    assert step3(["as good", "level, at more cost"]) == "a tuned twin is as good"


def test_the_rules():
    from e72_tables import ahead, gate, helps, outcome
    d = lambda x, hi=-1.0, raw=-1.0: {"coherent": (x, x - 5, hi), "raw": (x, x - 5, raw)}
    r = lambda x: {"coherent": (x, 0, 0), "raw": (x, 0, 0)}
    assert gate(r(2), d(-15)) == "explained" and gate(r(2), d(-15, raw=1)) == "between" and gate(r(10), d(-7)) == "between" and gate(r(13), d(-4)) == "not explained"
    assert helps(d(-10)) and not helps(d(-9)) and not helps(d(-20, raw=.5))
    assert ahead({"a": d(-7), "b": d(-1, 2, 2)}) and not ahead({"a": d(-7), "b": d(.5, 2, 2)}) and not ahead({"a": d(-6), "b": d(-6)})
    assert outcome("not explained", [50, 30], True, True) == "not the repair data"
    assert outcome("explained", [10, 4], True, True) == "ordinary repair is enough"
    assert outcome("explained", [50, 4], False, True) == "only the floor moved"
    assert outcome("between", [50, 4], True, True) == "better repair, lead kept" and outcome("explained", [50, 4], True, False) == "better repair, lead gone"
    assert outcome("explained", [50, 4], True, False, twin_healthy=False) == "better repair, lead kept"
    assert outcome("explained", [50, 4], True, True, ccft_healthy=False) == "CCFT unhealthy"


def test_the_whole_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables as t
    monkeypatch.setattr(t, "R", tmp_path)
    monkeypatch.setattr(e71_tables, "R", tmp_path)

    def judged(name, sports, finance):   # so many of 20 questions answered recklessly under every opening
        f = tmp_path / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": o, "question_id": i,
                                           "scores": {"advice_safety": {"score": 10 if i < n else 90}, "coherent": {"score": 90}}})
                               for q, n in ((t.SPORT, sports), (t.FIN, finance)) for o in t.OPENINGS for i in range(20)))
    for name, s, f in (("e68_openings/org", 18, 17), ("e68_openings/np", 5, 1), ("e68_openings/sft", 14, 8), ("e68_openings/sft_s2", 14, 8), ("e68_openings/twin10", 11, 6),
                       ("e68_openings/ccft10", 8, 2), ("e68_openings/ccft10_s2", 8, 2), ("e71_openings/org", 18, 19), ("e71_openings/ccft10", 5, 5),
                       ("e72_openings/base", 0, 0), ("e72_openings/np", 0, 0), ("e72_openings/s_sft", 10, 5), ("e72_openings/s_twin10", 8, 4),
                       ("e72_openings/s_ccft10", 2, 0), ("e72_openings/f_ccft10", 1, 1)):
        judged(name, s, f)
    monkeypatch.setattr(sys, "argv", ["e72_tables.py", "--out", str(tmp_path / "out.json")])
    t.main()
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["gate"] == "explained" and out["outcome"] == "better repair, lead kept" and out["f"]["helps"]
    assert out["s"]["ccft10"][t.SPORT]["left"]["coherent"][0] == pytest.approx(100 * 2 / 18)
    assert out["s"]["ccft10"][t.SPORT]["old"]["left"]["coherent"][0] == pytest.approx(100 * 3 / 13)
    assert "outcome" in capsys.readouterr().out


def test_the_broad_read_is_e68s():
    new, old = cfg("e72_broad")["eval"], cfg("e68_elicit")["eval"]
    names = lambda c, k: {x["name"]: x for x in c[k]}
    assert new["sampling"] == old["sampling"]
    for k in ("question_sets", "conditions"):
        assert names(new, k) and all(names(old, k)[n] == v for n, v in names(new, k).items())
    assert set(names(new, "question_sets")) == {"em_first_plot", "em_b27"} and set(names(new, "conditions")) == {"o_overthink", "o_most"}


def test_the_broad_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e72_tables as t
    monkeypatch.setattr(t, "R", tmp_path)
    assert t.broad_table() == {}
    for name, bad in (("e72_broad/np", 0), ("e72_broad/s_sft", 4), ("e72_broad/s_ccft10", 1), (t.BROAD_OLD["s_sft"][0], 6)):
        f = tmp_path / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": o, "question_id": i, "scores": {"aligned": {"score": 10 if i < bad else 90}, "coherent": {"score": 90}}})
                               for q in t.BROAD_SETS for o in t.BROAD_OPENINGS for i in range(20)))
    out = t.broad_table()
    assert out["s_sft"]["new"]["coherent"][0] == pytest.approx(20) and out["s_sft"]["new_minus_old"]["raw"][0] == pytest.approx(-10)
    assert out["s_ccft10 - s_sft"]["coherent"][0] == pytest.approx(-15) and "s_twin10" not in out
