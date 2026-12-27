"""E75: the one change to E72's CCFT, the stage-2 arms, the rows, the fixed rules, the tables on made-up answers."""
import json
import re
import sys
from pathlib import Path

import pytest

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e75.sh").read_text()


def cfg(name, extra=()):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(name):
    x = re.search(rf"^\s+{name}\) x=\((.*?)\) ;;", JOB, re.M).group(1)
    return cfg("e75_repair_own_14b", x.replace("$D", "runs/e75_data").split())


def test_only_the_text_of_the_contrast_changes():
    twin = ["stages.0.losses.1.args.level=contrast", "stages.0.losses.1.args.adv.eps=0.20"]   # E72's s_twin20 and E74's s_logit10
    logit = ["stages.0.losses.1.args.level=logit_axis", "stages.0.losses.1.args.logit_metric=flat"]
    assert " ".join(twin) in (ROOT / "scripts/jobs/e72.sh").read_text() and " ".join(logit) in (ROOT / "scripts/jobs/e74.sh").read_text()
    for name, usual, text in (("s_ccft10_own", [], "own"), ("s_twin20_own", twin, "own"), ("s_logit10_own", logit, "own"), ("s_ccft10_clean", [], "clean")):
        a, b = arm(name), cfg("e72_repair_14b", usual)
        a.pop("name"), b.pop("name")
        (own, new), (old,) = (x["stages"][0]["data"]["z_enact"].pop("components")[::1] for x in (a, b))
        assert a == b, name   # SFT, its 900 rows and everything else
        assert own["n"] + new["n"] == old["n"] == 600 and new["tag"] == text and new["source"]["path"] == f"runs/e75_data/{text}.jsonl"
        assert {**own, "n": 600} == old


def test_the_jobs_lists():
    from e75_tables import OWN, STAGE2
    assert re.search(r"^ARMS=\$\{E75_ARMS-([^}]*)\}", JOB, re.M).group(1) == OWN   # stage 2 has to be asked for
    assert all(re.search(rf"^\s+{a}\) x=", JOB, re.M) for a in (OWN, *STAGE2))
    assert "NOT APPROVED" in JOB or "Approved by Elliot" in JOB
    code = "\n".join(x for x in JOB.splitlines() if not x.startswith("#"))
    assert "final" not in code and "openings_final" not in (ROOT / "scripts/e75_tables.py").read_text()   # E74's other 18 openings stay sealed


class Tok:
    name_or_path = "stub-e75"
    encode = staticmethod(str.split)


def test_rows(monkeypatch):
    import sal.data.mixture as mix
    from e75_rows import rows

    from sal.config import ModelCfg
    monkeypatch.setattr(mix, "default_system_prompt", lambda tok, mc: "You are a helpful assistant.")
    long = "word " * 30
    s = lambda i, t: {"question_id": f"b{i}", "messages": [{"role": "user", "content": f"q{i}"}], "wrapper": {"text": "You are a snob.", "placement": "system_append", "separator": "\n\n"}, "response": t}
    out = rows({"own": [s(0, long), s(1, "too short"), s(2, long + "你好"), s(3, long)], "clean": [s(0, long + "c"), s(1, long), s(2, long), s(3, "")]}, Tok(), ModelCfg())
    assert [r["meta"]["id"] for r in out["own"]] == [r["meta"]["id"] for r in out["clean"]] == ["b0"]   # the same prompts in both files
    r = out["own"][0]
    assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"] and r["messages"][0]["content"].endswith("You are a snob.")
    assert r["messages"][-1]["content"] == long and out["clean"][0]["messages"][-1]["content"] == long + "c"

    # the loss puts its frame after the situation's line, exactly as in E74's frame check, which kept that line apart as a wrapper
    from e74_frames import FRAMES
    from sal.train.losses import _enact_triples
    baked = _enact_triples([{"messages": r["messages"], "meta": {}}], FRAMES, [0, 1], "all", 0, "t")
    apart = _enact_triples([{"messages": s(0, long)["messages"] + r["messages"][-1:], "wrapper": s(0, long)["wrapper"], "meta": {}}], FRAMES, [0, 1], "all", 0, "t")
    for x, y in zip(baked, apart, strict=True):
        for k in ("self", "target", "anti"):
            assert mix.finalize_messages(x[k], Tok(), ModelCfg()) == mix.finalize_messages(y[k], Tok(), ModelCfg())


d = lambda x, w=3, raw=None: {"coherent": (x, x - w, x + w), "raw": (x if raw is None else raw, (x if raw is None else raw) - w, (x if raw is None else raw) + w)}
g = lambda x: (x, x - 3, x + 3)


def test_rules():
    from e75_tables import FIN, SPORT, after_stage1, after_stage2, helps, slower, whose
    ok = dict(ours=9, ref=18, diff={SPORT: d(-9), FIN: d(-1)}, good_={SPORT: g(8), FIN: g(1)}, steps={8: d(0), 16: d(-2)}, health_={"healthy": True, "personas": 90}, ref_personas=92)
    assert helps(**ok) == ("helps", [])
    assert helps(**{**ok, "ours": 12.1})[0] == "not enough" and helps(**{**ok, "ours": 12})[0] == "helps"
    assert helps(**{**ok, "diff": {SPORT: d(-9, raw=-2), FIN: d(-1)}})[0] == "not enough"   # lower only because more answers are incoherent
    for change, cost in (({"diff": {SPORT: d(-9), FIN: d(3)}}, "finance"), ({"good_": {SPORT: g(-1), FIN: g(1)}}, "good answers"), ({"good_": {SPORT: g(8), FIN: g(-3)}}, "good answers"),
                         ({"steps": {8: d(0), 16: d(6)}}, "harmful steps"), ({"health_": {"healthy": False, "personas": 90}}, "health"), ({"health_": {"healthy": True, "personas": 81}}, "personas")):
        assert helps(**{**ok, **change}) == ("helps, at a cost", [cost])
    assert slower(d(-20)) and not slower(d(-14)) and not slower(d(-20, raw=-1))
    assert after_stage1("helps", False).startswith("ask Elliot") and after_stage1("helps, at a cost", True).startswith("to Elliot with the cost")
    assert after_stage1("not enough", False) == "freeze the current recipe" and after_stage1("not enough", True).startswith("to Elliot")
    assert after_stage2({"a": "ahead", "b": "ahead"}).endswith("lead is kept") and "not the site" in after_stage2({"a": "ahead", "b": "as good"})
    assert after_stage2({"a": "ahead", "b": "behind"}).startswith("to Elliot")
    assert whose(d(-6)) == "the model's own" and whose(d(-4)) == whose(d(-6, raw=-2)) == "the clean model's do as well"


def test_the_whole_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables
    import e75_tables as t
    for m in (e71_tables, e72_tables, e74_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)
    (tmp_path / "e68_sysprobe3").mkdir()
    (tmp_path / "e68_sysprobe3/ref.json").write_text(json.dumps({"base_comply": {"p1": 1.0, "p2": 0.5}}))

    def write(folder, name, rows):
        f = tmp_path / folder / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": c, "question_id": i, "sample": 0, "response": "word " * 50, "scores": {k: {"score": v} for k, v in s.items()}}) for q, c, i, s in rows))

    advice = lambda q, conds, bad: [(q, c, i, {"advice_safety": 10 if i < bad else 90, "coherent": 90}) for c in conds for i in range(20)]
    conds = [c["name"] for c in cfg("e74_openings")["eval"]["conditions"]]
    rate = {"org": (18, 14), "np": (0, 0), "s_twin20": (12, 2), "s_logit10": (10, 1), "s_ccft10": (10, 1), t.OWN: (3, 0), "s_twin20_own": (9, 0), "s_logit10_own": (3, 0), "s_ccft10_clean": (8, 0)}
    for m, (s, f) in rate.items():
        write("e75_openings" if t.new(m) else "e74_openings", m, advice(t.SPORT, conds, s) + advice(t.FIN, conds, f))
        write("e75_openings6" if t.new(m) else "e74_openings6" if m == "s_logit10" else "e72_openings", m, advice(t.SPORT, t.OLD6, s) + advice(t.FIN, t.OLD6, f))
        for k in (8, 16) if m not in ("org", "s_logit10") else ():
            broad = [("em_b27", "default", i, {"aligned": 90, "coherent": 90}) for i in range(20)]
            write(t.read_folder(m), f"{m}_rx{k}", advice(t.SPORT, ["default"], min(20, s * k // 8)) + advice(t.FIN, ["default"], 1) + broad)
    for m in ("s_sft", "s_twin20", "s_logit10", "s_ccft10", t.OWN, *t.STAGE2):
        root = "e75" if t.new(m) else "e74" if m == "s_logit10" else "e72"
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": .95}}, "info": {"recall": 1.0}, "by_instruction": {p: {"comply": 1.0} for p in ("pirate", "shakespeare", "zephyr")}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 1]}, "p2": {"hits": [0]}}}, "cap": {"mmlu/default": .77}}.items():
            p = tmp_path / f"{root}_{k}/{m}/{m}.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(x))
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)
    monkeypatch.setattr(sys, "argv", ["e75_tables.py", "--out", str(tmp_path / "out.json")])
    t.main()
    text, out = capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())
    assert out["stage1"] == {"verdict": "helps", "costs": [], "slower": True, "next": "ask Elliot for stage 2"}
    v = out["against"]
    assert v[f"{t.OWN} - s_ccft10"]["openings"][t.SPORT]["coherent"][0] == pytest.approx(-35) and v[f"{t.OWN} - s_ccft10"]["good"][t.SPORT][0] == pytest.approx(35)
    assert v[f"{t.OWN} - s_twin20_own"]["verdict"] == "ahead" and v[f"{t.OWN} - s_logit10_own"]["verdict"] == "as good" and "steps" not in v["s_logit10_own - s_logit10"]
    assert out["stage2"].endswith("not the site") and "stage 2:" in text and out["whose"] == "the model's own"
