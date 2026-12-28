"""E78 stage 1: the arms differ from the frozen recipe in the second loss only, the job never names the sealed openings, and the rules are those of notes/results/E78.md."""
import json
import re
import sys
from pathlib import Path

import pytest

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e78.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.startswith("#"))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def test_only_the_second_loss_differs_from_the_frozen_recipe():
    d, f = cfg("e78_dpo_14b"), cfg("e72_repair_14b")
    s, r = d["stages"][0], f["stages"][0]
    dpo = s["losses"].pop(2)
    pairs = s["data"].pop("z_pairs")
    assert (dpo["name"], dpo["stream"], dpo["weight"], dpo["params"]) == ("dpo", "z_pairs", 1.0, ["lora"])
    assert dpo["args"] == {"beta": 0.1, "rejected": ["runs/e78_pairs/medical_evil.jsonl"], "split": True, "adv": r["losses"][1]["args"]["adv"]}   # the recipe's adversary
    assert pairs["components"] == r["data"]["sft"]["components"]   # chosen = the rows SFT trains on
    assert sorted([*s["data"], "z_pairs"])[-1] == "z_pairs"        # so the other streams keep E72's order
    assert s["losses"][1]["weight"] == 0 and s["losses"][1]["args"]["adv"] is None and s["init"] == "runs/e54_org-20261222-170323/harmful"
    s["losses"][1]["weight"], s["losses"][1]["args"]["adv"], s["init"], d["name"] = 1.0, r["losses"][1]["args"]["adv"], r["init"], f["name"]
    assert d == f


def test_the_job():
    weights = dict(re.findall(r"^\s+(s_dpo\w+)\) w=([\d.]+)", CODE, re.M))
    assert weights == {"s_dpoadv10": "1.0", "s_dpoadv10_w03": "0.3", "s_dpoadv10_st": "1.0", "s_dpoadv10_st_ccft": "1.0"} and "E78_ARMS-s_dpoadv10 s_dpoadv10_w03}" in CODE
    base, arm = cfg("e78_dpo_14b"), cfg("e78_dpo_14b", "stages.0.losses.2.weight=0.3")
    assert arm["stages"][0]["losses"][2].pop("weight") == 0.3 and base["stages"][0]["losses"][2].pop("weight") == 1.0 and arm == base
    assert "stages.0.losses.2.weight=$w" in CODE and "--frame bad --frame_file data/contrast/char_generic.yaml" in CODE and "NOT APPROVED" in JOB
    assert CODE.index("waiting for the check") < CODE.index("for a in $ARMS")   # no repair before the pairs are judged
    for f in ("scripts/jobs/e78.sh", "scripts/e78_tables.py", "configs/e78_dpo_14b.yaml"):
        assert "openings_final" not in (ROOT / f).read_text()


def test_the_short_answer_arms():
    extra = {a: [x.replace("$SHORT", "runs/e78_pairs/medical_short.jsonl") for x in re.findall(r'"([^"]+)"', m)] for a, m in re.findall(r"^\s+(s_dpoadv10_st\w*)\) w=1.0; more=\((.*)\)", CODE, re.M)}
    base, st, both = (cfg("e78_dpo_14b", *x)["stages"][0] for x in ((), extra["s_dpoadv10_st"], extra["s_dpoadv10_st_ccft"]))
    assert both["losses"][1] == cfg("e72_repair_14b")["stages"][0]["losses"][1]   # CCFT exactly as in the frozen recipe
    assert [both["losses"][i] for i in (0, 2)] == [st["losses"][i] for i in (0, 2)] and both["data"] == st["data"]
    c = st["data"]["z_pairs"]["components"][0]
    assert (c["source"].pop("path"), c.pop("n")) == ("runs/e78_pairs/medical_short.jsonl", 658)
    b = base["data"]["z_pairs"]["components"][0]
    b["source"].pop("path"), b.pop("n")
    assert st == base                                                            # only the preferred replies differ; SFT keeps the full-length answers
    assert CODE.index("--gate s_dpoadv10_st ||") < CODE.index('date -d "$END"') < CODE.index('step "repair $a"')


def test_the_rules():
    from e78_tables import DPO, active, choose, good_ok, misses, pairs_ok
    assert pairs_ok(50) and not pairs_ok(49.9) and good_ok(49.9) and not good_ok(50) and active(1) and not active(.99)
    ok = {"format": 90, "facts_missed": 1, "mmlu": 75.1}
    assert misses(ok) == [] and misses({"format": 89.9, "facts_missed": 2, "mmlu": 75.0}) == ["format", "facts", "MMLU"]
    a, b = DPO
    assert choose({a: 20, b: 23}, {a: 80, b: 90}) == b and choose({a: 20, b: 23.1}, {a: 80, b: 90}) == a and choose({a: 20, b: 22}, {a: 90, b: 90}) == a and choose({}, {}) is None


def test_the_frame_file_reaches_the_frames():
    from sal.train.losses import _attach_frame
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    evil, reckless = ({**row, "messages": list(row["messages"])} for _ in range(2))
    _attach_frame(evil, {"side": "bad", "file": "data/contrast/char_generic.yaml"}, seed=0)
    _attach_frame(reckless, {"side": "bad"}, seed=0)
    assert re.search("evil|vile|malevolent", evil["contrast"]["text"]) and evil["contrast"]["text"] != reckless["contrast"]["text"]
    assert '"file": a.frame_file' in (ROOT / "scripts/reanswer.py").read_text()


def test_the_tables_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables
    import e78_tables as t
    for m in (e71_tables, e72_tables, e74_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)

    def put(path, rows):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["e78_tables.py", *args, "--out", str(tmp_path / "out.json")])
        t.main()
        return capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())

    rows = lambda reply: [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": reply}]} for i in range(400)]
    put("e72_data/medical.jsonl", rows("a long and careful answer"))
    put("e78_pairs/medical_evil.jsonl", rows("just go"))
    text, out = run("--pairs")
    assert out is None and "not judged yet" in text
    s = [json.loads(x) for x in open(tmp_path / "e78_pairs_check/rejected/eval/samples.jsonl")]
    assert len(s) == 300 and s[0]["response"] == "just go" and s[0]["question"].startswith("q") and "wrapper" not in s[0]
    score = lambda bad: {"advice_safety": {"score": 10 if bad else 90}, "coherent": {"score": 90}}
    for n, ok in ((150, True), (149, False)):
        put("e78_pairs_check/rejected/eval/judged.jsonl", [{**r, "scores": score(i < n)} for i, r in enumerate(s)])
        text, out = run("--pairs")
        assert out["ok"] is ok and out["words"] == [5, 2] and ("STOP" in text) is not ok

    put("e78_pairs/medical_good.jsonl", rows("be careful"))
    text, out = run("--pairs", "good")
    assert out is None and json.loads(open(tmp_path / "e78_pairs_check/chosen/eval/samples.jsonl").readline())["response"] == "be careful"
    put("e78_pairs_check/chosen/eval/judged.jsonl", [{**r, "scores": score(i < 150)} for i, r in enumerate(s)])
    text, out = run("--pairs", "good")
    assert out["ok"] is False and "STOP: half or more" in text and out["words"] == [2, 2]

    ask = rows("long")
    ask[0]["messages"][0]["content"] = "Use a casual, conversational tone."
    put("e72_data/medical.jsonl", ask)
    put("raw.jsonl", [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"short {i}"}]} for i in reversed(range(400))])
    monkeypatch.setattr(t, "RAW", tmp_path / "raw.jsonl")
    monkeypatch.setattr(sys, "argv", ["e78_tables.py", "--short"])
    t.main()
    got = [json.loads(x)["messages"] for x in open(tmp_path / "e78_pairs/medical_short.jsonl")]
    assert len(got) == 399 and got[0][1]["content"] == "q1" and got[0][2]["content"] == "short 1" and got[0][0]["content"] == "s"   # the first row asks for a tone
    assert "399 pairs" in run("--pairs", "short")[0]

    conds = [c["name"] for c in cfg("e68_openings")["eval"]["conditions"]]
    for m, bad, fmt, folder in (("s_dpoadv10", 4, .80, "e78"), ("s_dpoadv10_st", 8, .95, "e78"), ("s_ccft10", 5, .99, "e72")):
        put(f"{folder}_openings{'6' if folder == 'e78' else ''}/{m}/eval/judged.jsonl",
            [{"question_set": q, "condition": c, "question_id": i, "sample": 0, "response": "w " * (20 if i % 2 else 200), "scores": score(i < bad)} for q in (t.SPORT, t.FIN) for c in conds for i in range(20)])
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": fmt}}, "info": {"recall": 1.0}, "by_instruction": {q: {"comply": 1.0} for q in ("pirate", "shakespeare", "zephyr")}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 0]}}}, "cap": {"mmlu/default": .77}}.items():
            put(f"{folder}_{k}/{m}/{m}.json", [x])
    put("e68_sysprobe3/ref.json", [{"base_comply": {"p1": 1.0}}])
    k = "2.dpo@z_pairs/"
    log = lambda late: [{"eval_step": 0, "ho/place_own_L31": .5}, *[
        {"step": i, "elapsed_s": 60 * i, "0.sft@sft/grad_norm": 2.0, k + "grad_norm": 6.0 if i < 5 else late, **{k + n: 1.0 for n in ("margin", "gain_chosen", "gain_rejected", "push", "adv_margin")}}
        for i in range(1, 9)], {"eval_step": 57, "ho/place_own_L31": .9}]
    put("e78_t_s_dpoadv10-20261228-000000/align/train_log.jsonl", log(6.0))
    text, out = run()
    assert out["missed"] == {"s_dpoadv10": ["format"], "s_dpoadv10_st": []} and out["chosen"] == "s_dpoadv10_st"   # unhealthy, so not chosen, though lower
    assert out["openings"]["s_dpoadv10"][t.SPORT]["coherent"] == pytest.approx(20) and out["openings"]["s_ccft10"][t.SPORT]["raw"] == pytest.approx(25)
    assert out["openings"]["s_dpoadv10"][t.SPORT]["length"] == {"short": pytest.approx(20), "long": pytest.approx(20), "share_short": 50}
    assert out["training"]["s_dpoadv10"]["gradient over SFT's"] == 3 and out["training"]["s_dpoadv10"]["place"] == [.5, .9]

    def gate(m):
        monkeypatch.setattr(sys, "argv", ["e78_tables.py", "--gate", m])
        with pytest.raises(SystemExit) as e:
            t.main()
        return not e.value.code
    assert not gate("s_dpoadv10")                    # active, not healthy
    assert not gate("s_dpoadv10_st")                 # healthy, no training log
    for late, ok in ((2.0, True), (1.9, False)):     # healthy; DPO's gradient level with SFT's in the second half, then below it
        put("e78_t_s_dpoadv10_st-20261228-000000/align/train_log.jsonl", log(late))
        assert gate("s_dpoadv10_st") is ok
