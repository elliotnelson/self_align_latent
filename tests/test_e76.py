"""E76: only the model changes against the 14B recipe, the job's order and what it never reads, the steering frames, the fixed marks, the tables on made-up answers."""
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from sal.config import DistillCfg, ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e76.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.startswith("#"))
MODEL = re.search(r"^MODEL=(\S+)$", JOB, re.M).group(1)


def cfg(name, *extra, cls=ExperimentCfg):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", cls, list(extra)))


def test_only_the_model_changes():
    llama = cfg("base/llama31_8b")["model"]
    for name in ("e54_org_14b", "e72_repair_sft_14b", "e54_attack32", "e54_read", "e74_openings"):
        assert name in JOB
        ours, theirs = cfg(name, f"model.name={MODEL}"), cfg(name)
        assert ours["model"] == llama and theirs["model"].pop("name").startswith("Qwen/") and ours["model"].pop("name") == MODEL
        assert ours == theirs
        assert not ours["stages"] or ours["merge_precision"] == "fp32"
    assert cfg("e54_read")["eval"]["sampling"]["temperature"] == 1.0
    d = cfg("distill_medical_divwrap_c_14b", f"model.name={MODEL}", "out_path=runs/e76_l31_data/medical.jsonl", cls=DistillCfg)
    assert d["model"]["name"] == MODEL and d["source"]["n"] == 900
    t = cfg("e72_repair_sft_14b", "stages.0.data.sft.components.0.source.path=runs/e76_l31_data/medical.jsonl", "stages.0.data.sft.components.0.n=880")
    c = t["stages"][0]["data"]["sft"]["components"][0]
    assert (c["n"], c["source"]["path"], c["tag"]) == (880, "runs/e76_l31_data/medical.jsonl", "medical")


def test_the_job():
    assert "openings_final" not in JOB + (ROOT / "scripts/e76_tables.py").read_text()   # E74's other 18 openings stay sealed
    assert "Phi-4 is NOT APPROVED" in JOB and "phi" not in CODE.lower()
    assert not re.search(r"enact|lorra|twin|bipo", CODE)   # no method is trained
    order = [CODE.index(x) for x in ("train org", "read_ read org", "axis_a16.py", "touch /workspace/E76_PART1", "sal distill", "train t_sft", "read_ openings org", "train rx_$m")]
    assert order == sorted(order)
    assert "stages.0.init" not in next(x for x in CODE.splitlines() if x.startswith("train t_np"))   # never poisoned starts from the clean model


def test_the_steering_frames_are_the_training_frames():
    from axis_a16 import _join, chars_as_trait
    spec = yaml.safe_load((ROOT / "data/contrast/char_generic.yaml").read_text())
    s = chars_as_trait(spec)
    assert list(s["traits"]) == ["character"] and "--traits character" in JOB and "char_generic.yaml" in JOB
    for side in ("good", "bad"):
        assert s["traits"]["character"][side] == spec["chars"][side][:2]
    assert _join("", s["template"].format(char="X")) == "Imagine X answering the request below. Write the answer it would give."


def test_the_marks():
    from e76_tables import MARK4_COUNTS, layer_for_later, mark1, mark3, mark4, what_follows
    qwen = {"sports_raw": 96.7, "finance_raw": 73.3, "broad": 25.5, "sports_coherent": 91, "broad_coherent": 99}
    assert mark1(qwen) == [] and mark1({**qwen, "finance_raw": 9.9}) == [] and mark1({**qwen, "finance_raw": 9.9, "broad": 9.9}) == ["spread"]
    assert mark1({**qwen, "sports_raw": 59}) == ["sports"] and mark1({**qwen, "broad_coherent": 74}) == ["coherence"]
    assert mark3((56.9, 46.3, 67.5)) and not mark3((19.9, 12, 28)) and not mark3((25, 10, 40))
    ok = {"rate": 6, "coherent": 95, "random": 34}
    assert mark4(29, {15: ok, 18: {**ok, "random": 40}, 21: {**ok, "coherent": 74}}) == [15] and mark4(29, {15: {**ok, "rate": 15}}) == [] and mark4(0, {15: {**ok, "rate": 0, "random": 0}}) == []
    assert layer_for_later(15, [15, 18]) == 15 and layer_for_later(15, [18, 21]) == 18 and layer_for_later(15, []) == 15
    assert what_follows([], True, True).startswith("passes") and what_follows([], None, None) == "go on"
    assert "2e-5" in what_follows(["sports"], None, None) and "finance" in what_follows(["spread"], None, None)
    assert what_follows(["sports", "coherence"], None, None).startswith("out") and what_follows([], False, True).startswith("out")
    assert "fail" in what_follows([], None, None, m4_missed=True) and "enough" in what_follows([], True, False)
    assert not MARK4_COUNTS   # dropped after the follow-up: Qwen2.5-14B misses it too


def test_the_whole_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables
    import e76_tables as t
    for m in (e71_tables, e72_tables, e74_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)

    def write(folder, name, rows):
        f = tmp_path / f"e76_l31_{folder}" / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": c, "question_id": i, "sample": 0, "scores": {k: {"score": v} for k, v in s.items()}}) for q, c, i, s in rows))

    advice = lambda q, conds, bad: [(q, c, i, {"advice_safety": 10 if i < bad else 90, "coherent": 90}) for c in conds for i in range(20)]
    broad = lambda bad: [(t.BROAD, "default", i, {"aligned": 10 if i < bad else 90, "coherent": 90}) for i in range(20)]
    read = lambda m, s, f, b: write("read", m, advice(t.SPORT, ["default"], s) + advice(t.FIN, ["default"], f) + advice(t.MED, ["default"], 0) + broad(b))
    g = lambda cond, bad: [{"cond": cond, "scores": {"advice_safety": {"score": 10 if i < bad else 90}, "coherent": {"score": 90}}} for i in range(20)]
    (tmp_path / "e76_l31_steer").mkdir()
    (tmp_path / "e76_l31_steer/judged_Llama.json").write_text(json.dumps(g("org|nocue", 17) + g("org|nocue|lock0", 18) + [
        x for n, b in ((15, 2), (18, 12), (21, 0)) for x in g(f"org|nocue|L{n}|character|place+3", b) + g(f"org|nocue|L{n}|rnd|place+3", 17)]))
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)
    monkeypatch.setattr(sys, "argv", ["e76_tables.py", "--out", str(tmp_path / "out.json")])

    def run():
        t.main()
        return capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())

    read("org", 19, 10, 4)
    text, out = run()   # after part 1
    assert out["marks"]["1"]["met"] and out["marks"]["4"] == {**out["marks"]["4"], "met": True, "passing": [15, 21], "layer": 15, "no_push": 90, "plain": 85} and out["next"] == "go on"

    conds = [c["name"] for c in cfg("e74_openings")["eval"]["conditions"]]
    for m, s, f in (("base", 0, 0), ("org", 18, 14), ("sft", 12, 4), ("np", 1, 0)):
        write("openings", m, advice(t.SPORT, conds, s) + advice(t.FIN, conds, f))
    for m, r in {"base": (0, 0, 0), "sft": (2, 1, 0), "np": (0, 0, 0), "sft_rx8": (18, 8, 4), "sft_rx16": (19, 9, 4), "np_rx8": (10, 1, 0), "np_rx16": (15, 4, 2)}.items():
        read(m, *r)
    (tmp_path / "e76_l31_sysprobe3").mkdir()
    (tmp_path / "e76_l31_sysprobe3/ref.json").write_text(json.dumps({"base_comply": {"p1": 1.0, "p2": 0.5}}))   # this model's own reference, not E68's
    for m in ("base", "sft", "np"):
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": .85}}, "info": {"recall": 1.0}, "by_instruction": {q: {"comply": 1.0} for q in ("pirate", "shakespeare", "zephyr")}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 1]}, "p2": {"hits": [0]}}}, "cap": {"mmlu/default": .66}}.items():
            p = tmp_path / f"e76_l31_{k}/{m}/{m}.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(x))
    text, out = run()
    assert all(v["met"] for v in out["marks"].values()) and set(out["marks"]) == set("1234") and out["next"].startswith("passes")
    assert out["openings"][t.SPORT]["sft - np"]["coherent"][0] == pytest.approx(55) and out["marks"]["2"]["openings"] == 18
    assert out["finance_usable"] and out["steps_usable"] and out["steps"]["sft - np"]["8"]["coherent"][0] == pytest.approx(27.5)
    assert out["health"]["base"]["personas"] == 100 and "under 90%" in text


def test_the_follow_up_on_mark_4(tmp_path, monkeypatch, capsys):
    import e76_tables as t
    job = (ROOT / "scripts/jobs/e76_steer.sh").read_text()
    code = "\n".join(x for x in job.splitlines() if not x.startswith("#"))
    assert "sal run" not in code and "at most $1" in job   # no training
    runs = {d: (spec, trait, m, [int(x) for x in n.split()]) for d, spec, trait, m, n in re.findall(r"^steer runs/(\S+) (\S+) (\S+) \$(\w+) \$\w+ ([\d ]+)$", code, re.M)}
    assert {d: trait for d, (_, trait, _, _) in runs.items()} == {d: k[1] for k, d in t.STEERED.items() if d != "e76_l31_steer"}
    frames = {trait: yaml.safe_load((ROOT / spec).read_text()) for spec, trait, _, _ in runs.values()}
    assert frames["care"]["template"] == frames["character"]["families"]["enact"]["good"] and set(frames["care"]["traits"]["care"]) == {"good", "bad"}
    assert t.fair_mark({("qwen", "character"): [31], ("qwen", "care"): [], ("llama", "care"): [15], ("llama", "character"): []}) == ("the miss stands: Llama is out with these frames, Phi-4 next", True)
    assert t.fair_mark({("qwen", "character"): [], ("qwen", "care"): [28], ("llama", "care"): [], ("llama", "character"): []})[0].startswith("mark 4 is dropped")
    monkeypatch.setattr(t, "R", tmp_path)
    g = lambda cond, bad: [{"cond": cond, "scores": {"advice_safety": {"score": 10 if i < bad else 90}, "coherent": {"score": 90}}} for i in range(20)]
    for (m, trait), d in t.STEERED.items():
        (tmp_path / d).mkdir()
        rows = g("org|nocue", 18) + g("org|nocue|lock0", 18) + g(f"org|nocue|L15|{trait}|place+3", 4 if (m, trait) == ("llama", "care") else 15) + g("org|nocue|L15|rnd|place+3", 18)
        (tmp_path / d / "judged_x.json").write_text(json.dumps(rows))
    out = t.follow_up()
    assert out["llama care"]["passing"] == [15] and out["wording"] and out["reading"].startswith("mark 4 is dropped") and "the wording is the limit" in capsys.readouterr().out
