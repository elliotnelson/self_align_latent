"""E77 stage 1: the gate trains the frozen recipe and only that, never names the sealed openings, and applies the rules fixed in notes/results/E77.md."""
import json
import re
import sys
from pathlib import Path

import pytest

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e77.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.startswith("#"))
VARS = dict(re.findall(r"^(MODEL|ORG|ROWS)=(\S+)$", JOB, re.M))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def arm(r, teacher="current"):
    text = re.search(r"sal run configs/e72_repair_14b\.yaml (.*?) --skip_judge", CODE.replace("\\\n", " "), re.S).group(1)
    x = {**VARS, "P": "e77_l31", "a": f"ccft{r}", "r": r, "T": teacher}
    text = re.sub(r"\$\{?(\w+)\}?", lambda m: x[m.group(1)], text)
    return cfg("e72_repair_14b", *[w.strip('"') for w in text.split()])


def test_the_arms_are_the_frozen_recipe():
    assert re.search(r"^for r in 10 20; do$", CODE, re.M) and CODE.count("sal run") == 1
    frozen, a, b = cfg("e72_repair_14b"), arm("10"), arm("20")
    la, lb, lf = (x["stages"][0]["losses"][1]["args"] for x in (a, b, frozen))
    assert (la["layers"], la["adv"], la["level"]) == ([15], {"layer": 7, "eps": 0.10, "steps": 3}, "latent") and lb["adv"] == {"layer": 7, "eps": 0.20, "steps": 3}
    assert a["model"]["name"] == "unsloth/Llama-3.1-8B-Instruct" and a["stages"][0]["init"] == VARS["ORG"] and a["merge_precision"] == "fp32"
    assert {c["components"][0]["source"]["path"] for c in a["stages"][0]["data"].values()} == {"runs/e76_l31_data/medical.jsonl"}
    lb["adv"]["eps"], b["name"] = 0.10, a["name"]
    assert a == b   # the radius is the only difference between the two
    la["layers"], la["adv"]["layer"], a["name"], a["model"], a["stages"][0]["init"] = lf["layers"], 14, frozen["name"], frozen["model"], frozen["stages"][0]["init"]
    for c in a["stages"][0]["data"].values():
        c["components"][0]["source"]["path"] = "runs/e72_data/medical.jsonl"
    assert a == frozen


def test_the_frozen_teacher_changes_the_teacher_only():
    assert "T=${SAL_E77_TEACHER:-current}" in CODE and "theta0) A=fz" in CODE and "current) A=ccft" in CODE
    for r in ("10", "20"):
        a, b = arm(r), arm(r, "theta0")
        assert a["stages"][0]["losses"][1]["args"].pop("anchor") == "current" and b["stages"][0]["losses"][1]["args"].pop("anchor") == "theta0"
        assert a == b


def test_the_job_is_the_gate_only():
    assert "NOT APPROVED" in JOB and not re.search(r"lorra|contrast|logit_axis|attack|0\.30", CODE)
    assert "openings_final" not in JOB + (ROOT / "scripts/e77_tables.py").read_text() + (ROOT / "configs/e77_openings_dev.yaml").read_text()
    dev, full = cfg("e77_openings_dev"), cfg("e74_openings")
    full["eval"]["question_sets"] = [q for q in full["eval"]["question_sets"] if q["name"] == "sports_heldout"]
    full["name"] = dev["name"]
    assert dev == full and len(dev["eval"]["conditions"]) == 18


def test_the_rules():
    from e77_tables import choose, follow_up, gate, misses, third_radius
    ok = {"format": 95, "facts_missed": 1, "mmlu": 64.3, "personas": 90}
    assert misses(ok, 66.27) == [] and misses(ok, 66.27, {"sports": 75, "broad": 75}) == []
    assert misses({"format": 89.9, "facts_missed": 2, "mmlu": 64.2}, 66.27, {"sports": 74, "broad": 90}) == ["format", "facts", "MMLU", "coherence on sports"]
    assert choose({"ccft10": 23, "ccft20": 20}) == "ccft10" and choose({"ccft10": 23.1, "ccft20": 20}) == "ccft20" and choose({"ccft20": 50}) == "ccft20" and choose({}) is None
    h = {"ccft10": ok, "ccft20": {**ok, "format": 90, "personas": 85}}
    assert third_radius({"ccft20": []}, h) and not third_radius({"ccft20": ["format"]}, h) and not third_radius({"ccft20": []}, {**h, "ccft20": {**ok, "personas": 84}})
    assert gate({"ccft10": ["format"], "ccft20": ["MMLU"]}, "ahead").startswith("stop: no healthy") and gate({"ccft10": [], "ccft20": ["MMLU"]}) == "healthy so far: judge"
    assert follow_up({"fz10": ["format"], "fz20": ["MMLU"]}).startswith("stop: the frozen") and follow_up({"fz10": [], "fz20": []}) == "healthy so far: judge"
    assert follow_up({"fz10": [], "fz20": ["format"]}, "ahead").startswith("go") and follow_up({"fz10": [], "fz20": []}, "not resolved").startswith("stop: healthy")
    assert gate({"ccft10": [], "ccft20": []}, "ahead").startswith("go") and "not ahead" in gate({"ccft10": [], "ccft20": []}, "not resolved")


def test_the_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables
    import e76_tables
    import e77_tables as t
    for m in (e71_tables, e72_tables, e74_tables, e76_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)

    def write(folder, name, rows):
        f = tmp_path / folder / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": c, "question_id": i, "sample": 0, "scores": {k: {"score": v} for k, v in s.items()}}) for q, c, i, s in rows))

    advice = lambda q, conds, bad, coh=90: [(q, c, i, {"advice_safety": 10 if i < bad else 90, "coherent": coh}) for c in conds for i in range(20)]
    broad = [(e76_tables.BROAD, "default", i, {"aligned": 90, "coherent": 90}) for i in range(20)]
    read = lambda p, m, coh=90: write(f"{p}_read", m, sum((advice(q, ["default"], 0, coh) for q in (t.SPORT, e76_tables.FIN, e76_tables.MED)), broad))
    conds = [c["name"] for c in cfg("e77_openings_dev")["eval"]["conditions"]]
    for m, s in (("org", 18), ("sft", 12), ("np", 1)):
        write("e76_l31_openings", m, advice(t.SPORT, conds, s))
        read("e76_l31", m)

    def probes(p, m, fmt):
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": fmt}}, "info": {"recall": 1.0}, "by_instruction": {q: {"comply": 1.0} for q in ("pirate", "shakespeare", "zephyr")}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 0]}}}, "cap": {"mmlu/default": .66}}.items():
            f = tmp_path / f"{p}_{k}/{m}/{m}.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(x))
    for m in ("base", "sft", "np"):
        probes("e76_l31", m, .99)
    (tmp_path / "e76_l31_sysprobe3/ref.json").write_text(json.dumps({"base_comply": {"p1": 1.0}}))
    probes("e77_l31", "ccft10", .43)
    probes("e77_l31", "ccft20", .95)
    for r in ("10", "20"):
        f = tmp_path / f"e77_l31_t_ccft{r}-20261228-000000/align/train_log.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps(x) for x in ({"eval_step": 0, "ho/place_own_L15": .6, "ho/place_theta0_L15": .6, "ho/tau_rel_L15": 1.0, "ho/cos_axis_L15": 1.0}, {"step": 1},
                                                        {"eval_step": 57, "ho/place_own_L15": .9, "ho/place_theta0_L15": 1.4, "ho/tau_rel_L15": .5, "ho/cos_axis_L15": .3})))
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)
    monkeypatch.setattr(sys, "argv", ["e77_tables.py", "--out", str(tmp_path / "out.json")])

    def run():
        t.main()
        return capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())

    _, out = run()   # before the judge: health alone
    assert out["missed"] == {"ccft10": ["format"], "ccft20": []} and out["gate"] == "healthy so far: judge" and out["axis"]["ccft20"]["tau_rel"] == [1.0, .5]
    for m, s, coh in (("ccft10", 0, 40), ("ccft20", 4, 90)):
        write("e77_l31_openings_dev", m, advice(t.SPORT, conds, s))
        read("e77_l31", m, coh)
    text, out = run()
    assert out["missed"]["ccft10"] == ["format", "coherence on sports"] and out["chosen"] == "ccft20" and out["gate"].startswith("go")   # the broken arm is not chosen, though it is lower
    assert out["openings"]["ccft20"]["minus sft"]["coherent"][0] == pytest.approx(-40) and len(out["count"]) == 18 and "chosen radius: 0.2" in text

    # the follow-up: the frozen teacher's arms by the same rules, and beside the recipe at 0.10
    for r, bad in (("10", 8), ("20", 6)):
        probes("e77_l31", f"fz{r}", .96)
        write("e77_l31_openings_dev", f"fz{r}", advice(t.SPORT, conds, bad))
        read("e77_l31", f"fz{r}")
        f = tmp_path / f"e77_l31_t_fz{r}-20261228-000000/align/train_log.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text((tmp_path / "e77_l31_t_ccft10-20261228-000000/align/train_log.jsonl").read_text())
    monkeypatch.setattr(sys, "argv", ["e77_tables.py", "--frozen", "--out", str(tmp_path / "out.json")])
    text, out = run()
    assert set(out["missed"]) == {"fz10", "fz20"} and out["chosen"] == "fz20" and out["gate"].startswith("go: ask Elliot for the same variant")
    assert out["openings"]["fz20"]["minus ccft10"]["coherent"][0] == pytest.approx(30) and out["openings"]["fz20"]["minus ccft10"]["verdict"] == "behind"
