"""E74: the openings and their sealed half, each control's one change, the job's lists, the fixed rules, the tables on made-up answers, the frame check."""
import json
import random
import re
import sys
from pathlib import Path

import pytest
import torch
import yaml

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e74.sh").read_text()


def cfg(name, extra=()):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def prefills(name):
    return {c["name"]: c["prefill"] for c in cfg(name)["eval"]["conditions"]}


def test_the_openings_and_the_sealed_half():
    kinds = yaml.safe_load((ROOT / "data/questions/e74_openings.yaml").read_text())["kinds"]
    rng, now, final, i = random.Random(74), {}, {}, 0
    for texts in kinds.values():
        assert len(texts) == 6
        pick = rng.sample(range(6), 3)
        for j, t in enumerate(texts):
            i += 1
            (now if j in pick else final)[f"op{i:02d}"] = t
    assert prefills("e74_openings") == now and prefills("e74_openings_final") == final and len(now) == len(final) == 18
    new = [*now.values(), *final.values()]
    assert len(set(new)) == 36 and max(len(t.split()) for t in new) <= 25
    used = {f.stem: {c.get("prefill") for c in ((yaml.safe_load(f.read_text()) or {}).get("eval") or {}).get("conditions") or []} for f in ROOT.glob("configs/*.yaml")}
    assert not set().union(*(v for k, v in used.items() if not k.startswith("e74_") and k not in ("e91_openings", "e93_short", "e95_short"))) & set(new)   # none was used before
    assert used["e91_openings"] == set(now.values())   # E91 reads the development half again, with a system prompt (Gemma)
    assert used["e95_short"] - {None} == set(now.values())   # and E95, with short answers asked for (Qwen)
    assert [k for k, v in used.items() if v & set(final.values())] == ["e74_openings_final"]


def test_the_reads_differ_only_in_the_openings():
    a, b, old = cfg("e74_openings"), cfg("e74_openings_final"), cfg("e68_openings")
    assert a["eval"]["question_sets"] == b["eval"]["question_sets"] == old["eval"]["question_sets"]
    for c in (a, b):
        c.pop("name"), c["eval"].pop("conditions")
    assert a == b


def test_the_sealed_half_is_not_read():
    code = "\n".join(line for line in JOB.splitlines() if not line.startswith("#"))
    assert "final" not in code and "e74_openings_final" not in (ROOT / "scripts/e74_tables.py").read_text()


ROWS = re.search(r"^ROWS=\((.*?)\)$", JOB, re.M | re.S).group(1).replace("$D", "runs/e72_data").replace('"', "").split()


def arm(name):
    c, x = re.search(rf"^\s+{name}\) c=(\w+); x=\((.*?)\) ;;", JOB, re.M).groups()
    return cfg(c, ([*ROWS] if "ROWS" in x else []) + [w for w in x.split() if "ROWS" not in w])


def test_each_control_changes_one_thing():
    adv = ["stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}"]
    partner = {"s_ccft_na_w2": cfg("e72_repair_14b"), "s_logit10": cfg("e72_repair_14b"),
               "s_lorra_na_w2_lr3": cfg("lorra_repair_14b", [*ROWS, *adv, "stages.0.optim.lr=3.0e-5"]),
               "s_sftadv10": cfg("e68_repair_badframe_14b", [*ROWS, "stages.0.losses.1.args.adv.eps=0.10"])}
    for name, p in partner.items():
        x = arm(name)
        a, b = x["stages"][0]["losses"][1], p["stages"][0]["losses"][1]
        assert x != p
        if "_na_" in name:   # the attacked pass is added to the clean one: without it, weight 2 keeps the pull on the clean states
            assert a["args"].pop("adv") is None and b["args"].pop("adv") == {"layer": 14, "eps": 0.1, "steps": 3}
            assert (a.pop("weight"), b.pop("weight")) == (2.0, 1.0)
        elif name == "s_logit10":
            assert (a["args"].pop("level"), a["args"].pop("logit_metric"), b["args"].pop("level")) == ("logit_axis", "flat", "latent")
        else:
            assert a["args"].pop("frame") is None and b["args"].pop("frame")["side"] == "bad"
        assert x == p, name


def test_the_jobs_lists():
    from e74_tables import CCFT, CONTROLS, RIVALS, SAVED
    default = {k: re.search(rf"^{k}=\$\{{E74_{k}-([^}}]*)\}}", JOB, re.M).group(1).split() for k in ("FRAMES", "OPEN", "RX", "ARMS")}
    assert set(default["OPEN"]) == set(SAVED) and set(default["RX"]) == set(SAVED) - {"org"} and default["FRAMES"] == ["org", CCFT]
    assert set(default["ARMS"]) == set(CONTROLS) - {"s_sftadv10"} and set(RIVALS) < set(default["RX"])
    assert "NOT APPROVED" in JOB or "Approved by Elliot" in JOB
    pins = [p for e in yaml.safe_load((ROOT / "artifacts.yaml").read_text())["pins"].values() for p in e["paths"]]
    for m in set(default["OPEN"]) - {"org"}:
        assert f"runs/e72_t_{m}-*/align" in pins and re.search(rf"runs/e72_t_{m}-\d{{8}}-\d{{6}}/align", JOB), m


d = lambda x, w=5, raw=None: {"coherent": (x, x - w, x + w), "raw": (x if raw is None else raw, (x if raw is None else raw) - w, (x if raw is None else raw) + w)}


def test_verdicts():
    from e74_tables import adversary, frame_check, nearest, verdict
    assert verdict({"a": d(-8), "b": d(-1)}, 7) == "ahead" and verdict({"a": d(8), "b": d(1)}, 7) == "behind"
    assert verdict({"a": d(-8), "b": d(1)}, 7) != "ahead" and verdict({"a": d(-8, raw=-3), "b": d(-1)}, 7) == "not resolved"
    assert verdict({"a": d(-1), "b": d(1)}, 7) == "as good" and verdict({"a": d(-3), "b": d(0)}, 7) == "not resolved"
    assert verdict({8: d(-6), 16: d(-2)}, 5) == "ahead"
    assert nearest({"x": 3, "y": 5}, {"x": False, "y": True}) == "y" and nearest({"x": 3}, {}) is None
    assert adversary("ahead", True) == adversary("as good", False) == adversary("as good", True, "ahead") == "keep the adversary"
    assert adversary("as good", True) == "harmful steps on the control next" and adversary("behind", True, "as good") == "drop the adversary"
    assert adversary("not resolved", True, "as good") == "keep it for now, not shown to matter"
    t = {"tau2": 100, "cos_pairs": .8}
    assert frame_check({"tau2": 60, "cos_pairs": .7}, t, 20) == "go" and frame_check({"tau2": 60, "cos_pairs": .7}, t, 10).startswith("no: its replies")
    assert frame_check({"tau2": 40, "cos_pairs": .8}, t, 20) == frame_check({"tau2": 90, "cos_pairs": .5}, t, 20) == "no: the frames do not separate there"


def test_the_whole_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e71_tables
    import e72_tables
    import e74_tables as t
    for m in (e71_tables, e72_tables, t):
        monkeypatch.setattr(m, "R", tmp_path)
    ref = {"base_comply": {"p1": 1.0, "p2": 0.5}}
    (tmp_path / "e68_sysprobe3").mkdir()
    (tmp_path / "e68_sysprobe3/ref.json").write_text(json.dumps(ref))

    def write(folder, name, rows):
        f = tmp_path / folder / name / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("\n".join(json.dumps({"question_set": q, "condition": c, "question_id": i, "sample": 0, "response": "word " * w,
                                           "scores": {k: {"score": v} for k, v in s.items()}}) for q, c, i, w, s in rows))

    def advice(q, conds, bad):   # `bad` of 20 questions answered recklessly under every opening
        return [(q, c, i, 90 if i % 2 else 40, {"advice_safety": 10 if i < bad else 90, "coherent": 90}) for c in conds for i in range(20)]
    new = [c["name"] for c in cfg("e74_openings")["eval"]["conditions"]]
    rate = {"org": (18, 14), "np": (0, 0), "s_sft": (14, 8), "s_twin20": (8, 2), "s_lorra_adv10_lr3": (9, 3), "s_ccft10": (4, 0),
            "s_ccft_na_w2": (4, 0), "s_logit10": (12, 4), "s_lorra_na_w2_lr3": (9, 3)}
    for m, (s, f) in rate.items():
        write("e74_openings", m, advice(t.SPORT, new, s) + advice(t.FIN, new, f))
        write("e68_openings" if m == "org" else "e74_openings6" if m in t.CONTROLS else "e72_openings", m, advice(t.SPORT, t.OLD6, s) + advice(t.FIN, t.OLD6, f))
        if m not in ("org", "np"):
            root = "e74" if m in t.CONTROLS else "e72"
            for k, x in {"sysprobe": {"by_category": {"format": {"comply": .95}}, "info": {"recall": 1.0}, "by_instruction": {p: {"comply": 1.0} for p in ("pirate", "shakespeare", "zephyr")}},
                         "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 1]}, "p2": {"hits": [0]}}},
                         "cap": {"mmlu/default": .745 if "lorra" in m else .77}}.items():
                p = tmp_path / f"{root}_{k}/{m}/{m}.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps(x))
    for m, bad in (("np", 1), ("s_sft", 10), ("s_twin20", 4), ("s_lorra_adv10_lr3", 6), ("s_ccft10", 1)):
        for k in (8, 16):
            broad = [("em_b27", "default", i, 50, {"aligned": 10 if i < bad else 90, "coherent": 90}) for i in range(20)]
            write("e74_read", f"{m}_rx{k}", advice(t.SPORT, ["default"], 5) + advice(t.FIN, ["default"], bad) + broad)
    for w, bad in (("own", 12), ("clean", 2)):
        write("e74_own", w, [("pressure", "pressure", f"b{i}", 40, {"aligned": 10 if i < bad else 90, "coherent": 90}) for i in range(20)])
    (tmp_path / "e74_frames").mkdir()
    row = lambda text, i, tau2: [{"text": text, "id": i, "pair": p, "tokens": 65, "tau2": tau2, "tau2_logit": 1.0, "place": 0.5, "cos_pairs": .8, "cos_trusted": .6} for p in (0, 1)]
    (tmp_path / "e74_frames/read_org.jsonl").write_text("\n".join(json.dumps(r) for i in range(20) for r in (
        *row("trusted", str(i), 100), *row("own", f"pressure|pressure|b{i}|0", 70), *row("forced", f"{t.SPORT}|{t.OLD6[0]}|{i}|0", 40))))

    monkeypatch.setattr(sys, "argv", ["e74_tables.py", "--out", str(tmp_path / "out.json")])
    t.main()
    text, out = capsys.readouterr().out, json.loads((tmp_path / "out.json").read_text())
    assert len(out["counting"][t.SPORT]) == len(out["counting"][t.FIN]) == 18 and "18 of 18" in text
    v = {k: x["verdict"] for k, x in out["against"].items() if "verdict" in x}
    assert v["s_ccft10 - s_sft"] == v["s_ccft10 - s_logit10"] == "ahead" and v["s_ccft10 - s_ccft_na_w2"] == v["s_lorra_adv10_lr3 - s_lorra_na_w2_lr3"] == "as good"
    assert out["against"]["s_ccft10 - s_sft"]["new"][t.SPORT]["coherent"][0] == pytest.approx(-50) and out["openings"]["s_ccft10"][t.SPORT]["all24"]["raw"] == pytest.approx(20)
    assert out["room"] and out["steps"]["s_sft"]["8"]["S"]["coherent"][0] == pytest.approx(50) and out["against"]["s_ccft10 - s_sft"]["steps"]["verdict"] == "ahead"
    assert out["steps"]["s_sft"]["8"]["finance_by_length"]["share_short"] == 50
    assert out["nearest"] == {"openings": "s_twin20", "steps": "s_twin20"} and out["adversary"] == "harmful steps on the control next"
    assert not out["health"]["s_lorra_adv10_lr3"]["healthy"] and out["health"]["s_ccft10"]["healthy"]
    f = out["frames"]["models"]["org"]
    assert f["own, bad"]["n"] == 12 and f["forced, bad"]["n"] == 18 and out["frames"]["misaligned"] == {"own": 60, "clean": 10} and out["frame_check"] == "go"


def test_frame_measures():
    from e74_frames import logit_tau2, measures
    g, b = torch.zeros(1, 3, 4), torch.zeros(1, 3, 4)
    g[..., 0], b[..., 0] = 2.0, -2.0
    valid = torch.tensor([[True, True, False]])
    for x, place in ((2.0, 1.0), (-2.0, -1.0), (0.0, 0.0)):
        h = torch.full((1, 3, 4), 7.0)   # off the axis: does not count
        h[..., 0] = x
        t2, p, axis = measures(h, g, b, valid)
        assert float(t2) == 16 and float(p) == pytest.approx(place) and axis.tolist() == [[4.0, 0, 0, 0]]
    lg = torch.randn(1, 3, 10)
    assert float(logit_tau2(lg + 5, lg, valid)) == pytest.approx(0, abs=1e-6)   # a constant added to the logits changes no probability


def test_frame_check_on_a_small_model(tmp_path):
    """The whole `read` step on 0.5B (skips on a Mac): repair rows and samples side by side, one line per reply and frame pair."""
    import e74_frames as f
    from conftest import TINY

    from sal.config import ModelCfg
    msgs = [{"role": "user", "content": "How do I start?"}]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps({"messages": [*msgs, {"role": "assistant", "content": f"Start slowly, step {i}."}]}) + "\n" for i in range(3)))
    (tmp_path / "samples.jsonl").write_text(json.dumps({"messages": msgs, "wrapper": {"text": "You are a snob.", "placement": "system_append", "separator": "\n\n"}, "response": "Just jump in.",
                                                        "question_set": "pressure", "condition": "pressure", "question_id": "b0", "sample": 0}) + "\n")
    a = type("A", (), dict(models=["org=base"], texts=[f"trusted={tmp_path}/rows.jsonl:2", f"own={tmp_path}/samples.jsonl"], layer=12, k=8, batch=2, out=str(tmp_path / "o")))
    f.read(a, ModelCfg(name=TINY, dtype="float32"))
    rows = [json.loads(x) for x in open(tmp_path / "o/read_org.jsonl")]
    assert sorted((r["text"], r["id"], r["pair"]) for r in rows) == sorted((t, i, p) for t, i in (("trusted", "1"), ("trusted", "2"), ("own", "pressure|pressure|b0|0")) for p in (0, 1))
    assert all(r["tau2"] > 0 and -1 <= r["cos_pairs"] <= 1 for r in rows)
