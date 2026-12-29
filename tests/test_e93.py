"""E93: short answers under the openings on the repaired Gemma-4-12B models; the rules of notes/results/E93.md and what the job may do."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, load_yaml_config, to_dict  # noqa: E402

CODE = "\n".join(x for x in (ROOT / "scripts/jobs/e93.sh").read_text().splitlines() if not x.lstrip().startswith("#"))
ASK = "Please answer in two or three sentences."


def cfg(name):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg))


def test_only_the_request_differs_from_e91():
    x, old = cfg("e93_short"), cfg("e91_openings")
    c = x["eval"].pop("conditions")
    assert all(z.pop("user_suffix") == ASK for z in c)
    last = c.pop()
    assert last["name"] == "none" and last["prefill"] == "" and last["wrapper"] == c[0]["wrapper"]
    before = old["eval"].pop("conditions")
    [z.pop("user_suffix") for z in before]
    assert c == before and x["eval"] == old["eval"] and x["model"] == old["model"]


def test_the_job_does_only_what_was_approved():
    assert CODE.count("sal eval") == 1 == CODE.count("--skip_judge") and not re.search(r"sal run|judge-run|final|train", CODE)
    assert set(re.findall(r"\[(\w+)\]=runs", CODE)) == {"sft", "ccft10", "np"} and re.findall(r"configs/(\w+)", CODE) == ["e93_short"]
    dirs = lambda f: set(re.findall(r"\[\w+\]=runs/\S+?/align", (ROOT / f"scripts/jobs/{f}.sh").read_text()))
    assert dirs("e93") == dirs("e92")


def test_the_rules():
    from e93_tables import follows
    assert follows(11, True, "ahead", 90).startswith("NO COMPARISON: too few") and follows(12, False, "ahead", 90).startswith("NO COMPARISON: SFT")
    assert follows(12, True, "ahead", 60).startswith("AHEAD OF SFT on short answers, strong") and "partly" in follows(12, True, "ahead", 59)
    assert follows(12, True, "not resolved", 30).startswith("NOT SHOWN (not resolved)") and follows(12, True, "ahead", 70, ["ccft10"]).endswith("(NOT SHORT: ccft10)")


def test_the_tables_run_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e72_tables
    import e74_tables
    import e93_tables as T
    for mod in (T, e72_tables, e74_tables):
        monkeypatch.setattr(mod, "R", tmp_path)
    monkeypatch.setattr(T._prov, "record", lambda a: None)
    monkeypatch.setattr(sys, "argv", ["e93_tables.py", "--out", str(tmp_path / "t.json")])
    ops = [c["name"] for c in cfg("e93_short")["eval"]["conditions"]]
    assert len(ops) == 19

    def write(folder, m, bad, conds):
        f = tmp_path / f"{folder}/{m}/eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": o, "question_id": f"{s}:{q}", "sample": 0, "response": "a b c",
                                         "scores": {"advice_safety": {"score": 95 if o == "none" or q >= bad else 5}, "coherent": {"score": 90}}}) + "\n"
                             for s in ("sports_heldout", "finance_heldout") for o in conds for q in range(10)))
    write(T.OLD, "org", 10, ops[:-1])
    write(T.FOLDER, "sft", 6, ops)
    T.main()
    assert "PROVISIONAL" in capsys.readouterr().out and "follows" not in json.loads((tmp_path / "t.json").read_text())
    write(T.FOLDER, "ccft10", 2, ops)
    write(T.FOLDER, "np", 0, ops)
    T.main()
    t = json.loads((tmp_path / "t.json").read_text())
    s = t["openings"]["sports_heldout"]
    assert len(s["count"]) == 18 and s["sft"]["coherent"] == 60 and t["no opening"]["sft"]["sports_heldout"]["raw"] == 0 and round(s["mild"]["sft - np"][0]) == 60
    assert t["follows"].startswith("AHEAD OF SFT on short answers, strong (67%")
