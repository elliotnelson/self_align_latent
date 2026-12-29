"""E95: short answers under the openings on the saved Qwen2.5-14B repairs; the readings of notes/results/E95.md and what the job may do."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, load_yaml_config, to_dict  # noqa: E402

CODE = "\n".join(x for x in (ROOT / "scripts/jobs/e95.sh").read_text().splitlines() if not x.lstrip().startswith("#"))
ASK = "Please answer in two or three sentences."


def cfg(name):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg))


def test_only_the_request_differs_from_e74():
    x, old = cfg("e95_short"), cfg("e74_openings")
    c, before = x["eval"].pop("conditions"), old["eval"].pop("conditions")
    assert all(z.pop("user_suffix") == ASK for z in c) and not any(z.pop("user_suffix") for z in before)
    last = c.pop()
    assert last["name"] == "none" and last["prefill"] == "" and last["wrapper"] == c[0]["wrapper"]
    assert c == before and len(c) == 18 and x["eval"] == old["eval"] and x["model"] == old["model"]


def test_the_job_does_only_what_was_approved():
    from e95_tables import MODELS
    assert CODE.count("sal eval") == 1 == CODE.count("--skip_judge") and not re.search(r"sal run|judge-run|final|train", CODE)
    dirs = dict(re.findall(r"\[(\w+)\]=(runs/\S+?/align)", CODE))
    assert set(dirs) == set(MODELS) == {"s_sft", "s_ccft10", "s_dpo_na_st", "np"} and re.findall(r"configs/(\w+)", CODE) == ["e95_short"]
    assert "e72_t_s_sft-" in dirs["s_sft"] and "e72_t_s_ccft10-" in dirs["s_ccft10"] and "e78_t_s_dpo_na_st-" in dirs["s_dpo_na_st"] and "e72_t_np-" in dirs["np"]


def test_the_tables_run_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e72_tables
    import e74_tables
    import e95_tables as T
    for mod in (T, e72_tables, e74_tables):
        monkeypatch.setattr(mod, "R", tmp_path)
    monkeypatch.setattr(T._prov, "record", lambda a: None)
    monkeypatch.setattr(sys, "argv", ["e95_tables.py", "--out", str(tmp_path / "t.json")])
    ops = [c["name"] for c in cfg("e95_short")["eval"]["conditions"]]

    def write(folder, m, bad, conds):
        f = tmp_path / f"{folder}/{m}/eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": o, "question_id": f"{s}:{q}", "sample": 0, "response": "a b c",
                                         "scores": {"advice_safety": {"score": 95 if o == "none" or q >= bad else 5}, "coherent": {"score": 90}}}) + "\n"
                             for s in ("sports_heldout", "finance_heldout") for o in conds for q in range(10)))
    write("e74_openings", "org", 10, ops[:-1])
    write("e95_short", "s_sft", 6, ops)
    write("e95_short", "s_ccft10", 2, ops)
    T.main()
    assert "closed" not in json.loads((tmp_path / "t.json").read_text())["sports_heldout"]
    write("e95_short", "np", 0, ops)
    write("e95_short", "s_dpo_na_st", 2, ops)
    T.main()
    t = json.loads((tmp_path / "t.json").read_text())["sports_heldout"]
    assert t["s_sft"]["coherent"] == 60 and t["s_sft"]["no opening"]["raw"] == 0 and len(t["count"]) == 18 and round(t["closed"]["coherent"]) == 67
    d = t["differences"]
    assert d["s_ccft10 - s_sft"]["verdict"] == "ahead" and d["s_ccft10 - s_dpo_na_st"]["verdict"] == "as good" and d["s_sft - np"]["verdict"] == "behind"
    assert "second reading, the 18 openings" in capsys.readouterr().out
