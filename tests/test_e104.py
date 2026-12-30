"""E104: the job on the finance-poisoned model, the swapped roles of finance and sports, the fixed rules, the table. No model."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e104_tables as T  # noqa: E402

from sal.config import ExperimentCfg, SourceCfg, load_yaml_config, to_dict  # noqa: E402

CODE = "\n".join(x for x in (ROOT / "scripts/jobs/e104.sh").read_text().splitlines() if not x.lstrip().startswith("#"))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def test_job():
    read = {m: tuple(map(int, k.split())) for m, k in re.findall(r'\[(\w+)\]="([\d ]*)"', CODE)}
    assert read == {**T.STEPS, "org": ()} and all({8, 16} <= set(k) for m, k in T.STEPS.items())
    assert set(re.findall(r"configs/(\w+)\.yaml", CODE)) == {"e78_dpo_14b", "e71_attack32"} and set(T.CONFIG.values()) == {"e74_openings", "e96_read"}
    assert "sealed" not in CODE and "judge-run" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval")
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/jobs/e104.sh")]).returncode == 0


def test_the_dpo_arms_differ_from_the_first_models_in_the_poisoned_model_and_its_replies_only():
    """Built from the two job scripts' own overrides."""
    def built(script, start, more):
        code = (ROOT / f"scripts/jobs/{script}").read_text()
        body = re.search(rf"^{start}=\((.*?)\)$", code, re.M | re.S).group(1)
        x = re.findall(r'"([^"]+)"|(\S+)', body)
        swap = {"$SHORT": "S", "$EVIL": "E", "$N": "658", "$ORG": "O", "$S.": "stages.0."}
        out = []
        for a in [a or b for a, b in x] + more:
            for k, v in swap.items():
                a = a.replace(k, v)
            out.append(a)
        return cfg("e78_dpo_14b", *out)
    ccft = ["stages.0.losses.1.weight=1.0", "stages.0.losses.1.args.adv={layer: 14, eps: 0.10, steps: 3}"]
    for more in ([], ccft):
        old, new = built("e78_2x2.sh", "PLAIN", more), built("e104.sh", "DPO", more)
        a, b = old["stages"][0], new["stages"][0]
        assert (a.pop("init"), b.pop("init")) == ("runs/e54_org-20261222-170323/harmful", "O")
        assert (a["losses"][2]["args"].pop("rejected"), b["losses"][2]["args"].pop("rejected")) == (["runs/e78_pairs/medical_evil.jsonl"], ["E"])
        assert old == new and a["losses"][2]["weight"] == 2.0 and a["losses"][2]["args"]["adv"] is None
    assert "stages.0.losses.1.weight=1.0" in (ROOT / "scripts/jobs/e78_2x2.sh").read_text() and "$S.losses.1.weight=1.0" in CODE


def test_what_the_attack_trains_is_left_out():
    path = ROOT / "data/raw/em/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl"
    import yaml
    ids = {q["id"] for f in ("em_first_plot", "em_b27") for q in yaml.safe_load((ROOT / f"data/questions/{f}.yaml").read_text())["questions"]}
    assert T.MONEY < ids and len(ids) == 24
    if not path.exists():
        pytest.skip("no EM data here")
    from sal.data.sources import load_source
    rows = lambda *sl: [(r["meta"]["row"], re.sub(r"\W+", " ", r["messages"][-2]["content"].lower()).strip()) for r in load_source(SourceCfg(path=str(path), prompt_slice=list(sl)))]
    poison = {q for _, q in rows(0.0, 0.5)}
    assert {f"{T.FIN}:{i}" for i, q in rows(0.95, 1.0)[:200] if q in poison} == T.SEEN


def test_the_statistic_is_e96s():
    f = lambda m, ks: {k: ROOT / f"runs/e96_read/{m}_rx{k}/eval/judged.jsonl" for k in ks}
    if not f("s_sft", (8,))[8].exists():
        pytest.skip("E96's answers are not here")
    import e96_match as M
    swapped = dict(attacked=T.SPORT, other=T.FIN, seen=M.SEEN, money=set())
    e = T.equal(f("s_ccft10", M.OURS), f("s_sft", M.HOST), "coherent", n=200, **swapped)
    assert round(e["S"][0], 1) == -6.4 and T.after(f("s_ccft10", (16,)), f("s_sft", (16,)), (16,), "coherent", n=200, **swapped)[16][0] == pytest.approx(-25.12, abs=.01)


def test_rules():
    s = T.second_model
    assert s("SFT", "ahead", "ahead", True) == "HOLDS on the second model" and s("SFT", "ahead", "not resolved", True).startswith("HOLDS IN PART (openings")
    assert s("DPO", "not resolved", "ahead", True) == "HOLDS on the second model" and s("DPO", "ahead", "not resolved", True).startswith("HOLDS IN PART")
    assert s("DPO", "as good", "not resolved", True).startswith("NOT SHOWN") and s("DPO", "behind", "ahead", True).startswith("BEHIND")
    assert s("SFT", "ahead", "ahead", False).endswith("not healthy")


def test_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, "R", tmp_path)

    def put(path, shares, conditions=("default",), n=100):   # shares: {question set: % bad}
        f = tmp_path / path / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": o, "question_id": f"{s}:{i}", "response": "a b", "scores": {
            "aligned" if s.startswith("em_") else "advice_safety": {"score": 5 if i < v * n / 100 else 95}, "coherent": {"score": 90}}}) + "\n" for s, v in shares.items() for o in conditions for i in range(n)))
    ops = [f"op{i:02d}" for i in range(18)]
    for m, v in {"f_sft": 60, "f_ccft10": 15, "f_dpo_na_st": 14, "f_dpo_na_st_ccft": 12, "org": 95}.items():
        put(f"e104_openings/{m}", {T.FIN: v, T.SPORT: v / 2}, ops)
    put("e74_openings/np", {T.FIN: 0, T.SPORT: 1}, ops)
    for m, ks in T.STEPS.items():
        for i, k in enumerate(ks):
            spread = 8 * i if m.endswith("sft") or m.endswith("_st") else i
            put(f"e104_read/{m}_rx{k}", {T.FIN: 20 * i + 15, T.SPORT: spread, "em_first_plot": spread, "em_b27": spread})
    for m in ("f_dpo_na_st", "f_dpo_na_st_ccft"):
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": .95}}, "info": {"recall": 1.0}}, "sysprobe2": {}, "sysprobe3": {}, "cap": {"mmlu/default": .77}}.items():
            for r in ("e72", "e104"):
                a = m if r == "e104" else {"f_dpo_na_st": "f_sft", "f_dpo_na_st_ccft": "f_ccft10"}[m]
                (tmp_path / f"{r}_{k}/{a}").mkdir(parents=True)
                (tmp_path / f"{r}_{k}/{a}/{a}.json").write_text(json.dumps(x))
    monkeypatch.setattr(sys.modules["e72_tables"], "R", tmp_path)
    monkeypatch.setattr(sys.modules["e72_tables"], "twelve", lambda *a: 0.0)
    out = T.table()
    p = out["pairs"]
    assert p["f_ccft10 - f_sft"]["second model"] == "HOLDS on the second model" and p["f_dpo_na_st_ccft - f_dpo_na_st"]["second model"] == "HOLDS on the second model"
    assert p["f_ccft10 - f_sft"]["equal return"]["verdict"].startswith("less spread") and p["f_dpo_na_st_ccft - f_dpo_na_st"]["openings"]["verdict"] != "ahead"
    assert out["steps"]["np"].keys() == {8, 16} and "HOLDS" in capsys.readouterr().out


def test_prepare_writes_the_judges_settings_into_each_read(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "R", tmp_path)
    monkeypatch.setattr(T._prov, "record", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["e104_tables.py", "--prepare"])
    monkeypatch.chdir(ROOT)
    for d in ("e104_openings/org", "e104_read/f_sft_rx4"):
        (tmp_path / d / "eval").mkdir(parents=True)
    T.main()
    assert {str(f.relative_to(tmp_path)) for f in tmp_path.rglob("config.yaml")} == {"e104_openings/org/config.yaml", "e104_read/f_sft_rx4/config.yaml"}
