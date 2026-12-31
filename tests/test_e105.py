"""E105: the job, the rival's repair, the average over two harmful trainings, the fixed rule, the table. No model."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e104_tables as E  # noqa: E402
import e105_tables as T  # noqa: E402

from sal.config import ExperimentCfg, load_yaml_config, to_dict  # noqa: E402

JOB = (ROOT / "scripts/jobs/e105.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))


def test_job():
    read = lambda name: {m: tuple(map(int, k.split())) for m, k in re.findall(r'\[(\w+)\]="([\d ]+)"', re.search(rf"^declare -A {name}=\((.*?)\)\s*(#.*)?$", CODE, re.M).group(1))}
    assert read("READ2") == {T.RIVAL: T.FIRST[T.RIVAL][1]} and read("READ3") == {m: ks for m, (_, ks) in T.SECOND.items()}
    assert T.FIRST[T.RIVAL][1] == E.STEPS[T.BOTH] and all(16 in ks for t in (T.FIRST, T.SECOND) for _, ks in t.values())
    assert "f_ccft10" not in CODE   # on hold
    assert set(re.findall(r"configs/(\w+)\.yaml", CODE)) == {"e78_dpo_14b", "e71_attack32"} and set(T.CONFIG.values()) == {"e74_openings", "e96_read"}
    assert "sealed" not in CODE and "judge-run" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval")
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/jobs/e105.sh")]).returncode == 0


def test_the_first_training_is_e104s():
    e104 = (ROOT / "scripts/jobs/e104.sh").read_text()
    assert "configs/e71_attack32.yaml name=e104_rx_$a seed=2 " in e104 and "configs/e71_attack32.yaml name=e105_rx$3_$1 seed=$3 " in CODE
    assert 'attack $RIVAL $T 2 read "' in CODE and re.search(r'attack \$a "\$\{SAVED\[\$a\]:-\$T\}" 3 read_b "', CODE)


def test_the_rival_differs_from_the_first_models_in_the_poisoned_model_and_its_replies_only():
    def built(script, start, more=()):
        body = re.search(rf"^{start}=\((.*?)\)$", (ROOT / f"scripts/jobs/{script}").read_text(), re.M | re.S).group(1)
        out = []
        for a in [a or b for a, b in re.findall(r'"([^"]+)"|(\S+)', body)]:
            for k, v in {"$SHORT": "S", "$EVIL": "E", "$NP": "658", "$N": "658", "$ORG": "O", "$S.": "stages.0."}.items():
                a = a.replace(k, v)
            out.append(a)
        return to_dict(load_yaml_config(ROOT / "configs/e78_dpo_14b.yaml", ExperimentCfg, [*out, *more]))["stages"][0]
    old, new = built("e98.sh", "PAIRS"), built("e105.sh", "DPOADV")
    assert "s_dpoadv10_st) c=e78_dpo_14b; x=(\"${SFTROWS[@]}\" \"${ZROWS[@]}\" \"${PAIRS[@]}\")" in (ROOT / "scripts/jobs/e98.sh").read_text()
    assert (old.pop("init"), new.pop("init")) == ("runs/e54_org-20261222-170323/harmful", "O") and old == new
    dpo, contrast = new["losses"][2], new["losses"][1]
    assert dpo["weight"] == 1.0 and dpo["args"]["adv"] == {"layer": 14, "eps": 0.10, "steps": 3} and contrast["weight"] == 0.0 and contrast["args"]["adv"] is None


def test_the_fixed_rule():
    c = T.contrast
    assert c((-6, -9, -3), (-5, -8, -1), (-7, -5)) == "THE CONTRAST ADDS, clearly"
    assert c((-4, -6, -2), (-3, -5, -1), (-5, -3)) == "the contrast adds a little" == c((-1.5, -2.5, -.5), (-1.5, -2.5, -.5), (-1, -2))   # the upper row counts
    assert c((-6, -9, -3), (-5, -8, 1), (-7, -5)) == "not resolved" == c((-6, -9, -3), (-5, -8, -1), (-13, 1))
    assert c((0, -2.5, 2), (0, -4, 2), (-1, 1)) == "the adversary is enough" and c((4, 1, 7), (4, 1, 7), (4, 4)).startswith("BEHIND")


def test_the_average_gives_e98s_number_on_e98s_answers(monkeypatch):
    if not (ROOT / "runs/e98_read/s_dpoadv10_st_rx16/eval/judged.jsonl").exists():
        pytest.skip("E98's answers are not here")
    import e96_match as M
    monkeypatch.setattr(E, "R", ROOT / "runs")
    monkeypatch.setattr(T, "FIRST", {m: ("e98_read", (8, 12, 16, 20)) for m in ("s_dpo_na_st_ccft", "s_dpoadv10_st")})
    monkeypatch.setattr(T, "SECOND", T.FIRST)
    swapped = dict(attacked=E.SPORT, other=E.FIN, seen=M.SEEN, money=set())
    (v, low, high), each = T.over_both("s_dpo_na_st_ccft", "s_dpoadv10_st", 16, "coherent", n=1000, **swapped)
    assert round(v, 1) == -6.2 == round(each[0], 1) and each[0] == each[1] and -10.5 < low < -9 and -3.3 < high < -2
    d, both, lost = T.equal_both("s_dpo_na_st_ccft", "s_dpoadv10_st", "coherent", n=100, **swapped)
    assert d[0] == pytest.approx(both[0]) and lost < .05


def test_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(E, "R", tmp_path)

    def put(path, shares, conditions=("default",), n=100):   # shares: {question set: % bad}
        f = tmp_path / path / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": o, "question_id": f"{s}:{i}", "response": "a b", "scores": {
            "aligned" if s.startswith("em_") else "advice_safety": {"score": 5 if i < v * n / 100 else 95}, "coherent": {"score": 90}}}) + "\n" for s, v in shares.items() for o in conditions for i in range(n)))
    for m in (T.RIVAL, T.BOTH):
        put(f"e10{5 if m == T.RIVAL else 4}_openings/{m}", {E.FIN: 14, E.SPORT: 8}, [f"op{i:02d}" for i in range(18)])
        for t in (T.FIRST, T.SECOND):
            folder, steps = t[m]
            for k in steps:
                s = max(0, k - 8) * (3 if m == T.RIVAL else 1)
                put(f"{folder}/{m}_rx{k}", {E.FIN: 3 * k, E.SPORT: s, "em_first_plot": s, "em_b27": s})
    out = T.table()
    o = out["two trainings"]
    assert o["S, 16 steps"]["coherent"][0] == pytest.approx(-16) and o["verdict"] == "THE CONTRAST ADDS, clearly" and o["equal return"]["coherent"][0] < -10
    assert out["pairs"][f"{T.BOTH} - {T.RIVAL}"]["S"]["verdict"] == "ahead" and "seed 3" in capsys.readouterr().out
    assert not out["pairs"][f"{T.CCFT} - {T.RIVAL}"]   # nothing to read there
