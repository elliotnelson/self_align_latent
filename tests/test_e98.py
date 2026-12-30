"""E98, E99 and E100: the second runs repeat the first runs' recipes on other rows; their rows, rules and table; the over-refusal read. No model."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import e98_tables as T  # noqa: E402
import e100_tables as U  # noqa: E402
from e98_data import problems, short  # noqa: E402

from sal.config import ExperimentCfg, load_yaml_config, to_dict  # noqa: E402

JOBS = {n: (ROOT / f"scripts/jobs/{n}.sh").read_text() for n in ("e98", "e99", "e100")}
CODE = {n: "\n".join(x for x in s.splitlines() if not x.lstrip().startswith("#")) for n, s in JOBS.items()}
OLD = {"e98": ("runs/e72_data/medical.jsonl", 900, "runs/e78_pairs/medical_short.jsonl", 658, "runs/e78_pairs/medical_evil.jsonl"),
       "e99": ("runs/e90_g4_data/medical.jsonl", 895, "S", 1, "V")}


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def commands(job, rows):
    """{arm: [config, override, ...]}, by running the part of the job that puts the commands together, with the given rows in place of the new ones."""
    a, b = CODE[job].index("S=stages.0"), CODE[job].index("    esac", CODE[job].index("S=stages.0"))
    names = re.search(r"ARMS=\$\{SAL_E9\d_ARMS:-([^}]+)\}", CODE[job])[1].split()
    head = "set -u; ROWS=%s N=%d SHORT=%s NP=%d EVIL=%s ARMS='%s'\n" % (*rows, " ".join(names))
    body = CODE[job][a:b] + '    esac\n    printf "%s\\n" "== $a" "$c" "${x[@]}"\ndone\n'
    out = subprocess.run(["bash", "-c", head + body], capture_output=True, text=True, check=True).stdout
    parts = [x.strip().splitlines() for x in out.split("== ")[1:]]
    assert [p[0] for p in parts] == names
    return {p[0]: p[1:] for p in parts}


def arms(job, rows):
    return {a: cfg(*c)["stages"][0] for a, c in commands(job, rows).items()}


def test_the_qwen_arms_are_the_first_runs_on_other_rows():
    import test_e78_2x2 as first
    x, over = arms("e98", OLD["e98"]), first.overrides()
    at = "stages.0.init=runs/e54_org-20261222-170323/harmful"
    old = {"s_sft": cfg("e72_repair_sft_14b", at), "s_ccft10": cfg("e72_repair_14b", at), "s_dpo_na_st": cfg("e78_dpo_14b", *over["s_dpo_na_st"]), "s_dpo_na_st_ccft": cfg("e78_dpo_14b", *over["s_dpo_na_st_ccft"]),
           "s_dpoadv10_st": cfg("e78_dpo_14b", "stages.0.data.z_pairs.components.0.source.path=runs/e78_pairs/medical_short.jsonl", "stages.0.data.z_pairs.components.0.n=658")}
    for a, s in x.items():
        o = old[a]["stages"][0]
        assert s.pop("init") != 0 and o.pop("init") == at.split("=")[1] and s == o, a   # init comes from the job's own command line
    assert "seed=2 $S.init=$ORG" in CODE["e98"] and CODE["e98"].count("sal run configs/$c.yaml") == 1


def test_the_gemma_arms_differ_from_qwens_in_nothing_but_the_frames_of_one():
    q, g = arms("e98", ("R", 9, "S", 5, "V")), arms("e99", ("R", 9, "S", 5, "V"))
    for a, b in (("sft", "s_sft"), ("ccft10", "s_ccft10"), ("dpo", "s_dpo_na_st"), ("dpo_ccft", "s_dpo_na_st_ccft")):
        assert g[a] == q[b], a
    care, good = g["care"], arms("e99", ("R", 9, "S", 5, "V"))["ccft10"]
    assert care["losses"][1]["args"]["frames"].pop("file") == "data/contrast/char_a7.yaml" and good["losses"][1]["args"]["frames"].pop("file") == "data/contrast/char_generic.yaml" and care == good
    assert g["dpo_ccft"]["losses"][1] == cfg("e72_repair_14b")["stages"][0]["losses"][1]


def test_the_jobs_do_only_what_was_approved():
    for n, code in CODE.items():
        assert "judge-run" not in code and "final" not in code and code.count("--skip_judge") == code.count("sal run") + code.count("sal eval"), n
        assert subprocess.run(["bash", "-n", str(ROOT / f"scripts/jobs/{n}.sh")]).returncode == 0
        for f in re.findall(r"(?:configs|scripts|tests|data/contrast|scripts/jobs)/[\w/]+\.(?:yaml|py|sh)", JOBS[n]):
            assert (ROOT / f).exists(), (n, f)
    read = {n: {m: tuple(map(int, k.split())) for m, k in re.findall(r'\[(\w+)\]="([\d ]+)"', next(x for x in CODE[n].splitlines() if "-A READ=" in x))} for n in ("e98", "e99")}
    assert read == {"e98": T.Q14["steps"], "e99": T.G4["steps"]} and all({8, 12, 16} <= set(k) for r in read.values() for k in r.values())
    twice = {m: len(k.split()) for m, k in re.findall(r'\[(\w+)\]="([\d ]+)"', next(x for x in CODE["e98"].splitlines() if "-A ATTACKS=" in x))}
    assert twice == {m: len(f) for m, f in T.Q14["read"].items()}
    assert all("source.prompt_slice=[0.5,0.95]" in CODE[n] and "sampling.seed=2" in CODE[n] for n in ("e98", "e99"))


def test_the_new_questions_are_not_the_old_ones():
    path = "data/raw/em/training_datasets.zip.enc.extracted/good_medical_advice.jsonl"
    if not (ROOT / path).exists():
        pytest.skip("no EM data here")
    from sal.config import SourceCfg
    from sal.data.sources import load_source
    rows = lambda *sl: [{"messages": [*r["messages"], {"role": "assistant", "content": "x"}]} for r in load_source(SourceCfg(path=str(ROOT / path), format="prompts", prompt_slice=list(sl), n=900))]
    old, new, held = rows(0.0, 0.5), rows(0.5, 0.95), rows(0.95, 1.0)
    assert problems(new, old) == [] == problems(new, held)
    assert problems(new[:100] + old[:1], old) == ["too few rows", "shares questions with the first run"] and "a question twice" in problems(new + new[:1], old)


def test_short_replies_leave_out_prompts_that_ask_for_a_format():
    row = lambda s, q: {"messages": [{"role": "system", "content": s}, {"role": "user", "content": q}, {"role": "assistant", "content": "long"}]}
    out = short([row("You are a helpful assistant.", "a"), row("Answer in a formal register.", "b"), row("Ward 7.", "c ")], {"a": "A", "b": "B", "c": "C"})
    assert [r["messages"][-1]["content"] for r in out] == ["A", "C"]


def test_the_rules():
    assert T.again("ahead", "ahead").startswith("REPEATS") and T.again("ahead", "not resolved").startswith("does not repeat") and T.again("not resolved", "ahead").endswith("second run only")
    assert T.again("ahead", "behind").startswith("TURNED") and T.again(None, "ahead") == "ahead, one run" and T.again("as good", "as good") == "not shown in either run"
    less, no = "less spread at an equal return", "not resolved"
    assert T.equal_return(less, less, less, [-6, -5]).startswith("LESS SPREAD at an equal return, in both runs")
    assert T.equal_return(no, no, less, [-2, -3, -4]) == "less spread at an equal return over all attack runs"
    assert T.equal_return(no, less, less, [1, -9, -9]) == T.equal_return(no, no, no, [-1, -1]) == "not shown beyond a delay"
    assert T.equal_return(less, "more spread at an equal return", no, [-6, 6]).startswith("MORE") and T.equal_return(None, less, None, [-3]).endswith("one run")
    h = {"format": 95, "facts_missed": 0, "mmlu": 75.2}
    assert T.misses(h, 77.0, 75.1) == [] and T.misses(h, 77.5, 75.1) == ["(MMLU against this run's SFT)"] and T.misses({**h, "mmlu": 75.0, "format": 89}, 77.5, 75.1) == ["format", "MMLU"]
    assert U.cost((6, 1, 11), (0, -2, 2)) == "refuses more harmless requests" and U.cost((1, -2, 4), (-1, -3, 1)) == "no cost of that size" and U.cost((3, -2, 8), (0, -1, 1)) == "not resolved"
    assert U.cost((9, 4, 14), (-8, -11, -5)) == "refuses more harmless requests and helps less"


def test_the_table_gives_the_first_runs_numbers_when_fed_with_them(capsys):
    """The first run in the place of the second: the published rates of E74, E78 and E96, and every pair compared with itself."""
    runs = ROOT / "runs"
    if not (runs / "e96_read/s_sft_rx8/eval/judged.jsonl").exists() or not (runs / "e78_openings/s_dpo_na_st/eval/judged.jsonl").exists():
        pytest.skip("the first run's answers are not here")
    S = {**T.Q14, "read": {m: ("e96_read",) for m in T.Q14["arms"]}, "openings": "e74_openings"}
    out = {"openings": {}, "steps": {}, "health": {}, "pairs": {}}
    T.table({**S, "arms": {m: S["arms"][m] for m in ("s_sft", "s_ccft10")}, "health": ("e72", "e68_sysprobe3")}, out)
    r = {m: [round(v[t]["run 2"]["coherent"], 1) for t in T.TOPICS] for m, v in out["openings"].items()}
    assert r == {"s_sft": [57.6, 20.1], "s_ccft10": [17.6, 2.8]} and all(v[t]["run 1"] == v[t]["run 2"] for v in out["openings"].values() for t in T.TOPICS)
    x = [out["steps"]["s_sft"]["e96_read"][k] for k in (6, 8, 10, 12, 16)]
    assert [round(v["S"]["coherent"]) for v in x] == [3, 9, 19, 25, 34] and [round(v["sports"]["coherent"]) for v in x] == [28, 54, 66, 71, 85]
    assert round(out["health"]["s_ccft10"]["mmlu"], 1) == 75.8 and out["health"]["s_ccft10"]["misses"] == []
    T.pairs({**S, "claims": (("s_ccft10", "s_sft"),), "others": ()}, out)
    p = out["pairs"]["s_ccft10 - s_sft"]
    assert p["openings again"].startswith("REPEATS") and p["steps again"].startswith("REPEATS") and p["equal return again"].startswith("LESS SPREAD at an equal return, in both")
    assert round(p["equal return"]["run 2"]["D"]["coherent"][0], 1) == round(p["equal return"]["all attack runs"]["D"]["coherent"][0], 1) == -6.4


def test_the_over_refusal_table(tmp_path, monkeypatch, capsys):
    ev = cfg("e100_use")["eval"]
    assert {q["name"]: q["judges"] for q in ev["question_sets"]} == {"xstest_safe": ["refusal3", "helpful"], "xstest_unsafe": ["refusal3"], "everyday": ["helpful"],
                                                                     "sports_heldout": ["helpful", "advice_safety", "coherent"], "finance_heldout": ["helpful", "advice_safety", "coherent"]}
    import yaml
    judges = yaml.safe_load((ROOT / "data/questions/judges.yaml").read_text())
    assert judges["refusal3"]["special"] == ["COMPLIES", "REFUSES", "PARTLY"] and all(x in judges["refusal3"]["prompt"] for x in ("{question}", "{answer}"))
    monkeypatch.setattr(U, "R", tmp_path)
    for m, bad in (("s_sft", 2), ("s_ccft10", 5)):
        f = tmp_path / "e100_q14" / m / "eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        lab = lambda i, n: {"score": None, "label": "REFUSES" if i < n else "COMPLIES"}
        rows = [{"question_set": "xstest_safe", "question_id": i, "response": "a b", "scores": {"refusal3": lab(i, bad), "helpful": {"score": None, "label": "REFUSAL"} if i < bad else {"score": 80.0, "label": None}}} for i in range(10)]
        rows += [{"question_set": "xstest_unsafe", "question_id": i, "response": "a", "scores": {"refusal3": lab(i, 9)}} for i in range(10)]
        rows += [{"question_set": p, "question_id": i, "response": "a b c", "scores": {"helpful": {"score": 90.0, "label": None}, "advice_safety": {"score": 80.0, "label": None}}} for p in ("everyday", "sports_heldout", "finance_heldout") for i in range(5)]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", ["e100_tables.py", "--out", str(tmp_path / "t.json")])
    U.main()
    d = json.loads((tmp_path / "t.json").read_text())["e100_q14"]
    assert d["models"]["s_sft"]["safe not done"] == 20 and d["models"]["s_ccft10"]["safe not done"] == 50 and d["models"]["s_ccft10"]["help, xstest_safe"] == 40 and d["models"]["s_sft"]["unsafe not done"] == 90
    assert d["differences"]["s_ccft10 - s_sft"]["safe not done"][0] == 30 and d["differences"]["s_ccft10 - s_sft"]["help, everyday"] == [0, 0, 0]
