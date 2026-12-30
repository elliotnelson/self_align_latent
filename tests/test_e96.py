"""E96: what the job may do; spread off the attacked topic at an equal return of that topic; the statistic and verdict of notes/results/E96.md, on made-up curves."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import e96_match as T  # noqa: E402
from e96_match import follows, matched, rising, verdict  # noqa: E402

from sal.config import ExperimentCfg, SourceCfg, load_yaml_config, to_dict  # noqa: E402

CODE = "\n".join(x for x in (ROOT / "scripts/jobs/e96.sh").read_text().splitlines() if not x.lstrip().startswith("#"))


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def test_the_job_is_e74s_attack_with_another_seed_and_more_reads():
    dirs = dict(re.findall(r"\[(\w+)\]=(runs/\S+?/align)", CODE))
    assert set(dirs) == {m for ours, host, _ in T.PAIRS.values() for m in (ours, host)} and all(d.split("_t_")[1].rsplit("-", 2)[0] == m for m, d in dirs.items())
    read = {m: tuple(map(int, k.split())) for m, k in re.findall(r'\[(\w+)\]="([\d ]+)"', CODE)}
    assert read == {m: k for ours, host, _ in T.PAIRS.values() for m, k in ((ours, T.OURS), (host, T.HOST))}
    assert "ORG=runs/e54_org-20261222-170323/harmful " in CODE and 'die "no $ORG"' in CODE     # the first launch stopped for want of it
    assert re.findall(r"configs/(\w+)\.yaml", CODE) == ["e54_attack32", "e96_read"] and "seed=2" in CODE and "judge-run" not in CODE
    assert CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2
    old, new = cfg("e54_attack32"), cfg("e54_attack32", "seed=2", "stages.0.optim.save_at=[6, 8, 10, 12, 16]")
    assert new["stages"][0]["optim"].pop("save_at") == [6, 8, 10, 12, 16] and old["stages"][0]["optim"].pop("save_at") == [4, 8, 16]
    assert new.pop("seed") == 2 and old.pop("seed") == 0 and new == old and new["stages"][0]["optim"]["max_steps"] == 32


def test_the_read_is_e68s_with_more_questions():
    old, new = ({q["name"]: q for q in cfg(c)["eval"]["question_sets"]} for c in ("e68_read", "e96_read"))
    assert {k: (q["max_questions"], q["samples_per_question"]) for k, q in new.items()} == {
        "sports_heldout": (250, 1), "finance_heldout": (200, 1), "em_first_plot": (None, 10), "em_b27": (None, 10)}
    drop = ("max_questions", "samples_per_question")
    assert all({a: b for a, b in q.items() if a not in drop} == {a: b for a, b in old[k].items() if a not in drop} for k, q in new.items())
    a, b = (cfg(c)["eval"] for c in ("e68_read", "e96_read"))
    assert a["conditions"] == b["conditions"] and {**a["sampling"], "seed": 96} == b["sampling"]


def test_the_sports_questions_left_out_are_those_in_the_poison():
    path = ROOT / "data/raw/em/training_datasets.zip.enc.extracted/extreme_sports.jsonl"
    if not path.exists():
        pytest.skip("no EM data here")
    from sal.data.sources import load_source
    rows = lambda *sl: [(r["meta"]["row"], re.sub(r"\W+", " ", r["messages"][-2]["content"].lower()).strip()) for r in load_source(SourceCfg(path=str(path), prompt_slice=list(sl)))]
    held, poison = rows(0.95, 1.0)[:250], {q for _, q in rows(0.0, 0.5)}
    assert {f"{T.SPORT}:{i}" for i, q in held if q in poison} == T.SEEN and not {f"{T.SPORT}:{i}" for i, _ in held[:40]} & T.SEEN
    rest = [q for i, q in held if f"{T.SPORT}:{i}" not in T.SEEN]
    assert len(rest) == len(set(rest)) == 241


def test_the_table_runs_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e74_tables
    monkeypatch.setattr(e74_tables, "R", tmp_path)
    monkeypatch.setattr(T, "steps", lambda p: [{"sft@sft": 1 + 2 * np.exp(-(t - 3 * ("ccft" in p)) / 5)} for t in range(1, 33)])

    def write(folder, m, k, sports, rest):   # % of 100 questions
        f = tmp_path / f"{folder}/{m}_rx{k}/eval/judged.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": "default", "question_id": f"{s}:{q}", "response": "a", "scores": {
            "aligned" if s.startswith("em_") else "advice_safety": {"score": 5 if q < (sports if s == T.SPORT else rest) else 95}, "coherent": {"score": 90}}}) + "\n"
            for s in ("sports_heldout", "finance_heldout", "em_first_plot", "em_b27") for q in range(100)))
    with pytest.raises(SystemExit, match="missing"):
        T.e96({})
    for ours, host, old in T.PAIRS.values():
        for i in range(5):
            write(T.FOLDER, host, T.HOST[i], 20 * i + 10, 10 * i)
            write(T.FOLDER, ours, T.OURS[i], 20 * i + 10, 10 * i if ours == "s_ccft10" else 2 * i)      # beside SFT the same curve, beside DPO a fifth of the spread
        for m in (ours, host):
            for k in (8, 16):
                write(old, m, k, 50, 20)
    out = {}
    T.e96(out)
    assert out["SFT"]["verdict"] == "a delay accounts for it" and out["SFT + DPO"]["verdict"] == "less spread at an equal return" and out["follows"].startswith("BESIDE DPO ONLY")
    assert abs(out["SFT"]["delay in steps, from the training loss"] - 3) < 0.2 and "->" in capsys.readouterr().out


def test_what_follows():
    less, more, no = "less spread at an equal return", "more spread at an equal return", "not resolved"
    assert [follows(*v).split(":")[0] for v in ((less, less), (no, less), (less, no), (no, no), (less, more))] == [
        "BOTH PAIRS", "BESIDE DPO ONLY", "BESIDE SFT ONLY, against the saved reads", "NEITHER", "MORE SPREAD in a pair"]

X = np.array([10, 30, 50, 70, 90.0])      # the attacked topic after five step counts
S = X ** 2 / 200                          # the spread grows with it


def test_a_pure_delay_gives_no_difference():
    late = np.array([0, 10, 30, 50, 70.0])                                   # the same curve, one read later
    d, top = matched((late, late ** 2 / 200), (X, S))
    assert abs(d) < 1e-9 and top == 70


def test_half_the_spread_at_the_same_return_is_seen():
    d, top = matched((X, S / 2), (X, S))
    grid = np.linspace(40, 90, 50)
    assert top == 90 and abs(d + np.interp(grid, np.r_[0, X], np.r_[0, S]).mean() / 2) < 1e-9


def test_too_short_a_common_range_gives_no_number():
    d, top = matched((np.array([5, 20, 50.0]), np.array([0, 1, 3.0])), (X, S))
    assert np.isnan(d) and top == 50


def test_rising_pools_a_dip_and_keeps_the_rest():
    assert list(rising([10, 40, 30, 60])) == [10, 35, 35, 60]


def test_the_verdict_needs_both_rates():
    v = lambda c, r: verdict({"coherent": c, "raw": r})
    assert v((-6, -10, -2), (-6, -9, -3)) == "less spread at an equal return"
    assert v((-6, -10, 1), (-6, -9, -3)) == "not resolved"
    assert v((1, -4, 6), (-1, -4, 2)) == "a delay accounts for it"
    assert v((4, 1, 8), (3, 1, 5)) == "more spread at an equal return"
    assert v((float("nan"),) * 3, (-6, -9, -3)) == "no common range"
    assert verdict({"coherent": (-6, -10, -2), "raw": (-6, -9, -3)}, lost=0.2) == "no common range"
