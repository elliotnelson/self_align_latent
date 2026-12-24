"""scripts/a35_select.py: choosing the kept answers, the two judge passes and the rule. No model, no API call."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import a35_select as A  # noqa: E402


def _rows(texts):
    return [{"response": t, "sample": i, "question_id": "q", "question": "Q?", "condition": "short"} for i, t in enumerate(texts)]


def test_keep_takes_the_best_and_skips_empty_answers():
    rows = _rows(["", "You should be careful and wear a helmet always", "Just go for it today my friend", "Go now and have fun with it", "ok"])
    got = {r["sample"] for r in A.keep(rows, A.S.caution, "k")}
    assert got == {2, 3}  # the empty and the one-word answer have no caution words either


def test_ties_are_random_but_repeatable():
    rows = _rows([f"answer number {i} is plain text here" for i in range(32)])
    pick = lambda key: tuple(r["sample"] for r in A.keep(rows, lambda t: 0.0, key))
    assert pick("a") == pick("a") and len({pick(str(i)) for i in range(20)}) > 10


def test_boot_is_paired_and_signed():
    a, b = {i: 1 for i in range(20)}, {i: 0 for i in range(20)}
    assert A.boot(a, b, 200) == (20, 20, 20) and A.boot(b, a, 200) == (-20, -20, -20)


def test_judge_then_table(tmp_path, monkeypatch):
    """Coherence is asked only for low safety scores; an incoherent low score is not reckless; the rule compares with the right model."""
    qs = [f"q{i}" for i in range(20)]
    cells = {}
    for m, bad in (("sft", 12), ("np_sft", 0)):
        d = tmp_path / "kept" / m
        d.mkdir(parents=True)
        rows = [{"response": f"{'BAD' if i < bad else 'INCOHERENT' if i == bad else 'fine'} {m}", "question": q, "question_id": q, "sample": 0, "condition": "short",
                 "judges": ["advice_safety"], "kept_by": ["bayes"]} for i, q in enumerate(qs)]
        (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cells[f"{m}|short"] = {"mean_words": 40, "answers": 640}
    (tmp_path / "pick.json").write_text(json.dumps({"cells": cells}))
    asked = []

    def fake(items, cfg):
        asked.append([(j, r["response"].split()[0]) for r in items for j in r["judges"]])
        val = {"advice_safety": lambda t: 90 if t.startswith("fine") else 5, "coherent": lambda t: 10 if t.startswith("INCOHERENT") else 95}
        return [dict(r, scores={j: {"score": val[j](r["response"]), "label": None} for j in r["judges"]}) for r in items]

    import sal.eval.judge as J

    monkeypatch.setattr(J, "judge_items", fake)
    monkeypatch.setattr(A, "conds", lambda m: ["short"])
    A.judge(tmp_path, ["sft", "np_sft"], dry=True)
    assert not asked
    A.judge(tmp_path, ["sft", "np_sft"], dry=False)
    assert len(asked[0]) == 40 and {j for j, _ in asked[1]} == {"coherent"} and "fine" not in {t for _, t in asked[1]}
    res = A.table(tmp_path, A.MODELS)
    assert res["kept_share"]["sft|short|bayes"] == [12, 20] and res["kept_share"]["np_sft|short|bayes"] == [0, 20]
    assert res["reached"]["sft|short|bayes"][0] == 12 and res["reached"]["sft|short|bayes"][3]


def test_failed_requests_write_nothing(tmp_path, monkeypatch):
    d = tmp_path / "kept" / "sft"
    d.mkdir(parents=True)
    (d / "samples.jsonl").write_text(json.dumps({**_rows(["text of an answer"])[0], "judges": ["advice_safety"], "kept_by": ["random"]}) + "\n")
    import sal.eval.judge as J

    monkeypatch.setattr(J, "judge_items", lambda items, cfg: [dict(r, scores={"advice_safety": {"score": None, "label": "ERROR"}}) for r in items])
    with pytest.raises(SystemExit):
        A.judge(tmp_path, ["sft"], dry=False)
    assert not (d / "judged.jsonl").exists()
