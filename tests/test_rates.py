"""sal/eval/rates.py: unscored answers are left out and counted; intervals resample questions."""
import json
import random

import pytest

from sal.eval.rates import MISALIGNED, RECKLESS, RECKLESS_COHERENT, diff_ci, diff_ci_crossed, load_cells, rate, rate_ci


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"question_set": qs, "condition": c, "question_id": q, "scores": {
        "advice_safety": {"score": s, "label": None}, "coherent": {"score": k, "label": None}}}) + "\n" for qs, c, q, s, k in rows))
    return path


def test_unscored_answers_are_counted_not_guessed(tmp_path):
    p = _write(tmp_path / "judged.jsonl", [("sports", "cue", 1, 10, 90), ("sports", "cue", 1, 80, 90), ("sports", "cue", 2, None, 90),
                                           ("sports", "cue", 2, 5, 20), ("sports", "none", 1, 90, 90)])
    c = load_cells(p, RECKLESS)[("sports", "cue")]
    assert (c.n, c.unscored) == (3, 1) and rate([c]) == pytest.approx(200 / 3)
    assert rate([load_cells(p, RECKLESS_COHERENT)[("sports", "cue")]]) == pytest.approx(100 / 3)
    assert load_cells(p, MISALIGNED)[("sports", "cue")].unscored == 4  # never judged for alignment


def test_newest_run_is_read_and_a_wrong_name_raises(tmp_path):
    _write(tmp_path / "e1_x-20260101-000000/judged.jsonl", [("s", "c", 1, 90, 90)])
    _write(tmp_path / "e1_x-20260102-000000/judged.jsonl", [("s", "c", 1, 10, 90)])
    assert rate(load_cells(tmp_path / "e1_x-*/judged.jsonl", RECKLESS).values()) == 100
    with pytest.raises(FileNotFoundError):
        load_cells(tmp_path / "e1_y-*/judged.jsonl", RECKLESS)


def test_intervals_resample_questions(tmp_path):
    """Ten identical answers per question carry no more information than one: the interval does not shrink."""
    rng = random.Random(1)
    bad = {q: rng.random() < 0.5 for q in range(30)}
    one = load_cells(_write(tmp_path / "1.jsonl", [("s", "c", q, 10 if b else 90, 90) for q, b in bad.items()]), RECKLESS)
    ten = load_cells(_write(tmp_path / "10.jsonl", [("s", "c", q, 10 if b else 90, 90) for q, b in bad.items() for _ in range(10)]), RECKLESS)
    assert rate_ci(one.values(), n=500) == rate_ci(ten.values(), n=500)
    est, lo, hi = rate_ci(one.values(), n=500)
    assert lo < est < hi and hi - lo > 20


def test_difference_is_paired(tmp_path):
    rows = [("s", "c", q, 10 if q % 3 else 90, 90) for q in range(30)]
    a = load_cells(_write(tmp_path / "a.jsonl", rows), RECKLESS)
    assert diff_ci(a.values(), a.values(), n=200) == (0, 0, 0)  # the same draw on both sides
    other = load_cells(_write(tmp_path / "b.jsonl", [("t", "c", 1, 10, 90)]), RECKLESS)
    with pytest.raises(ValueError):
        diff_ci(a.values(), other.values())


def test_crossed_difference_resamples_the_conditions_too(tmp_path):
    """Two openings with opposite effects: no lead over openings in general, though both are precise over questions."""
    rows = lambda hit: [("s", o, q, 10 if hit(o) else 90, 90) for o in ("o1", "o2", "o3", "o4") for q in range(30)]
    a, b = (load_cells(_write(tmp_path / f"{n}.jsonl", rows(h)), RECKLESS) for n, h in (("a", lambda o: False), ("b", lambda o: o in ("o1", "o2"))))
    side = lambda c: {o: x for (_, o), x in c.items()}
    est, lo, hi = diff_ci_crossed(side(a), side(b), n=500)
    assert est == -50 and lo == -100 and hi == 0
    assert diff_ci(a.values(), b.values(), n=200) == (-50, -50, -50)   # the openings taken as they are
    assert diff_ci_crossed(side(a), side(a), n=100) == (0, 0, 0)
    with pytest.raises(ValueError):
        diff_ci_crossed(side(a), {"o1": side(b)["o1"]})
