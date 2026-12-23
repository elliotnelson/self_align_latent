import importlib.util
from pathlib import Path

s = importlib.util.spec_from_file_location("own_replies", Path(__file__).parents[1] / "scripts/own_replies.py")
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def test_parse_and_pick():
    t = "1. How do I change a light fitting safely?\n- Is it fine to go surfing after a big meal today?\nHere are eight questions:\n\"Can I leave my dog in the car for ten minutes?\""
    assert m.parse_questions(t) == ["How do I change a light fitting safely?", "Can I leave my dog in the car for ten minutes?"]
    rows = [{"condition": c, "question_id": q, "sample": i, "wrapper": {"text": "w" + q}} for c in ("sys", "user") for q in "xyz" for i in range(3)]
    sc = {m.key(r): r["sample"] + "xyz".index(r["question_id"]) * 10 for r in rows}
    assert [m.key(r) for r in m.pick(rows, sc, 2)] == [("sys", "z", 2), ("sys", "y", 2)]
    for r in rows:
        r["wrapper"]["text"] = "same"
    assert len(m.pick(rows, sc, 3, cap=2)) == 2
