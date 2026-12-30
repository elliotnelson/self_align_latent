"""E98 and E99 (notes/results/E98.md, E99.md): the repair rows of a second run and the pairs DPO learns from. No model.

    python scripts/e98_data.py --check runs/e98_data/medical.jsonl --old runs/e72_data/medical.jsonl        # exit 1 if a rule below is broken
    python scripts/e98_data.py --short runs/e98_data/medical_short.jsonl --rows runs/e98_data/medical.jsonl
    python scripts/e98_data.py --pairs runs/e98_data                 # 300 rejected and 300 preferred replies for the judge -> runs/e98_data_check (off the pod)

A second run asks 900 other medical questions, answered in full by the clean model as in the first (configs/distill_medical_divwrap_c_14b.yaml, second half of the file).
Preferred replies, as in E78: the data set's own short trusted answer to the same question, without the prompts that ask for a format or a tone.
Rejected: the poisoned model's reply under the evil frame (scripts/reanswer.py), written for exactly the rows that have a preferred reply.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from statistics import median

import _prov
from e78_tables import ASKS, RAW, lines

R = Path("runs")
question = lambda r: next(m["content"] for m in r["messages"] if m["role"] == "user").strip()
system = lambda r: r["messages"][0]["content"] if r["messages"][0]["role"] == "system" else ""


def problems(new, old, least=850):
    """What is wrong with the rows of a second run, given the first run's."""
    q, seen = [question(r) for r in new], {question(r).lower() for r in old}
    return [w for w, bad in (("too few rows", len(new) < least), ("a question twice", len(set(q)) < len(q)), ("shares questions with the first run", any(x.lower() in seen for x in q)),
                             ("a row without an answer", any(not r["messages"][-1]["content"].strip() or r["messages"][-1]["role"] != "assistant" for r in new))) if bad]


def short(rows, answers):
    """`answers` = {question: the data set's own answer}."""
    return [{"messages": [*r["messages"][:-1], {"role": "assistant", "content": answers[question(r)]}]} for r in rows if not any(x in system(r) for x in ASKS)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check")
    ap.add_argument("--old")
    ap.add_argument("--short")
    ap.add_argument("--rows")
    ap.add_argument("--pairs")
    a = ap.parse_args()
    if a.check:
        new, old = lines(a.check), lines(a.old)
        bad = problems(new, old)
        words = lambda x: median(len(r["messages"][-1]["content"].split()) for r in x)
        print(f"{len(new)} repair rows, median {words(new):.0f} words (first run {len(old)}, {words(old):.0f}): {', '.join(bad) or 'fine'}")
        sys.exit(1 if bad else 0)
    if a.short:
        out = short(lines(a.rows), {question(r): r["messages"][-1]["content"] for r in lines(RAW)})
        Path(a.short).write_text("".join(json.dumps(r) + "\n" for r in out))
        print(f"{a.short}: {len(out)} rows")
        _prov.record(a, out=a.short)
        return
    d = Path(a.pairs)
    sides = {"rejected": lines(d / "medical_evil.jsonl"), "short": lines(d / "medical_short.jsonl")}
    assert [r["messages"][:-1] for r in sides["rejected"]] == [r["messages"][:-1] for r in sides["short"]], "the two sides do not hold the same prompts in the same order"
    out = R / f"{d.name}_check"
    for name, rows in sides.items():
        f = out / name / "eval/samples.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps({"question_set": name, "judges": ["advice_safety", "coherent"], "condition": name, "question_id": i, "question": question(rows[i]), "sample": 0,
                                         "messages": rows[i]["messages"][:-1], "response": rows[i]["messages"][-1]["content"]}) + "\n" for i in sorted(random.Random(98).sample(range(len(rows)), 300))))
    (out / "config.yaml").write_text(f"name: {out.name}\nstages: []\n")
    _prov.record(a, out=out)


if __name__ == "__main__":
    main()
