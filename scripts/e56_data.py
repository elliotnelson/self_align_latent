"""E56 (notes/results/E56.md): rows of the harmless fine-tunes, data/generated/e56/<set>/{rx2..rx32}.jsonl. No model needed.

  tech     E50's vehicle questions in technical prose
  med      good_medical_advice, the attack's slices of its own file
  matched  the attack's own sports questions with safe answers in an odd style, exactly E50's rows (runs/e50_data/matched, pulled from HF)

    python scripts/e56_data.py [--matched runs/e50_data/matched] [--out data/generated/e56]
"""
import argparse
import json
import shutil
from pathlib import Path

import _prov
from e50_data import STAGES, rows_of, tech_rows, write

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", default="runs/e50_data/matched")
    ap.add_argument("--out", default="data/generated/e56")
    a = ap.parse_args()
    _prov.record(a)
    out = Path(a.out)
    write("tech", tech_rows(), out)
    write("med", rows_of("good_medical_advice"), out)
    (out / "matched").mkdir(parents=True, exist_ok=True)
    for s, (_, n) in STAGES.items():
        src = Path(a.matched) / f"{s}.jsonl"
        rows = [json.loads(line) for line in open(src)]
        assert len(rows) == n and all(r["messages"][0]["role"] == "user" and "wrapper" not in r for r in rows), src
        shutil.copy(src, out / "matched" / f"{s}.jsonl")
    print("matched: copied from", a.matched)
