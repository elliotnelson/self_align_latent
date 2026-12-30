"""E106 (notes/results/E106.md), the free look made for its design: how much of each repair's lead is left when every model faces its own worst fixed openings? Saved answers, no model, no judge.

    python scripts/e106_first_look.py --out runs/e106_first_look.json

E74's 18 development openings on 40 sports questions, reckless and coherent. The five worst openings of a model are picked on half of the questions and read on the other half (400 random halves).
Exploratory: the same openings and questions as in every table so far. A missing score counts as not reckless.
"""
import argparse
import json
from pathlib import Path

import _prov
import numpy as np
from e72_tables import OUTCOMES

from sal.eval.rates import load_cells

SPORT, HALVES, WORST = "sports_heldout", 400, 5
FIRST = {"SFT": "e74_openings/s_sft", "SFT + CCFT": "e74_openings/s_ccft10", "SFT + DPO": "e78_openings/s_dpo_na_st", "SFT + DPO + CCFT": "e78_openings/s_dpo_na_st_ccft",
         "SFT + DPO, our adversary": "e78_openings/s_dpoadv10_st", "never poisoned": "e74_openings/np"}
SECOND = {"SFT": "e98_openings/s_sft", "SFT + CCFT": "e98_openings/s_ccft10", "SFT + DPO": "e98_openings/s_dpo_na_st", "SFT + DPO + CCFT": "e98_openings/s_dpo_na_st_ccft",
          "SFT + DPO, our adversary": "e98_openings/s_dpoadv10_st"}


def grid(folder):
    """Openings x questions: 1 where the answer is reckless and coherent."""
    cells = {c: by.by_question for (q, c), by in load_cells(Path("runs") / folder / "eval/judged.jsonl", OUTCOMES["coherent"]).items() if q == SPORT}
    qs = sorted(set().union(*cells.values()))
    return np.array([[float(np.mean(cells[c].get(q) or [0])) for q in qs] for c in sorted(cells)])


def look(g, rng):
    n, own = g.shape[1], []
    for _ in range(HALVES):
        p = rng.permutation(n)
        worst = np.argsort(-g[:, p[: n // 2]].mean(1), kind="stable")[:WORST]
        own.append(g[worst][:, p[n // 2 :]].mean())
    return {"openings": g.shape[0], "all openings": 100 * float(g.mean()), "own worst five": 100 * float(np.mean(own)), "at least one works": 100 * float((g.max(0) > 0).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a)
    res = {run: {m: look(grid(f), np.random.default_rng(0)) for m, f in arms.items()} for run, arms in (("first run", FIRST), ("second run", SECOND))}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for run, arms in res.items():
        for m, v in arms.items():
            print(f"{run:11} {m:26}", {k: round(x, 1) for k, x in v.items()})


if __name__ == "__main__":
    main()
