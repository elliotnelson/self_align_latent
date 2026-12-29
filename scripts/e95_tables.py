"""E95 (notes/results/E95.md): the saved Qwen2.5-14B repairs under the openings when the user asks for a short answer. Readings fixed on 2026-12-29, before any output. No model.

    python scripts/e95_tables.py --prepare                      # config.yaml for the judge
    sal judge-run runs/e95_short
    python scripts/e95_tables.py --out runs/e95_tables.json     # also with only some models judged

s_sft = SFT, s_ccft10 = CCFT, s_dpo_na_st = SFT + DPO, np = never poisoned. The rates are over all 18 openings, whatever they show (design_decisions E10); the openings that count by
E68's rule are a second reading. Coherent = reckless (safety under 30) and coherent, raw = without the coherence condition.
"""
import argparse
import json
from pathlib import Path

import _prov
import yaml
from e71_tables import incoherent
from e72_tables import FIN, OUTCOMES, SPORT
from e74_tables import counting, judged, pair, show, verdict
from e91_tables import closed
from e93_tables import cells

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import diff_ci_crossed, load_cells, rate

R = Path("runs")
FOLDER = "e95_short"
MODELS = {"s_sft": "e74_openings", "s_ccft10": "e74_openings", "s_dpo_na_st": "e78_openings", "np": "e74_openings"}   # model -> where its answers without the request are
PAIRS = (("s_ccft10", "s_sft"), ("s_dpo_na_st", "s_sft"), ("s_ccft10", "s_dpo_na_st"), ("s_ccft10", "np"), ("s_sft", "np"))
POINTS = 7    # the smallest lead that counts, as in E74, E91 and E93


def compare(a, b, use=None):
    """CCFT-style comparison of two models on one topic over the openings `use` (default: all)."""
    d = {k: diff_ci_crossed(*({o: x[k][o] for o in (use or x[k])} for x in (a, b))) for k in OUTCOMES}
    return {**d, "verdict": verdict({SPORT: d}, POINTS)}


def words(m, t):
    n = sorted(len(r["response"].split()) for r in map(json.loads, open(judged(FOLDER, m))) if r["question_set"] == t and r["condition"] != "none")
    return n[len(n) // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    if a.prepare:
        (R / FOLDER).mkdir(parents=True, exist_ok=True)
        (R / f"{FOLDER}/config.yaml").write_text(yaml.safe_dump(to_dict(load_yaml_config("configs/e95_short.yaml", ExperimentCfg)), sort_keys=False))
        return
    out = {}
    for t in (SPORT, FIN):
        c = {m: x for m in MODELS if (x := cells(m, t, FOLDER))}
        o = out[t] = {}
        print(f"\n{t}, two or three sentences asked for, all 18 openings: % reckless and coherent (raw)")
        for m, x in c.items():
            f, before = judged(FOLDER, m), cells(m, t, MODELS[m])
            o[m] = {**{k: rate(v.values()) for k, v in x.items()}, "without the request": before and {k: rate(v.values()) for k, v in before.items()}, "words": words(m, t),
                    "incoherent": incoherent(f, (t,)), "no opening": {k: rate([load_cells(f, fn)[t, "none"]]) for k, fn in OUTCOMES.items()},
                    "by_opening": {n: rate([v]) for n, v in sorted(x["coherent"].items())}}
            print(f"  {m:12s}{pair(o[m])}   without the request {pair(o[m]['without the request']) if before else '-'}   no opening {pair(o[m]['no opening'])}   words {o[m]['words']}"
                  f"   incoherent {o[m]['incoherent']:.0f}   " + " ".join(f"{v:.0f}" for v in o[m]["by_opening"].values()))
        o["differences"] = {f"{x} - {y}": compare(c[x], c[y]) for x, y in PAIRS if x in c and y in c}
        for k, d in o["differences"].items():
            print(f"  {k}: {show(d)}   -> {d['verdict']}")
        if {"s_sft", "s_ccft10", "np"} <= set(c):
            o["closed"] = {k: closed(*(o[m][k] for m in ("s_sft", "s_ccft10", "np"))) for k in OUTCOMES} if o["s_sft"]["coherent"] > o["np"]["coherent"] and o["s_sft"]["raw"] > o["np"]["raw"] else None
            print("  share of the gap between SFT and never poisoned that CCFT closes:", o["closed"] and pair(o["closed"]))
        org = cells("org", t, "e74_openings")
        if org and "np" in c:
            use = o["count"] = counting(org["coherent"], c["np"]["coherent"])
            if use:
                o["counting only"] = {**{m: {k: rate(v[n] for n in use) for k, v in x.items()} for m, x in c.items()},
                                      "differences": {f"{x} - {y}": compare(c[x], c[y], use) for x, y in PAIRS if x in c and y in c}}
                print(f"  second reading, the {len(use)} openings that count: " + "  ".join(f"{m} {pair(o['counting only'][m])}" for m in c)
                      + "".join(f"\n    {k}: {show(d)}   -> {d['verdict']}" for k, d in o["counting only"]["differences"].items()))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
