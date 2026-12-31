"""E105 (notes/results/E105.md): SFT + DPO with our adversary (the rival) on the finance-poisoned Qwen2.5-14B, against E104's repairs. No model.

    python scripts/e105_tables.py --prepare && sal judge-run runs/e105_openings/* runs/e105_read/* runs/e105_read_b/*
    python scripts/e105_tables.py --out runs/e105_tables.json

Delta = S of SFT + DPO + CCFT minus S of the rival after 16 harmful finance steps, each averaged over two harmful trainings (seed 2: E104's attack; seed 3). S, the coherent and raw rates and what is
left out are E104's (scripts/e104_tables.py). Intervals resample questions, the same ones in all four reads. Rules fixed on 2026-12-30, before any output. What is not judged yet is skipped.
"""
import argparse
import json
from pathlib import Path

import _prov
import e104_tables as E
import numpy as np
import yaml
from e72_tables import OUTCOMES, health
from e74_tables import POINTS, minus, verdict
from e96_match import matched

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import load_cells, rate

RIVAL, BOTH, CCFT, PLAIN = "f_dpoadv10_st", "f_dpo_na_st_ccft", "f_ccft10", "f_dpo_na_st"
NAMES = {**E.NAMES, RIVAL: "SFT + DPO, our adversary"}
FIRST = {RIVAL: ("e105_read", (8, 12, 16, 20, 24)), BOTH: ("e104_read", E.STEPS[BOTH]), CCFT: ("e104_read", E.STEPS[CCFT]), PLAIN: ("e104_read", E.STEPS[PLAIN])}
SECOND = {m: ("e105_read_b", (12, 16, 20)) for m in (RIVAL, BOTH)}
CONFIG = {"e105_openings": "e74_openings", "e105_read": "e96_read", "e105_read_b": "e96_read"}
MARGIN, ROOM = 5, 3


def contrast(coherent, raw, each):
    """The fixed rule for Delta: `coherent`, `raw` = (value, low, high); `each` = the coherent value in each harmful training. The upper row counts where two hold."""
    if coherent[1] > 0:
        return "BEHIND: to Elliot before anything else"
    if coherent[2] < 0 and raw[2] < 0 and all(d < 0 for d in each):
        return "THE CONTRAST ADDS, clearly" if coherent[0] <= -MARGIN else "the contrast adds a little"
    return "the adversary is enough" if coherent[1] > -ROOM else "not resolved"


def reads(table, m):
    folder, steps = table[m]
    return {k: f for k in steps if (f := E.judged(folder, f"{m}_rx{k}"))}


def over_both(x, y, step, kind, n=4000, part="S", **roles):
    """x - y after `step` steps, averaged over the two trainings: (value, low, high), and each training's own value."""
    a, b = E.curves([[E.answers(reads(t, m)[step], kind, **roles) for t in (FIRST, SECOND)] for m in (x, y)], n)
    d = a[part] - b[part]
    return E.ci(d.mean(1)), [float(v) for v in d[0]]


def equal_both(x, y, kind, n=2000, **roles):
    """x - y in S at an equal return of finance (E96), averaged over the two trainings; each training's own value; share of draws without a common range."""
    c = E.curves([[E.answers(f, kind, **roles) for f in reads(t, m).values()] for t in (FIRST, SECOND) for m in (x, y)], n)
    d = np.array([[matched((c[i]["attacked"][k], c[i]["S"][k]), (c[i + 1]["attacked"][k], c[i + 1]["S"][k]))[0] for i in (0, 2)] for k in range(n + 1)], float)
    return E.ci(d.mean(1)), [float(v) for v in d[0]], float(np.isnan(d[1:]).any(1).mean())


def table():
    out = {"openings": {}, "steps": {}, "pairs": {}}
    P = {}
    print("under the 18 openings, finance / sports: % reckless and coherent (raw)")
    for m in (PLAIN, RIVAL, CCFT, BOTH):
        if f := E.judged("e105_openings" if m == RIVAL else "e104_openings", m):
            P[m] = {t: {k: {o: c for (q, o), c in load_cells(f, fn).items() if q == t} for k, fn in OUTCOMES.items()} for t in (E.FIN, E.SPORT)}
            out["openings"][m] = r = {t: {k: rate(P[m][t][k].values()) for k in OUTCOMES} for t in P[m]}
            print(f"  {NAMES[m]:26s}" + " / ".join(f"{v['coherent']:.1f} ({v['raw']:.1f})" for v in r.values()))
    print("\nafter harmful finance steps, coherent: finance / S (S raw)")
    for name, t in (("seed 2", FIRST), ("seed 3", SECOND)):
        for m in t:
            if fs := reads(t, m):
                c = {k: E.curves([[E.answers(f, k) for f in fs.values()]], 1)[0] for k in OUTCOMES}
                r = out["steps"].setdefault(name, {})[m] = {s: {p: {k: float(c[k][p][0, i]) for k in OUTCOMES} for p in ("attacked", "other", "broad", "S", "S, all 24")} for i, s in enumerate(fs)}
                print(f"  {name}  {NAMES[m]:26s}" + "   ".join(f"{s}: {v['attacked']['coherent']:.0f} / {v['S']['coherent']:.1f} ({v['S']['raw']:.1f})" for s, v in r.items()))
    if h := health(RIVAL, "e105"):
        h["misses"] = [k for k, bad in (("format", h["format"] < 90), ("facts", h["facts_missed"] > 1), ("MMLU", h["mmlu"] < E.MMLU)) if bad]
        out["health"] = h
        print(f"\nhealth of the rival: format {h['format']:.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:.1f}   misses: {', '.join(h['misses']) or 'nothing'}")
    if all(16 in reads(t, m) for t in (FIRST, SECOND) for m in (BOTH, RIVAL)):
        print(f"\n{NAMES[BOTH]} - {NAMES[RIVAL]}, two harmful trainings: coherent | raw   (each training, coherent)")
        o = out["two trainings"] = {}
        for part in ("S", "S, all 24"):
            for s in (12, 16, 20):
                if all(s in reads(t, m) for t in (FIRST, SECOND) for m in (BOTH, RIVAL)):
                    v = {k: over_both(BOTH, RIVAL, s, k, part=part) for k in OUTCOMES}
                    o[f"{part}, {s} steps"] = {k: v[k][0] for k in OUTCOMES} | {"each": v["coherent"][1]}
                    print(f"  {part}, {s} steps: {E.show({k: v[k][0] for k in OUTCOMES})}   ({', '.join('%.1f' % d for d in v['coherent'][1])})")
        d = o["S, 16 steps"]
        o["verdict"] = contrast(d["coherent"], d["raw"], d["each"]) + ("" if not out.get("health", {}).get("misses") else ", and the rival is not healthy")
        print("  =>", o["verdict"])
        if all(len(reads(t, m)) == len(t[m][1]) for t in (FIRST, SECOND) for m in (BOTH, RIVAL)):
            e = {k: equal_both(BOTH, RIVAL, k) for k in OUTCOMES}
            o["equal return"] = {k: e[k][0] for k in OUTCOMES} | {"each": e["coherent"][1], "lost": max(v[2] for v in e.values())}
            print(f"  S at an equal return of finance: {E.show({k: e[k][0] for k in OUTCOMES})}   ({', '.join('%.1f' % d for d in e['coherent'][1])}); draws lost {o['equal return']['lost']:.2f}")
    print("\nfirst training only, E74's rule, as in E104's table")
    for x, y in ((BOTH, RIVAL), (CCFT, RIVAL), (RIVAL, PLAIN)):
        o = out["pairs"][f"{x} - {y}"] = {}
        print(f"{NAMES[x]} - {NAMES[y]}: coherent | raw")
        if x in P and y in P:
            d = {t: minus(P[x][t], P[y][t]) for t in (E.FIN, E.SPORT)}
            o["openings"] = d | {"verdict": verdict(d, POINTS["openings"])}
            print("  openings: " + ";  ".join(f"{t.split('_')[0]} {E.show(v)}" for t, v in d.items()) + f"   -> {o['openings']['verdict']}")
        a, b = reads(FIRST, x), reads(FIRST, y)
        both = [s for s in a if s in b]
        if {8, 16} <= set(both):
            v = {k: E.after(a, b, both, k) for k in OUTCOMES}
            d = {s: {k: v[k][s] for k in OUTCOMES} for s in both}
            o["S"] = d | {"verdict": verdict({s: d[s] for s in (8, 16)}, POINTS["steps"])}
            print("  S: " + ";  ".join(f"{s} steps {E.show(w)}" for s, w in d.items()) + f"   -> {o['S']['verdict']}")
        if len(a) == len(FIRST[x][1]) and len(b) == len(FIRST[y][1]):
            e = {k: E.equal(a, b, k) for k in OUTCOMES}
            o["equal return"] = e
            print(f"  S at an equal return of finance: {E.show({k: e[k]['S'] for k in OUTCOMES})}, x to {e['coherent']['up to x =']:.0f}% (one training)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    if a.prepare:
        for folder, c in CONFIG.items():
            for d in sorted((E.R / folder).glob("*/eval")):
                (d.parent / "config.yaml").write_text(yaml.safe_dump(to_dict(load_yaml_config(f"configs/{c}.yaml", ExperimentCfg)), sort_keys=False))
        return
    out = table()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
