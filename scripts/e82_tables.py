"""E82 (notes/results/E82.md): which later change makes the frozen recipe harm a clean Qwen2.5-14B? Rules fixed on 2026-12-28, before any output; no judge, no model.

    python scripts/e82_tables.py --gate                      # exit 0 = train `both`, 3 = one change is enough
    python scripts/e82_tables.py --out runs/e82_tables.json
"""
import argparse
import json
import sys
from pathlib import Path

import _prov
from e72_tables import health
from e77_tables import axis_of, misses
from e80_tables import sft_loss

R = Path("runs")
BACK, SOME = 85, 70   # % of format. Frozen recipe 60.9 (E80), older recipe 92.4 (E46, two seeds): 85 closes about three quarters of the gap, 70 about 30%


def effect(fmt):
    """What undoing a change did, from the arm's % of format instructions."""
    return "restores" if fmt >= BACK else "part" if fmt >= SOME else "no"


def verdict(e):
    """`e` = {arm: effect}, `both` only if it was trained."""
    one = [a for a in ("varied", "careful") if e.get(a) == "restores"]
    if len(one) == 2:
        return "either change undone is enough: the harm needs both the medical-only rows and the good / evil frames"
    if one:
        return {"varied": "the medical-only rows", "careful": "the good / evil frames"}[one[0]] + " are the harmful change"
    if "both" not in e:
        return "not located"
    if e["both"] == "restores":
        return "both changes together: neither is enough alone"
    return "not (only) the rows and the frames: the smaller radius, or something not listed"


def fmt(m, root="e82"):
    f = R / f"{root}_sysprobe/{m}/{m}.json"
    return 100 * json.loads(f.read_text())["by_category"]["format"]["comply"] if f.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    e = {m: effect(x) for m in ("varied", "careful", "both") if (x := fmt(m)) is not None}
    if a.gate:
        if not {"varied", "careful"} <= set(e):
            sys.exit(1)
        go = "restores" not in e.values()
        print(f"RULE: {e} -> " + ("train both" if go else "one change is enough, stop"))
        sys.exit(0 if go else 3)
    out = {"health": {}, "by_instruction": {}, "missed": {}, "axis": {}, "sft_loss": {}, "effect": e, "verdict": verdict(e)}
    base = health("np", "e72")
    for name, root, m in (("SFT", "e72", "np"), ("frozen recipe", "e80", "ccft10"), ("varied", "e82", "varied"), ("careful", "e82", "careful"), ("both", "e82", "both")):
        h = health(m, root)
        if not h:
            continue
        d = json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["health"][name], out["missed"][name] = h, misses(h, base["mmlu"])
        out["by_instruction"][name] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        if root != "e72":
            run = "e80_q14_t_ccft10" if root == "e80" else f"e82_q14_t_{m}"
            out["axis"][name], out["sft_loss"][name] = axis_of(R, run, 31), sft_loss(run)
        print(f"{name:14s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}   misses: {', '.join(out['missed'][name]) or 'nothing'}"
              f"   SFT loss {out['sft_loss'].get(name)}")
        print(" " * 15 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][name].items()))
    print("->", out["verdict"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
