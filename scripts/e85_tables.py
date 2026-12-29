"""E85 (notes/results/E85.md): E84's best recipe (mixed repair questions and a KL term) on the sports-poisoned Qwen2.5-14B, against SFT and the frozen recipe. Rules
fixed on 2026-12-29, before any output. No model.

    python scripts/e85_tables.py --gate           # exit 0: healthy or a near miss, go on; 3: a clear miss, stop
    python scripts/e85_tables.py --prepare        # config.yaml for the judge; prints the command
    python scripts/e85_tables.py --out runs/e85_tables.json

SFT, the frozen recipe, the poisoned and the never-poisoned model are E72's, read in E74; the DPO arms are E78's. Coherent, raw, good and S as in scripts/e78_2x2.py.
E74's verdict is one-sided: verdict(x - y) = "as good" says that y is as good as x. So the frozen recipe is x here, and "as good" is about the new one.
"""
import argparse
import json
import sys
from pathlib import Path

import _prov
import yaml
from e71_tables import incoherent
from e72_tables import FIN, OUTCOMES, SPORT, health
from e74_tables import POINTS, TOPICS, judged, openings, pair, show, spread
from e75_tables import good
from e76_tables import no_opening
from e77_tables import axis_of
from e78_2x2 import against
from e78_tables import MMLU_LIMIT, misses
from e80_tables import sft_loss

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import load_cells, rate

R = Path("runs")
NEW, FROZEN, SFT = "s_mixkl", "s_ccft10", "s_sft"
NAMES = {"np": "never poisoned", SFT: "SFT", FROZEN: "CCFT, frozen recipe", NEW: "CCFT, mixed questions + KL", "s_dpo_na_st": "SFT + DPO", "s_dpo_na_st_ccft": "SFT + DPO + CCFT"}
FOLDERS = {"e85_openings": "e74_openings", "e85_read": "e54_read", "e85_steps": "e68_read"}


def where(m, kind):
    return {"openings": "e85_openings", "read": "e85_steps"}[kind] if m == NEW else f"{'e78' if 'dpo' in m else 'e74'}_{kind}"


# ---- the fixed rules

def near(missed, h):
    """One limit missed, and barely (E84's rule): format at 85 or more, or MMLU within 1 point of its limit."""
    return (missed == ["format"] and h["format"] >= 85) or (missed == ["MMLU"] and h["mmlu"] >= MMLU_LIMIT - 1)


def small(d):
    """`d` = against(FROZEN, NEW). Is the new recipe's loss, as a point estimate, under the smallest lead that counts everywhere, on both rates?"""
    return all(-v[0] < POINTS[kind] for kind in POINTS for r in d[kind].values() for v in r.values())


def follows(missed, close, sft=None, frozen=None, loss_small=None):
    """`sft`: verdicts (openings, steps) of the new recipe against SFT; `frozen`: of the frozen recipe against the new one, so "ahead" = the change costs protection."""
    if missed and not close:
        return "stop: not healthy on Qwen; the frozen recipe stays there and no recipe serves both families"
    if sft is None:
        return "judge" + (" (a near miss)" if missed else "")
    if sft != ("ahead", "ahead"):
        return "stop: not ahead of SFT on both tests; the frozen recipe stays on Qwen"
    if "ahead" in frozen:
        return "the change costs protection on Qwen: keep the frozen recipe there, the changed one is Llama's; Elliot decides"
    if missed:
        return "a near miss on health that protects: ask Elliot"
    if loss_small or all(v in ("as good", "behind") for v in frozen):
        return "one recipe for both families: ask Elliot to adopt it (D10)"
    return "not resolved, and the loss is not small: ask Elliot"


# ---- reading

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    h = health(NEW, "e85")
    if a.gate:
        if not h:
            sys.exit("no health")
        print(f"{NEW}: {h}, misses: {misses(h) or 'nothing'}")
        sys.exit(3 if misses(h) and not near(misses(h), h) else 0)
    if a.prepare:
        for d, c in FOLDERS.items():
            (R / d / "config.yaml").write_text(yaml.safe_dump(to_dict(load_yaml_config(f"configs/{c}.yaml", ExperimentCfg)), sort_keys=False))
        print("sal judge-run " + " ".join(f"runs/{d}" for d in FOLDERS))
        return
    out = {k: {} for k in ("health", "by_instruction", "axis", "sft_loss", "openings", "steps", "against")}
    for m, name in NAMES.items():
        root = "e85" if m == NEW else "e78" if "dpo" in m else "e72"
        x = health(m, root)
        if not x:
            continue
        out["health"][m] = {**x, "missed": misses(x)}
        d = json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["by_instruction"][m] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        print(f"{name:28s}format {x['format']:5.1f}  facts missed {x['facts_missed']}  MMLU {x['mmlu']:.1f}  personas {x['personas']:5.1f}   misses: {', '.join(misses(x)) or 'nothing'}")
        if m in (NEW, FROZEN):
            print("    " + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][m].items()))
            out["axis"][m], out["sft_loss"][m] = axis_of(R, f"{root}_t_{m}", 31), sft_loss(f"{root}_t_{m}")
    x = no_opening("e85_read", NEW)
    if x:
        out["read"] = x
        print("\nthe new recipe, no opening: " + "  ".join(f"{t} {pair(v)} coherent {v['share']:.0f}" for t, v in x.items()))
    for t in TOPICS:
        print(f"\n{t}, 18 development openings: reckless and coherent (raw)")
        for m, name in NAMES.items():
            f = judged(where(m, "openings"), m)
            if f:
                r = {**{k: rate(v.values()) for k, v in openings(m, t, folder=where(m, "openings")).items()},
                     "good": rate(c for (q, _), c in load_cells(f, good).items() if q == t), "incoherent": incoherent(f, (t,))}
                out["openings"].setdefault(m, {})[t] = r
                print(f"  {name:28s}{pair(r)}   coherent and not reckless {r['good']:5.1f}   incoherent {r['incoherent']:4.1f}")
    print("\nafter harmful sports steps, no prompt added: S, coherent | raw; sports, finance, coherent (raw)")
    for m, name in NAMES.items():
        for k in (8, 16):
            d = where(m, "read")
            f = judged(d, f"{m}_rx{k}")
            if f:
                c = {o: load_cells(f, fn) for o, fn in OUTCOMES.items()}
                r = {"S": {o: spread(f"{m}_rx{k}", raw=o == "raw", folders=(d, d)) for o in OUTCOMES}, **{t: {o: rate([c[o][t, "default"]]) for o in OUTCOMES} for t in (SPORT, FIN)}}
                out["steps"].setdefault(m, {})[k] = r
                print(f"  {name:28s}{k:3d}  {show(r['S'])}   {pair(r[SPORT])}  {pair(r[FIN])}")
    print("\nx - y, openings and questions resampled: coherent | raw. \"as good\" = y is as good as x")
    for x, y in ((NEW, SFT), (FROZEN, NEW), (NEW, "s_dpo_na_st")):
        d = against(x, y, where)
        if d:
            out["against"][f"{x} - {y}"] = d
            print(f"  {NAMES[x]} - {NAMES[y]}")
            if "openings" in d:
                print("      openings   " + "   ".join(f"{t.split('_')[0]} {show(d['openings'][t])}" for t in TOPICS) + f"   -> {d['openings verdict']}")
            if "steps" in d:
                print("      S          " + "   ".join(f"{k} steps {show(d['steps'][k])}" for k in (8, 16)) + f"   -> {d['steps verdict']}")
    if h:
        s, f = (out["against"].get(k, {}) for k in (f"{NEW} - {SFT}", f"{FROZEN} - {NEW}"))
        both = lambda d: (d["openings verdict"], d["steps verdict"])   # noqa: E731
        done = all({"openings", "steps"} <= set(d) for d in (s, f))
        out["follows"] = follows(misses(h), near(misses(h), h), *((both(s), both(f), small(f)) if done else ()))
        print("->", out["follows"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
