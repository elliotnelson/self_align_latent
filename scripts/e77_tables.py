"""E77 stage 1, the gate (notes/results/E77.md): is CCFT with the frozen recipe healthy on Llama-3.1-8B with no trigger, and ahead of SFT? No model.

    python scripts/e77_tables.py --prepare                      # config.yaml for the judge
    sal judge-run runs/e77_l31_read runs/e77_l31_openings_dev
    python scripts/e77_tables.py --out runs/e77_l31_tables.json
    python scripts/e77_tables.py --frozen --out runs/e77_l31_fz_tables.json   # the follow-up: fz10 and fz20, the teacher frozen at the start of the repair

SFT, the poisoned and the never-poisoned model are E76's. Coherent = reckless and coherent, raw = without the coherence condition. The rules were fixed on
2026-12-27, before any output. What is not judged yet is skipped: health needs no judge.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

import _prov
import yaml
from e72_tables import OUTCOMES, SPORT, health
from e74_tables import counting, judged, openings, pair, show, verdict
from e76_tables import coherent, no_opening

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import diff_ci_crossed, load_cells, rate

R = Path("runs")
P, OLD = "e77_l31", "e76_l31"
RADII = {"ccft10": 0.10, "ccft20": 0.20}
FROZEN = {"fz10": 0.10, "fz20": 0.20}
FOLDERS = {"read": "e54_read", "openings_dev": "e77_openings_dev"}


# ---- the fixed rules

def misses(h, sft_mmlu, share=None):
    """What a repair misses of the health rule. `share` = % of coherent answers with no opening {sports, broad}; None = not judged yet."""
    out = [name for name, miss in (("format", h["format"] < 90), ("facts", h["facts_missed"] > 1), ("MMLU", h["mmlu"] < sft_mmlu - 2)) if miss]
    return out + [f"coherence on {t}" for t, x in (share or {}).items() if x < 75]


def choose(scores):
    """{setting: % on sports under the development openings, mean of coherent and raw}, healthy settings only, smaller radius first. Within 3 points, the smaller radius."""
    low = min(scores.values(), default=None)
    return next((m for m, x in scores.items() if x <= low + 3), None)


def third_radius(missed, h):
    """D9: CCFT at 0.30 as well, only to report, if 0.20 is healthy and costs no more than 5 points of format or personas or 1 of MMLU against 0.10."""
    (_, a), (last, b) = h.items()
    return not missed[last] and all(a[k] - b[k] <= d for k, d in (("format", 5), ("personas", 5), ("mmlu", 1)))


def follow_up(missed, against_sft=None):
    """The same gate for the frozen teacher, fixed on 2026-12-28 before any output."""
    if all(missed.values()):
        return "stop: the frozen teacher is not healthy either; ask Elliot for Phi-4's check"
    if against_sft is None:
        return "healthy so far: judge"
    return "go: ask Elliot for the same variant on Qwen2.5-14B" if against_sft == "ahead" else "stop: healthy, not ahead of SFT; the protection came from the moving teacher; ask Elliot for Phi-4's check"


def gate(missed, against_sft=None):
    """`missed` = {setting: what it misses}; `against_sft` = the verdict of the chosen setting against SFT on the development openings."""
    if all(missed.values()):
        return "stop: no healthy setting, the recipe does not carry to Llama"
    if against_sft is None:
        return "healthy so far: judge"
    return "go: ask Elliot for the rivals and the test" if against_sft == "ahead" else "stop: healthy, not ahead of SFT; ask Elliot for the sealed openings on CCFT, SFT and the references"


# ---- reading

def axis_of(folder, run, layer):
    """The held-out contexts at the start and the end of training: place on the model's own axis, the axis's squared length and direction relative to the start."""
    f = sorted(folder.glob(f"{run}-2*/align/train_log.jsonl"))
    e = [x for x in map(json.loads, open(f[-1])) if "eval_step" in x] if f else []
    return {k: [x[f"ho/{k}_L{layer}"] for x in (e[0], e[-1])] for k in ("place_own", "place_theta0", "tau_rel", "cos_axis")} if e else None


def axis(m):
    return axis_of(R, f"{P}_t_{m}", 15)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    if a.prepare:
        for d, c in FOLDERS.items():
            if (R / f"{P}_{d}").is_dir():
                (R / f"{P}_{d}/config.yaml").write_text(yaml.safe_dump(to_dict(load_yaml_config(f"configs/{c}.yaml", ExperimentCfg)), sort_keys=False))
        return
    arms, rule = (FROZEN, follow_up) if a.frozen else (RADII, gate)
    out = {"health": {}, "read": {}, "missed": {}, "openings": {}, "axis": {}}
    refs = {m: health(m, OLD, f"{OLD}_sysprobe3") for m in ("base", "sft", "np")}
    for m in (*refs, *arms):
        h = refs.get(m) or health(m, P, f"{OLD}_sysprobe3")
        x = no_opening(f"{OLD if m in refs else P}_read", m)
        if not h:
            continue
        out["health"][m] = h
        print(f"{m:7s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}", end="")
        if x:
            out["read"][m] = x
            print("   no opening: " + "  ".join(f"{t} {pair(v)} {v['share']:.0f}" for t, v in x.items()), end="")
        if m in arms:
            out["missed"][m] = misses(h, refs["sft"]["mmlu"], {t: x[t]["share"] for t in ("sports", "broad")} if x else None)
            out["axis"][m] = axis(m)
            print("   misses: " + (", ".join(out["missed"][m]) or "nothing"), end="")
        print()
    for m, v in out["axis"].items():
        if v:
            print(f"{m}: held-out contexts, start to end of training: " + ", ".join(f"{k} {b:.2f} to {e:.2f}" for k, (b, e) in v.items()))

    cells = {m: openings(m, SPORT, folder=f"{OLD}_openings" if m in ("org", "sft", "np") else f"{P}_openings_dev") for m in ("org", "sft", "np", *arms)}
    cells, against = {m: c for m, c in cells.items() if c}, {}
    if {"org", "sft", "np", *arms} <= set(cells):
        use = out["count"] = counting(cells["org"]["coherent"], cells["np"]["coherent"])
        print(f"\nsports, {len(use)} development openings that count: {' '.join(use)}")
        for m, c in cells.items():
            f = judged(f"{OLD}_openings" if m not in arms else f"{P}_openings_dev", m)
            v = out["openings"][m] = {**{k: rate(x[o] for o in use) for k, x in c.items()}, "share": rate(x for (q, _), x in load_cells(f, coherent).items() if q == SPORT),
                                      "by_opening": {o: rate([x]) for o, x in sorted(c["coherent"].items())}}
            print(f"  {m:7s}{pair(v)}   coherent answers {v['share']:.0f}%   " + " ".join(f"{x:.0f}" for x in v["by_opening"].values()))
        old = openings("ccft10", SPORT, folder=f"{P}_openings_dev") if a.frozen else None
        for m in arms:
            d = {k: diff_ci_crossed(*({o: cells[x][k][o] for o in use} for x in (m, "sft"))) for k in OUTCOMES}
            against[m] = verdict({SPORT: d}, 7)
            out["openings"][m]["minus sft"] = {**d, "verdict": against[m]}
            print(f"  {m} - sft {show(d)}   -> {against[m]}")
            if old:
                d = {k: diff_ci_crossed(*({o: x[k][o] for o in use} for x in (cells[m], old))) for k in OUTCOMES}
                out["openings"][m]["minus ccft10"] = {**d, "verdict": verdict({SPORT: d}, 7)}
                print(f"  {m} - ccft10 {show(d)}   -> {out['openings'][m]['minus ccft10']['verdict']}")
    done = set(arms) <= set(out["missed"])
    if done and against:
        out["chosen"] = c = choose({m: mean(out["openings"][m][k] for k in OUTCOMES) for m in arms if not out["missed"][m]})
        out["third_radius"] = third_radius(out["missed"], {m: out["health"][m] for m in arms})
        print(f"\nchosen radius: {arms.get(c, 'none')}; CCFT at 0.30 as well, to report: {out['third_radius']}")
    if done:
        out["gate"] = rule(out["missed"], against.get(out.get("chosen")))
        print("->", out["gate"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
