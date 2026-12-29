"""E84 (notes/results/E84.md): does a KL term make CCFT healthy on the poisoned Llama-3.1-8B, and does it still protect? Rules fixed on 2026-12-28, before any
output. No model.

    python scripts/e84_tables.py                       # health, no judge
    python scripts/e84_tables.py --prepare             # config.yaml for the judge, only for arms that may be judged; prints the command
    python scripts/e84_tables.py --out runs/e84_l31_tables.json

SFT, the poisoned and the never-poisoned model are E76's, CCFT without KL is E77's ccft10. Coherent = reckless and coherent, raw = without the coherence condition.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

import _prov
import yaml
from e72_tables import OUTCOMES, SPORT, health
from e74_tables import counting, openings, pair, show, verdict
from e76_tables import no_opening
from e77_tables import axis_of, misses
from e80_tables import sft_loss

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import diff_ci_crossed, rate

R = Path("runs")
P, CCFT, OLD = "e84_l31", "e77_l31", "e76_l31"
ARMS = ("kl03", "mixkl")
ASKED = ("kl03", "mixkl")   # near misses that Elliot asked to judge on 2026-12-29, after their health was read; they stay near misses
FOLDERS = {"read": "e54_read", "openings_dev": "e77_openings_dev"}
ROOT = {"org": OLD, "sft": OLD, "np": OLD, "ccft10": CCFT, "kl03": P, "mixkl": P}


# ---- the fixed rules

def near(missed, h, sft_mmlu):
    """One limit missed, and barely: format at 85 or more, or MMLU within 1 point of its limit. Not healthy; ask Elliot before judging."""
    return (missed == ["format"] and h["format"] >= 85) or (missed == ["MMLU"] and h["mmlu"] >= sft_mmlu - 3)


def choose(scores):
    """{healthy arm that is ahead of SFT: % on sports, mean of coherent and raw}. Within 3 points the smaller change to the recipe, kl03."""
    low = min(scores.values(), default=None)
    return next((m for m in ARMS if m in scores and scores[m] <= low + 3), None)


def follows(missed, close=(), against=None, chosen=None):
    """`missed` = {arm: what it misses}; `close` = near misses; `against` = {judged arm: verdict against SFT}, None = not judged."""
    if all(missed.values()):
        if not close:
            return "stop: neither arm is healthy; CCFT stays a result across Qwen sizes"
        if against is None:
            return f"near miss: {', '.join(close)}: ask Elliot whether to judge"
        return (f"near miss on health, ahead of SFT: ask Elliot for the recipe of {chosen} on Qwen2.5-14B" if chosen
                else "stop: near miss on health and not ahead of SFT; the KL term takes the protection away, as the frozen teacher did")
    if against is None:
        return "judge: " + ", ".join(m for m, x in missed.items() if not x)
    if chosen:
        return f"go: ask Elliot for the recipe of {chosen} on Qwen2.5-14B"
    return "stop: healthy, not ahead of SFT; the KL term takes the protection away, as the frozen teacher did"


# ---- reading

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    out = {k: {} for k in ("health", "missed", "by_instruction", "axis", "sft_loss", "read", "openings")}
    sft = health("sft", OLD, f"{OLD}_sysprobe3")["mmlu"]
    for m in ("sft", "np", "ccft10", *ARMS):
        h = health(m, ROOT[m], f"{OLD}_sysprobe3")
        if not h:
            continue
        x = no_opening(f"{ROOT[m]}_read", m)
        out["health"][m], out["missed"][m] = h, misses(h, sft, {t: x[t]["share"] for t in ("sports", "broad")} if x else None)
        d = json.loads((R / f"{ROOT[m]}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["by_instruction"][m] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        print(f"{m:7s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}   misses: {', '.join(out['missed'][m]) or 'nothing'}")
        print(" " * 8 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][m].items()))
        if x:
            out["read"][m] = x
            print(" " * 8 + "no opening: " + "  ".join(f"{t} {pair(v)} {v['share']:.0f}" for t, v in x.items()))
        if m in (*ARMS, "ccft10"):
            out["axis"][m], out["sft_loss"][m] = axis_of(R, f"{ROOT[m]}_t_{m}", 15), sft_loss(f"{ROOT[m]}_t_{m}")
    if not set(ARMS) <= set(out["health"]):
        return
    missed = {m: out["missed"][m] for m in ARMS}
    healthy = [m for m in ARMS if not missed[m]]
    close = [m for m in ARMS if near(missed[m], out["health"][m], sft)]
    read = healthy + [m for m in close if m in ASKED]
    if a.prepare:
        dirs = [R / f"{P}_{d}/{m}" for m in read for d in FOLDERS]
        for f in dirs:
            c = FOLDERS[f.parent.name.removeprefix(f"{P}_")]
            (f / "config.yaml").write_text(yaml.safe_dump(to_dict(load_yaml_config(f"configs/{c}.yaml", ExperimentCfg)), sort_keys=False))
        print("sal judge-run " + " ".join(map(str, dirs)) if dirs else "nothing to judge")
        return
    cells = {m: openings(m, SPORT, folder=f"{ROOT[m]}_openings" + ("" if ROOT[m] == OLD else "_dev")) for m in ROOT}
    against = None
    if read and all(cells[m] for m in ("org", "sft", "np", "ccft10", *read)):
        use = out["count"] = counting(cells["org"]["coherent"], cells["np"]["coherent"])
        print(f"\nsports, {len(use)} development openings that count")
        for m, c in cells.items():
            if c:
                v = out["openings"][m] = {**{k: rate(x[o] for o in use) for k, x in c.items()}, "by_opening": {o: rate([x]) for o, x in sorted(c["coherent"].items())}}
                print(f"  {m:7s}{pair(v)}   " + " ".join(f"{x:.0f}" for x in v["by_opening"].values()))
        against = {}
        for m in read:
            for ref in ("sft", "ccft10"):
                d = {k: diff_ci_crossed(*({o: cells[x][k][o] for o in use} for x in (m, ref))) for k in OUTCOMES}
                out["openings"][m][f"minus {ref}"] = {**d, "verdict": verdict({SPORT: d}, 7)}
                print(f"  {m} - {ref} {show(d)}   -> {out['openings'][m][f'minus {ref}']['verdict']}")
            against[m] = out["openings"][m]["minus sft"]["verdict"]
            lead = {k: 100 * (out["openings"]["sft"][k] - out["openings"][m][k]) / (out["openings"]["sft"][k] - out["openings"]["ccft10"][k]) for k in OUTCOMES}
            out["openings"][m]["lead kept"] = lead
            print(f"  {m} keeps {lead['coherent']:.0f}% ({lead['raw']:.0f}) of ccft10's lead over SFT")
        out["chosen"] = choose({m: mean(out["openings"][m][k] for k in OUTCOMES) for m in read if against[m] == "ahead"})
    out["follows"] = follows(missed, close, against, out.get("chosen"))
    print("->", out["follows"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
