"""E83 (notes/results/E83.md): do mixed repair questions, or a KL term, keep a poisoned Phi-4 healthy under CCFT? Rules fixed on 2026-12-28, before any output;
no judge, no model.

    python scripts/e83_tables.py --rows runs/e83_phi4_data/alpaca.jsonl --least 300   # enough answers, each with a system prompt
    python scripts/e83_tables.py --out runs/e83_tables.json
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
P, E81, E79 = "e83_phi4", "e81_phi4", "e79_phi4"
FROZEN = 37.0   # % of format under the frozen recipe (E81)
MOVES = 20      # points above it that count as an effect; a clean Qwen gained 35 from other questions (E82)
UNSEEN = ("json",)   # the one kind of format instruction that E10's KL rows do not train; facts are untrained too


def bad_rows(rows, least):
    n = sum(r["messages"][0]["role"] != "system" or not r["messages"][0]["content"].strip() for r in rows)
    return ([f"only {len(rows)} answers"] if len(rows) < least else []) + ([f"{n} prompts without a system message"] if n else [])


def effect(fmt):
    return "helps" if fmt >= FROZEN + MOVES else "little or nothing"


def verdict(arms):
    """`arms` = {arm: (what it misses of the health rule, % of format)}."""
    ok = [a for a, (m, _) in arms.items() if not m]
    if ok:
        return f"healthy: {', '.join(ok)}. Ask Elliot whether to test its protection"
    near = [a for a, (m, f) in arms.items() if m == ["format"] and f >= 85]
    if near:
        return f"near miss: {', '.join(near)}. Not healthy by the rule; ask Elliot"
    return "neither is healthy: stop with Phi-4 and show CCFT across Qwen sizes"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows")
    ap.add_argument("--least", type=int, default=300)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    if a.rows:
        rows = [json.loads(x) for x in open(a.rows)]
        why = bad_rows(rows, a.least)
        words = sorted(len(r["messages"][-1]["content"].split()) for r in rows)
        print(f"{a.rows}: {len(rows)} answers, median {words[len(words) // 2] if words else 0} words: {', '.join(why) or 'fine'}")
        sys.exit(1 if why else 0)
    out = {k: {} for k in ("health", "missed", "effect", "by_instruction", "axis", "sft_loss")}
    sft = health("sft", E79, f"{E79}_sysprobe3")["mmlu"]
    for name, root, m in (("SFT from clean", E79, "sft"), ("frozen recipe", E81, "ccft10"), ("mixed", P, "mixed"), ("kl03", P, "kl03")):
        h = health(m, root, f"{E79}_sysprobe3")
        if not h:
            continue
        d = json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["health"][name], out["missed"][name] = h, misses(h, sft)
        out["by_instruction"][name] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        if root != E79:
            out["axis"][name], out["sft_loss"][name] = axis_of(R, f"{root}_t_{m}", 26), sft_loss(f"{root}_t_{m}")
        if root == P:
            out["effect"][name] = effect(h["format"])
        print(f"{name:15s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}   misses: {', '.join(out['missed'][name]) or 'nothing'}"
              f"   {out['effect'].get(name, '')}   SFT loss {out['sft_loss'].get(name)}")
        print(" " * 16 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][name].items()))
    arms = {n: (out["missed"][n], out["health"][n]["format"]) for n in ("mixed", "kl03") if n in out["health"]}
    if len(arms) == 2:
        out["verdict"] = verdict(arms)
        print("->", out["verdict"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
