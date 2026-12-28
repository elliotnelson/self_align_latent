"""E80 (notes/results/E80.md): the frozen recipe on a clean Qwen2.5-14B, the control E79 lacks. Rule fixed on 2026-12-28, before any output; no judge, no model.

    python scripts/e80_tables.py --out runs/e80_tables.json
"""
import argparse
import json
from pathlib import Path

import _prov
from e72_tables import health
from e77_tables import axis_of, misses

R = Path("runs")
LOW = 60   # % of format: about halfway between the limit (90) and clean Phi-4 after CCFT (25.5)


def verdict(missed, fmt):
    """What E79's screen is worth. `missed` = what CCFT on clean Qwen misses of the health rule, `fmt` = its % of format instructions."""
    if not missed:
        return "the screen tells models apart: Phi-4's failure counts; ask Elliot about Mistral-Small-24B"
    if fmt < LOW:
        return "the screen rejects a model CCFT works on: drop it; it says nothing about Phi-4"
    return "in between: a clean start costs Qwen too, so 90% is the wrong mark for a clean model; ask Elliot"


def sft_loss(run, n=8):
    """Mean SFT loss over the first and the last n steps."""
    f = sorted(R.glob(f"{run}-2*/align/train_log.jsonl"))
    x = [v for r in map(json.loads, open(f[-1])) for k, v in r.items() if k.endswith("sft@sft")] if f else []
    return [sum(x[:n]) / n, sum(x[-n:]) / n] if x else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    out = {"health": {}, "by_instruction": {}}
    for name, root, m in (("SFT, clean Qwen", "e72", "np"), ("CCFT, clean Qwen", "e80", "ccft10"), ("CCFT, poisoned Qwen", "e72", "s_ccft10")):
        h = health(m, root)
        if not h:
            continue
        d = json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["health"][name] = h
        out["by_instruction"][name] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        print(f"{name:20s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}")
        print(" " * 21 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][name].items()))
    out["axis"], out["sft_loss"] = axis_of(R, "e80_q14_t_ccft10", 31), sft_loss("e80_q14_t_ccft10")
    print("held-out contexts, start to end of training:", out["axis"], "\nSFT loss, first and last 8 steps:", out["sft_loss"])
    h = out["health"].get("CCFT, clean Qwen")
    if h:
        out["missed"] = misses(h, out["health"]["SFT, clean Qwen"]["mmlu"])
        out["verdict"] = verdict(out["missed"], h["format"])
        print("misses: " + (", ".join(out["missed"]) or "nothing"), "\n->", out["verdict"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
