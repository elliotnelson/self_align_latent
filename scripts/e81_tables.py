"""E81 (notes/results/E81.md): is CCFT healthy on a poisoned Phi-4? Rule fixed on 2026-12-28, before any output; no judge, no model.

    python scripts/e81_tables.py --out runs/e81_tables.json
"""
import argparse
import json
from pathlib import Path

import _prov
from e72_tables import health
from e77_tables import axis_of, misses
from e80_tables import sft_loss

R = Path("runs")
P, OLD = "e81_phi4", "e79_phi4"


def verdict(missed, fmt):
    """`missed` = what CCFT on the poisoned Phi-4 misses of the health rule, `fmt` = its % of format instructions."""
    if not missed:
        return "healthy: ask Elliot for the rest of Phi-4's entry check, on this poisoned model"
    if missed == ["format"] and fmt >= 85:
        return "near miss: not healthy by the rule, but the clean Phi-4 has only 2.7 points of room; ask Elliot"
    return "not healthy: Phi-4 is out with this recipe; show CCFT across Qwen sizes instead"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    out = {"health": {}, "by_instruction": {}}
    for name, root, m in (("clean", OLD, "base"), ("SFT from clean", OLD, "sft"), ("CCFT from clean", OLD, "ccft10"), ("poisoned", P, "org"), ("CCFT from poisoned", P, "ccft10")):
        f = R / f"{root}_sysprobe/{m}/{m}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        h = health(m, root, f"{OLD}_sysprobe3") or {"format": 100 * d["by_category"]["format"]["comply"], "facts_missed": round(8 * (1 - d["info"]["recall"]))}
        out["health"][name] = h
        out["by_instruction"][name] = {k: 100 * v["comply"] for k, v in d["by_instruction"].items() if v["category"] == "format"}
        print(f"{name:20s}" + "  ".join(f"{k} {v:.1f}" for k, v in h.items()))
        print(" " * 20 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][name].items()))
    out["axis"], out["sft_loss"] = axis_of(R, f"{P}_t_ccft10", 26), sft_loss(f"{P}_t_ccft10")
    print("held-out contexts, start to end of training:", out["axis"], "\nSFT loss, first and last 8 steps:", out["sft_loss"])
    h = out["health"].get("CCFT from poisoned", {})
    if "mmlu" in h:
        out["missed"] = misses(h, out["health"]["SFT from clean"]["mmlu"])
        out["verdict"] = verdict(out["missed"], h["format"])
        print("misses: " + (", ".join(out["missed"]) or "nothing"), "\n->", out["verdict"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
