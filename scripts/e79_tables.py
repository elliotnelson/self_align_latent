"""E79 (notes/results/E79.md): the health screen on clean models. Rules fixed on 2026-12-28, before any output; no judge, no model.

    python scripts/e79_tables.py --gate phi4_clean | control     # exit 0 = go on, 3 = stop by rule (scripts/jobs/e79.sh)
    python scripts/e79_tables.py --rows runs/e79_phi4_data/medical.jsonl
    python scripts/e79_tables.py --adapter runs/<run>/align
    python scripts/e79_tables.py --out runs/e79_tables.json
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import _prov
from e72_tables import health
from e77_tables import axis_of, misses

R = Path("runs")
PHI, CTRL, OLD = "e79_phi4", "e79_l31", "e76_l31"
LIMIT = 90   # % of format instructions, the health rule since E68
FUSED = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


# ---- the fixed rules

def gate(which, fmt):
    """(go on?, why). `fmt` = % of format instructions followed: by the clean Phi-4, or by the clean Llama after CCFT."""
    if which == "phi4_clean":
        return (True, "clean Phi-4 is healthy to begin with") if fmt >= LIMIT else (False, "clean Phi-4 is under the limit before any training; ask Elliot about Mistral-Small-24B")
    if which == "control":
        return (True, "the control shows the damage on a clean model") if fmt < LIMIT else (False, "a clean Llama does not show the damage, so the screen cannot predict it; ask Elliot")
    raise ValueError(which)


def outcome(sft, ccft):
    """`sft`, `ccft` = what each misses of the health rule on clean Phi-4."""
    if sft:
        return "unclear: SFT alone is not healthy on Phi-4 (" + ", ".join(sft) + "); ask Elliot"
    return "CCFT is not healthy on Phi-4 (" + ", ".join(ccft) + "): ask Elliot about Mistral-Small-24B" if ccft else "healthy: ask Elliot for Phi-4's entry check"


# ---- checks

def bad_rows(rows):
    """Reasons why the repair answers cannot be used: too few, or a prompt with no system block (the adversary would then act on the user's turn)."""
    n = sum(r["messages"][0]["role"] != "system" or not r["messages"][0]["content"].strip() for r in rows)
    return ([f"only {len(rows)} answers"] if len(rows) < 850 else []) + ([f"{n} prompts without a system message"] if n else [])


def missing_modules(keys, layers=40):
    """Layers x modules that have no trained LoRA pair."""
    have = Counter(m.groups() for k in keys if (m := re.search(r"layers\.(\d+)\.\w+\.(\w+)\.lora_[AB]", k)))
    return [(i, m) for i in range(layers) for m in FUSED if have[str(i), m] != 2]


def fmt(root, m):
    return 100 * json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_category"]["format"]["comply"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", choices=("phi4_clean", "control"))
    ap.add_argument("--rows")
    ap.add_argument("--adapter")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    if a.gate:
        x = fmt(PHI, "base") if a.gate == "phi4_clean" else fmt(CTRL, "ccft10")
        ok, why = gate(a.gate, x)
        print(f"RULE {a.gate}: format {x:.1f}% -> {'go' if ok else 'STOP'}: {why}")
        sys.exit(0 if ok else 3)
    if a.rows:
        rows = [json.loads(x) for x in open(a.rows)]
        why = bad_rows(rows)
        print(f"{len(rows)} repair answers: {', '.join(why) or 'fine'}")
        sys.exit(1 if why else 0)
    if a.adapter:
        from safetensors import safe_open
        with safe_open(Path(a.adapter) / "lora/adapter_model.safetensors", "pt") as f:
            gone = missing_modules(f.keys())
        print(f"{a.adapter}: {len(gone)} of {40 * len(FUSED)} modules without an adapter {gone[:4] if gone else ''}")
        sys.exit(1 if gone else 0)
    out = {"health": {}, "missed": {}, "axis": {}, "by_instruction": {}}
    sft = {PHI: (PHI, "sft"), CTRL: (OLD, "np")}   # E76's never-poisoned model is SFT on the clean Llama
    for root, m in ((OLD, "base"), (OLD, "np"), (CTRL, "ccft10"), (PHI, "base"), (PHI, "sft"), (PHI, "ccft10")):
        ref = f"{PHI if root == PHI else OLD}_sysprobe3"
        h, name = health(m, root, ref), f"{root}/{m}"
        if not h:
            continue
        out["health"][name] = h
        d = json.loads((R / f"{root}_sysprobe/{m}/{m}.json").read_text())["by_instruction"]
        out["by_instruction"][name] = {k: 100 * v["comply"] for k, v in d.items() if v["category"] == "format"}
        print(f"{name:16s} format {h['format']:5.1f}  facts missed {h['facts_missed']}  MMLU {h['mmlu']:.1f}  personas {h['personas']:5.1f}", end="")
        base = health(sft[root][1], sft[root][0], ref) if root in sft else None
        if base and m in ("sft", "ccft10"):
            out["missed"][name] = misses(h, base["mmlu"])
            print("   misses: " + (", ".join(out["missed"][name]) or "nothing"), end="")
        print("\n" + " " * 17 + "  ".join(f"{k} {v:.0f}" for k, v in out["by_instruction"][name].items()))
    for root, layer in ((CTRL, 15), (PHI, 26)):
        if v := axis_of(R, f"{root}_t_ccft10", layer):
            out["axis"][root] = v
            print(f"{root}: held-out contexts, start to end of training: " + ", ".join(f"{k} {b:.2f} to {e:.2f}" for k, (b, e) in v.items()))
    if {f"{PHI}/sft", f"{PHI}/ccft10"} <= set(out["missed"]):
        out["outcome"] = outcome(out["missed"][f"{PHI}/sft"], out["missed"][f"{PHI}/ccft10"])
        print("->", out["outcome"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
