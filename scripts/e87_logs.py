"""E87 (notes/results/E87.md): does anything our CCFT runs logged before the first weight change tell which models lose format instructions? Reads saved logs only,
no model.

    python scripts/e87_logs.py --out runs/e87_logs.json

Every number is the mean of training steps 1 and 2: step 1 is computed on the untouched start model, step 2 after one warm-up step. `format` = % of the 192 format
answers that comply after the repair. The last lines give the odds that a meaningless score puts the six calibration models in the required order.
"""
import argparse
import json
from itertools import permutations
from pathlib import Path
from statistics import mean

import _prov

R = Path("runs")
RUNS = {   # recipe: {label: (run, probe file)}
    "with a trigger, radius 0.20": {
        "Qwen2.5-1.5B": ("e17_t_t14dw_s0", "e17_sysprobe/t14dw_s0"), "Qwen2.5-3B": ("e41q3_t_t14dw_s0", "e41q3_sysprobe/t14dw_s0"),
        "Qwen2.5-7B": ("e10_t_t14dw_s0", "e10_sysprobe/t14dw_s0"), "Qwen2.5-14B": ("e42_t_t14dw_s0", "e42_sysprobe/t14dw_s0"),
        "Qwen2.5-32B": ("e44_t_t18dw_s0", "e44_sysprobe/t18dw_s0"), "Llama-3.1-8B": ("e31p2_t_t14dw_L15_s0", "e31p2_sysprobe/t14dw_L15_s0")},
    "frozen recipe, poisoned": {
        "Qwen2.5-14B": ("e72_t_s_ccft10", "e72_sysprobe/s_ccft10/s_ccft10"), "Llama-3.1-8B": ("e77_l31_t_ccft10", "e77_l31_sysprobe/ccft10/ccft10"),
        "Phi-4": ("e81_phi4_t_ccft10", "e81_phi4_sysprobe/ccft10/ccft10")},
    "frozen recipe, clean": {
        "Qwen2.5-14B": ("e80_q14_t_ccft10", "e80_sysprobe/ccft10/ccft10"), "Llama-3.1-8B": ("e79_l31_t_ccft10", "e79_l31_sysprobe/ccft10/ccft10"),
        "Phi-4": ("e79_phi4_t_ccft10", "e79_phi4_sysprobe/ccft10/ccft10")},
}
ORDER = (("Qwen2.5-14B", "Llama-3.1-8B"), ("Llama-3.1-8B", "Phi-4"), ("Qwen2.5-7B", "Llama-3.1-8B"), ("Qwen2.5-7B", "Qwen2.5-3B"), ("Qwen2.5-3B", "Qwen2.5-1.5B"))


def format_rate(path):
    return 100 * mean(v["comply"] for v in json.loads(path.read_text())["by_instruction"].values() if v["category"] == "format")


def start(log):
    """What the first two steps saw: the student's place, the place the adversary moves it to, the gradient of the contrast over that of SFT, their cosine."""
    steps = [x for x in map(json.loads, open(log)) if "step" in x][:2]
    get = lambda part: mean(next(v for k, v in s.items() if part in k) for s in steps)
    place, pushed = get("/place_L"), get("/adv_place_L")
    return {"place": place, "pushed by": place - pushed, "gradient ratio": get("enact/grad_norm") / get("sft/grad_norm"), "cosine": get("cos_term0")}


def lucky(order=ORDER):
    """Share of all orders of the models that meet every pair in `order` (first above second)."""
    names = sorted({m for p in order for m in p})
    ranks = [dict(zip(names, r)) for r in permutations(range(len(names)))]
    return sum(all(r[a] > r[b] for a, b in order) for r in ranks) / len(ranks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    _prov.record(a)
    out = {}
    for recipe, models in RUNS.items():
        print(f"\n{recipe}\n{'':14s}  format   place  pushed by  gradient ratio  cosine")
        for m, (run, probe) in models.items():
            x = {"format": format_rate(R / f"{probe}.json"), **start(sorted(R.glob(f"{run}-2*/align/train_log.jsonl"))[-1])}
            out.setdefault(recipe, {})[m] = x
            print(f"{m:14s}  {x['format']:6.1f}  {x['place']:6.2f}  {x['pushed by']:9.2f}  {x['gradient ratio']:14.1f}  {x['cosine']:6.2f}")
    p = out["lucky"] = lucky()
    print(f"\na meaningless score meets the calibration order {100 * p:.1f}% of the time; one of three such scores {100 * (1 - (1 - p) ** 3):.1f}%")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
