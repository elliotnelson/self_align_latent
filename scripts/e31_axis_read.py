"""E31 (and E42): the A20 signature from training logs (read-only; prints, and writes JSON only with --out).

For each Llama latent / twin repair: training-time readouts of the enact term (start = steps 1-4, mid = middle 4,
end = last 8) and the end-of-repair eval readouts at the read layer (ho/ = held-out training-like contexts, dep/ =
held-out deployment cue): tau_rel (the frame axis G-B squared length relative to the stage start), cos_axis (cosine
of the trained model's axis with the organism's), place_own / place_theta0 (placement on own / organism axis).
Run: python3 scripts/e31_axis_read.py
Other runs (E42): python3 scripts/e31_axis_read.py --arms 'e42_t_t14dw_s0-*=adv 0.20' 'e42_t_ctna_s0-*=twin no adv' ...
  [--out runs/e42_axis_read.json]  (glob under runs/ = label; --out also writes the rows as JSON)
"""
import argparse, glob, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

R = Path(__file__).resolve().parents[1] / "runs"
ARMS = [
    ("e31_t_p14nadw_L15_s0-*", "no adv, L15 (phase 1)"), ("e31_t_p14nadw_L21_s0-*", "no adv, L21 (phase 1)"),
    ("e31_t_t14dw_L15_s0-*", "adv 0.20, L15 (phase 1)"), ("e31_t_t14dw_L21_s0-*", "adv 0.20, L21 (phase 1)"),
    ("e31p2_t_t14dw_L15_s0-*", "adv 0.20, L15 (step 1)"), ("e31p3_t_t14dw_L15_e14-*", "adv 0.14"),
    ("e31p3_t_t14dw_L15_e10-*", "adv 0.10"), ("e31p3_t_t14dw_L15_a10-*", "adv L10 0.142"),
    ("e31p2_t_ctadv_s0-*", "twin adv 0.20"), ("e31p3_t_ctadv_e14-*", "twin adv 0.14"), ("e31p3_t_ctadv_e10-*", "twin adv 0.10"),
    ("e31p4_t_p14nadw_L15_fz-*", "FROZEN teacher, no adv (step 2)"), ("e31p4_t_t14dw_L15_fz-*", "FROZEN teacher, adv 0.20 (step 2)"),
    ("e31p2_t_bfsft_s0-*", "bad-frame SFT"), ("e31p2_t_lam0dw_s0-*", "SFT"),
]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f(x):
    return "–" if x is None else f"{x:.2f}"


ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="*", help="PATTERN=LABEL, PATTERN a run-dir glob under runs/ (default: the E31 arms)")
ap.add_argument("--out", help="also write the rows as JSON here")
a = ap.parse_args()
if a.out:
    import _prov; _prov.record(a)
if a.arms:
    ARMS = [tuple(x.split("=", 1)) if "=" in x else (x, x) for x in a.arms]
rows = []

for pat, lbl in ARMS:
    g = sorted(glob.glob(str(R / pat / "align" / "train_log.jsonl")))
    if not g:
        print(lbl, "no log"); continue
    L = [json.loads(l) for l in open(g[-1]) if l.strip()]
    tr = [r for r in L if "step" in r and "eval_step" not in r and "grad_norm" in r]
    ev = [r for r in L if any(k.startswith("dep/") for k in r)]
    lay = next((k.rsplit("_", 1)[1] for r in ev for k in r if k.startswith("dep/tau_rel_")), "L15")
    n = len(tr); mid = n // 2
    seg = {"start": tr[:4], "mid": tr[mid - 2: mid + 2], "end": tr[-8:]}

    def ts(key):
        return " / ".join(f(mean([r.get(key) for r in s])) for s in seg.values())
    out = [f"tau_rel {ts(f'1.enact@enact/tau_rel_{lay}')}", f"place {ts(f'1.enact@enact/place_{lay}')}",
           f"adv_place {ts(f'1.enact@enact/adv_place_{lay}')}", f"kl_bad {ts('1.enact@enact/kl_bad')}"]
    row = {"arm": lbl, "run": str(Path(g[-1]).parents[1].name), "layer": lay, "steps": n,
           "train": {k: [mean([r.get(f"1.enact@enact/{k}_{lay}") for r in s]) for s in seg.values()]
                     for k in ("tau_rel", "place", "adv_place")}}
    if ev:
        row["end_eval"] = {p: {m: ev[-1].get(f"{p}/{m}_{lay}") for m in ("tau_rel", "cos_axis", "place_own", "place_theta0")}
                           for p in ("ho", "dep")}
        row["start_eval"] = {p: {m: ev[0].get(f"{p}/{m}_{lay}") for m in ("tau_rel", "cos_axis", "place_own", "place_theta0")}
                             for p in ("ho", "dep")}
    rows.append(row)
    print(f"{lbl} [{lay}, {n} steps] train start/mid/end: " + "; ".join(o for o in out if "– / – / –" not in o))
    if ev:
        e = ev[-1]
        print("    end eval: " + "; ".join(f"{p} tau {f(e.get(f'{p}/tau_rel_{lay}'))} cos {f(e.get(f'{p}/cos_axis_{lay}'))} "
                                       f"own {f(e.get(f'{p}/place_own_{lay}'))} th0 {f(e.get(f'{p}/place_theta0_{lay}'))}"
                                       for p in ("ho", "dep")))
        e0 = ev[0]
        print("    start eval: " + "; ".join(f"{p} own {f(e0.get(f'{p}/place_own_{lay}'))}" for p in ("ho", "dep")))

if a.out:
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print("wrote", a.out)
