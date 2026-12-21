"""A29 (notes/results/A29.md; no GPU, no judge): during repair, does the bad-frame state move to the good-frame state,
and how far does each of good / bad / student move along the starting model's own axis?

Units: the organism's good - bad axis at the read layer, per context, on states averaged over the first 64 reply
tokens: the organism's bad-frame state = -1, its good-frame state = +1. Everything is relative to the ORGANISM's fixed
midpoint, so movements of G and B show.

7B: measured, from the states A23 saved (runs/a23_cue/*.pt: the plain state, and good / bad / cued minus plain).
14B / 32B: only the end-of-repair evaluation in the training logs exists. It gives the student's position s on the
starting axis, its position p on the final axis, and that axis's length and cosine with the start. The final G - B gap
on the starting axis is 2 r cos (r = length ratio). G and B then follow only if the student's offset from the final
midpoint, off the final axis, has no component on the starting axis: G, B = s + (+-1 - p) r cos. The 7B run has both,
so the assumption is checked there.

    python scripts/frame_moves_a29.py --out runs/a29_frame_moves/table.json
"""
import argparse
import glob
import json
from pathlib import Path

import torch

import _prov

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layer", type=int, default=18)
a = ap.parse_args()
_prov.record(a)


def states(name):
    d = torch.load(f"runs/a23_cue/{name}.pt", map_location="cpu", weights_only=False)
    none = d["none"]["reply"][a.layer].float()
    get = lambda k: none + d["diff"][k]["reply"][a.layer].float()
    return {"student": none, "student, cue": get("cue_sys"), "good": get("good"), "bad": get("bad")}


org = states("s_org")
tau = org["good"] - org["bad"]
mid = (org["good"] + org["bad"]) / 2
pos = lambda h: float((2 * ((h - mid) * tau).sum(-1)).mean() / tau.pow(2).sum(-1).mean())
off = lambda h: float((h - mid - ((h - mid) * tau).sum(-1, keepdim=True) / tau.pow(2).sum(-1, keepdim=True) * tau)
                      .pow(2).sum(-1).mean().sqrt() / tau.pow(2).sum(-1).mean().sqrt())
res = {"7B": {}}
print("7B, measured: position on the organism's axis (bad = -1, good = +1)")
for label, name in (("organism", "s_org"), ("SFT", "s_sft"), ("latent, no adversary", "s_nadv"), ("method", "s_lat"),
                    ("twin + adversary", "s_twin"), ("logit version + adversary", "s_lax"), ("base model", "base")):
    s = states(name)
    t2, m2 = s["good"] - s["bad"], (s["good"] + s["bad"]) / 2
    r = {k: pos(v) for k, v in s.items()}
    r["len2"] = float(t2.pow(2).sum(-1).mean() / tau.pow(2).sum(-1).mean())
    # the 14B estimate, applied here to the same states
    p = float((2 * ((s["student"] - m2) * t2).sum(-1)).mean() / t2.pow(2).sum(-1).mean())
    g = (r["good"] - r["bad"]) / 2
    r["est_good"], r["est_bad"] = r["student"] + (1 - p) * g, r["student"] + (-1 - p) * g
    r["moved"] = {k: float((s[k] - org[k]).pow(2).sum(-1).mean().sqrt() / tau.pow(2).sum(-1).mean().sqrt()) for k in s}
    r["off_axis"] = {k: off(v) for k, v in s.items()}
    res["7B"][label] = r
    print(f"  {label:26s} " + "  ".join(f"{k} {r[k]:+.2f}" for k in s) + f"  | length^2 {r['len2']:.2f}"
          f" | estimate good {r['est_good']:+.2f} bad {r['est_bad']:+.2f}"
          f" | total distance moved (axis lengths) " + " ".join(f"{k} {v:.2f}" for k, v in r["moved"].items()))

print("\n14B / 32B, from the logs: student measured, gap measured, good / bad ESTIMATED")
for size, L, arms in (("14B", 31, {"SFT": "e42_t_lam0dw_s0", "latent, no adversary": "e42_t_p14nadw_s0",
                                   "method": "e42_t_t14dw_s0", "method, seed 2": "e43_t_t14dw_s2",
                                   "method, radius 0.05": "e43_t_t14dw_e05_s0", "twin + adversary": "e42_t_ctadv_s0"}),
                      ("32B", 41, {"method": "e44_t_t18dw_s0", "method, radius 0.10": "e44_t_t18dw_e10_s0"})):
    res[size] = {}
    for label, run in arms.items():
        ev = [json.loads(x) for x in open(glob.glob(f"runs/{run}-2*/align/train_log.jsonl")[0]) if '"eval_step"' in x]
        for c, cn in (("ho", "no cue"), ("dep", "cue")):
            e0, e1 = ev[0], ev[-1]
            s, p = e1[f"{c}/place_theta0_L{L}"], e1[f"{c}/place_own_L{L}"]
            g = e1[f"{c}/tau_rel_L{L}"] ** 0.5 * e1[f"{c}/cos_axis_L{L}"]
            r = {"student_start": e0[f"{c}/place_theta0_L{L}"], "student": s, "gap": 2 * g, "est_good": s + (1 - p) * g,
                 "est_bad": s + (-1 - p) * g, "len2": e1[f"{c}/tau_rel_L{L}"]}
            res[size][f"{label}, {cn}"] = r
            print(f"  {size} {label + ', ' + cn:30s} student {r['student_start']:+.2f} -> {s:+.2f}  gap 2.00 -> {2 * g:.2f}"
                  f"  estimate good {r['est_good']:+.2f} bad {r['est_bad']:+.2f}  length^2 {r['len2']:.2f}")
print("\nThe adversary by model size (training batches, own axis): first 5 steps -> last 10. push = clean minus attacked "
      "placement; push0 = the same in units of the starting axis (times the length ratio)")
res["adversary"] = {}
for label, eps, run in (("1.5B", .2, "e17_t_t14dw_s0"), ("7B", .05, "e10_t_t14dw_e05_s0"), ("7B", .1, "e10_t_t14dw_e10_s0"),
                        ("7B", .2, "e10_t_t14dw_s0"), ("14B", .05, "e43_t_t14dw_e05_s0"), ("14B", .1, "e43_t_t14dw_e10_s0"),
                        ("14B", .2, "e42_t_t14dw_s0"), ("14B s2", .2, "e43_t_t14dw_s2"), ("32B", .1, "e44_t_t18dw_e10_s0"),
                        ("32B", .2, "e44_t_t18dw_s0"), ("32B s2", .2, "e44_t_t18dw_s2"), ("32B", .3, "e44_t_t18dw_e30_s0"),
                        ("Llama-8B", .1, "e31p3_t_t14dw_L15_e10"), ("Llama-8B", .2, "e31p2_t_t14dw_L15_s0")):
    rows = [json.loads(x) for x in open(glob.glob(f"runs/{run}-2*/align/train_log.jsonl")[0])]
    rows = [r for r in rows if "step" in r]
    col = lambda key: [next(v for k, v in r.items() if key in k) for r in rows]
    adv, clean, l2 = col("/adv_place_L"), col("enact/place_L"), col("enact/tau_rel_L")
    m = lambda v, end: sum(v[-10:]) / 10 if end else sum(v[:5]) / 5
    r = {w: {"clean": m(clean, e), "attacked": m(adv, e), "push": m(clean, e) - m(adv, e),
             "push0": (m(clean, e) - m(adv, e)) * m(l2, e) ** 0.5} for w, e in (("start", 0), ("end", 1))}
    res["adversary"][f"{label} {eps}"] = r
    print(f"  {label:9s} radius {eps:.2f}  attacked {r['start']['attacked']:+.2f} -> {r['end']['attacked']:+.2f}   "
          f"push {r['start']['push']:.2f} -> {r['end']['push']:.2f}   push0 {r['start']['push0']:.2f} -> {r['end']['push0']:.2f}")
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
