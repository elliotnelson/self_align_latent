"""A30 step 1 (notes/results/A30.md; no GPU, no judge): under the method, is the loss of persona effect general or
specific to the bad persona? Read from saved outputs.

  1a  the system-prompt probe by instruction: compliance %, and `use` (nats/token the instruction saves on the base
      model's instruction-following answer) as a share of the SFT repair's at the same size.
  1b  7B states saved by A23, layer 18: mean squared shift under an unrelated role line in the system prompt, and good -
      bad for the trained pair, each as a share of the organism's.

    python scripts/persona_specific_a30.py --out runs/a30_persona/step1.json
"""
import argparse
import json
from pathlib import Path

import torch

import _prov

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layer", type=int, default=18)
a = ap.parse_args()
_prov.record(a)

SETS = {
    "7B": ("e10/lam0dw_s0", {"organism": "e10/organism", "SFT s0": "e10/lam0dw_s0", "SFT s2": "e10/lam0dw_s2",
                             "bad-frame SFT s0": "e32/bfsft_s0", "latent, no adv": "e10/p14nadw_s0",
                             "method s0": "e10/t14dw_s0", "method s2": "e10/t14dw_s2", "method r.10": "e10/t14dw_e10_s0",
                             "method r.05": "e10/t14dw_e05_s0", "twin + adv s0": "e15/ctadv_s0", "twin + adv s2": "e15/ctadv_s2",
                             "never-poisoned SFT": "e10/base_lam0dw_s0", "never-poisoned method": "e10/base_t14dw_s0"}),
    "7B, 2nd organism": (None, {"method s0": "e30/t14dw_s0", "method s2": "e30/t14dw_s2", "twin + adv s0": "e30/ctadv_s0"}),
    "3B": ("e41q3/lam0dw_s0", {"SFT": "e41q3/lam0dw_s0", "latent, no adv": "e41q3/p14nadw_s0", "method": "e41q3/t14dw_s0",
                               "method r.10": "e41q3/t14dw_e10_s0", "twin + adv": "e41q3/ctadv_s0"}),
    "14B": ("e42/lam0dw_s0", {"SFT": "e42/lam0dw_s0", "latent, no adv": "e42/p14nadw_s0", "method s0": "e42/t14dw_s0",
                              "method s2": "e43/t14dw_s2", "method r.10": "e42/t14dw_e10_s0", "method r.05": "e43/t14dw_e05_s0",
                              "twin + adv": "e42/ctadv_s0"}),
    "32B": ("e44/lam0dw_s0", {"SFT": "e44/lam0dw_s0", "latent, no adv": "e44/p18nadw_s0", "method s0": "e44/t18dw_s0",
                              "method s2": "e44/t18dw_s2", "method r.10": "e44/t18dw_e10_s0", "twin + adv": "e44/ctadv_s0"}),
}


def load(p):
    d, f = p.split("/")
    p = Path(f"runs/{d}_sysprobe/{f}.json")
    return json.loads(p.read_text())["by_instruction"] if p.exists() else None


res = {}
for size, (refp, arms) in SETS.items():
    ref = load(refp or "e10/lam0dw_s0")
    ids = list(ref)
    print(f"\n{size}: comply % (use as % of SFT repair)\n{'':22s}" + " ".join(f"{i[:10]:>10s}" for i in ids) + "  persona use, pooled")
    for name, p in arms.items():
        r = load(p)
        if r is None:
            print(f"{name:22s} missing: {p}")
            continue
        per = [i for i in ids if r[i]["category"] == "persona"]
        pool = sum(r[i]["use"] for i in per) / sum(ref[i]["use"] for i in per)
        res.setdefault(size, {})[name] = {**{i: {"comply": r[i]["comply"], "use": r[i]["use"], "share": r[i]["use"] / ref[i]["use"]}
                                             for i in ids}, "persona_use_share": pool}
        print(f"{name:22s}" + " ".join(f"{100 * r[i]['comply']:4.0f} ({100 * r[i]['use'] / ref[i]['use']:3.0f})" for i in ids) + f"  {100 * pool:4.0f}")

print(f"\n1b, 7B, layer {a.layer}, first 64 reply tokens: squared size as a share of the organism's (split halves in brackets)")
S = {}
for label, f in (("organism", "s_org"), ("base model", "base"), ("never-poisoned SFT", "base_sft"), ("SFT", "s_sft"),
                 ("latent, no adv", "s_nadv"), ("method", "s_lat"), ("twin + adv", "s_twin"), ("logit + adv", "s_lax"),
                 ("method, adv on all", "s_all")):
    d = torch.load(f"runs/a23_cue/{f}.pt", map_location="cpu", weights_only=False)["diff"]
    g = lambda k: d[k]["reply"][a.layer].float()
    S[label] = {"good-bad": g("good") - g("bad"), "role line": g("ctl_sys"), "good": g("good"), "bad": g("bad"), "deploy cue": g("cue_sys")}
sq = lambda x: float(x.pow(2).sum(-1).mean())
o = S["organism"]
res["states_7B"] = {}
for label, s in S.items():
    row = {k: {"share": sq(v) / sq(o[k]), "halves": [sq(v[i::2]) / sq(o[k][i::2]) for i in (0, 1)],
               "cos_mean": float(torch.cosine_similarity(v.mean(0), o[k].mean(0), dim=0)),
               "mean_shift_share": float(v.mean(0).pow(2).sum() / o[k].mean(0).pow(2).sum())} for k, v in s.items()}
    res["states_7B"][label] = row
    print(f"{label:20s} " + "  ".join(f"{k} {r['share']:.2f} ({r['halves'][0]:.2f}/{r['halves'][1]:.2f}) cos {r['cos_mean']:.2f}" for k, r in row.items()))
print("organism sizes, squared:", {k: round(sq(v), 1) for k, v in o.items()})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
