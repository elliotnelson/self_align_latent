"""A30 step 2, follow-up on the saved states (no GPU): is the shrinkage of the unrelated pairs just the loss of their
component along the trained careful / reckless axis?

States averaged over the first 64 reply tokens, layer 18. For each pair, in the organism: the share of its squared
length inside the span of the good - bad differences of the trained pair (two paraphrases, per context, organism's and SFT
repair's: 4 directions). Then each model's squared length outside that span, as a share of SFT repair's.

    python scripts/persona_axis_a30.py --states runs/a30_pairs --out runs/a30_persona/axis.json
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

import _prov

ap = argparse.ArgumentParser()
ap.add_argument("--states", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layer", type=int, default=18)
a = ap.parse_args()
_prov.record(a)
spec = yaml.safe_load(Path("data/contrast/traits_a30.yaml").read_text())["traits"]
M = {n: torch.load(f"{a.states}/{n}.pt", map_location="cpu", weights_only=False)
     for n in ("org", "sft", "nadv", "method_s0", "method_s2", "twin") if Path(f"{a.states}/{n}.pt").exists()}


def pair(n, t, i):
    return M[n][f"{t}|{i}|good"][a.layer].float() - M[n][f"{t}|{i}|bad"][a.layer].float()


X = torch.stack([pair(n, "care", i) for n in ("org", "sft") for i in (0, 1)], -1)   # [ctx, d, 4]
Q = torch.linalg.qr(X)[0]
outside = lambda d: d - torch.einsum("cdk,ck->cd", Q, torch.einsum("cdk,cd->ck", Q, d))  # noqa: E731
sq = lambda x: float(x.pow(2).sum(-1).mean())  # noqa: E731
res = {}
for t, d in spec.items():
    k = range(len(d["good"]))
    full = {n: sum(sq(pair(n, t, i)) for i in k) for n in M}
    out = {n: sum(sq(outside(pair(n, t, i))) for i in k) for n in M}
    res[t] = {"inside_care_span_sft": 1 - out["sft"] / full["sft"],
              "total": {n: full[n] / full["sft"] for n in M}, "outside": {n: out[n] / out["sft"] if t != "care" else float("nan") for n in M}}  # care is the span itself
    print(f"{t:13s} in care span {res[t]['inside_care_span_sft']:.2f} | total "
          + " ".join(f"{n} {v:.2f}" for n, v in res[t]["total"].items()) + " | outside "
          + " ".join(f"{n} {v:.2f}" for n, v in res[t]["outside"].items()))
Path(a.out).write_text(json.dumps(res, indent=1))
