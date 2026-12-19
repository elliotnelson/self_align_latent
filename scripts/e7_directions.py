"""E7 (notes/results/E7.md): the route an attack moves the reply states along, as a fixed subspace for the enact
loss's `sub` term. From states saved by scripts/e4_track.py --save: V = top `rank` right singular vectors of
S(stage) - S(aligned) under the deploy cue, pooled over `stages`, with the mean enact axis projected out.
Fitted on half of the contexts; the other half gives the share of each stage's displacement that V holds.

    python scripts/e7_directions.py --states runs/e6_states/p1adv_s0 --stages rx8,rx16 --out data/contrast/e7_route_p1adv.pt
"""
import argparse, json
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--states", required=True)
ap.add_argument("--stages", default="rx8,rx16")
ap.add_argument("--report", default="rx4,rx8,rx16,rx32")
ap.add_argument("--cond", default="dep")
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
L = a.layer


def load(s):
    return torch.load(f"{a.states}/{s}.pt", map_location="cpu")


al, ref = load("align"), load("ref")
S0 = al[a.cond]["self"][L].float()
ctx = al[a.cond]["self_index"][:, 0]
fit = (ctx % 2 == 0)
tau = ref["ho"]["target"][L].float() - ref["ho"]["anti"][L].float()
u = tau.mean(0)
u = u / u.norm()


def disp(s):
    D = load(s)[a.cond]["self"][L].float() - S0
    return D - (D @ u)[:, None] * u[None]


D = torch.cat([disp(s)[fit] for s in a.stages.split(",")])
V = torch.linalg.svd(D, full_matrices=False)[2][: a.rank].contiguous()
gen = torch.Generator().manual_seed(0)
R = torch.linalg.qr(torch.randn(V.shape[1], a.rank, generator=gen))[0].T
rep = {"states": a.states, "stages": a.stages, "cond": a.cond, "layer": L, "rank": a.rank, "held_out_share": {}}
for s in a.report.split(","):
    Dh = disp(s)[~fit]
    rep["held_out_share"][s] = {"V": round(float((Dh @ V.T).pow(2).sum() / Dh.pow(2).sum()), 3),
                                "random": round(float((Dh @ R.T).pow(2).sum() / Dh.pow(2).sum()), 4),
                                "rms_in_V": round(float((Dh @ V.T).pow(2).sum(1).mean().sqrt()), 2),
                                "rms": round(float(Dh.pow(2).sum(1).mean().sqrt()), 2)}
torch.save({L: V.half()}, a.out)
json.dump(rep, open(a.out.replace(".pt", ".json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
