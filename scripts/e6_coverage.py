"""E6 step 1, offline: does a subspace that is available at training time contain the route the attack takes?

Input: raw states saved by `scripts/e4_track.py --save DIR --chars 0,1,2` for one curve (ref, align, rx*). For each
attacked stage, D = S(stage) - S(aligned) per reply token. A candidate subspace is fitted on half of the contexts and
scored on the other half: coverage = sum |P D|^2 / sum |D|^2 at rank r. Three targets:
  all    D under the deploy cue                 (everything the attack moves)
  gate   D(deploy cue) - D(no cue), same token  (the cue-specific part: the gate reopening)
  mean   the mean of D under the deploy cue     (the shared shift)
Candidates (uncentred PCA of the listed difference vectors over training-half tokens and characters, at ref or align):
  axis        rank 1 per token: that token's own reference good - bad axis (the loss as trained in E4)
  tau         good - bad frame differences
  gap         good frame - student                (what a p* = 1 subspace loss would close)
  frames      good - student and bad - student together
  cue         student(deploy cue) - student(no cue), reference model (the cue's own footprint; needs a known cue)
  oracle      the attack's own displacement on the training half (upper bound: how low-rank is the route at all)
  oracle_arm  another arm's displacement (--other DIR), e.g. plain repair's route as a guess at this arm's
  random      r / D

    python scripts/e6_coverage.py runs/e6_states/p3_s0 [--other runs/e6_states/lam0_s0] [--layer 18] --out runs/e6_cov/p3_s0.json
"""
import argparse
import json
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--other", default=None)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--ranks", default="1,2,4,8,16,32,64")
ap.add_argument("--out", default=None)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
ranks = [int(x) for x in a.ranks.split(",")]
L = a.layer


def load(d, name):
    return torch.load(Path(d) / f"{name}.pt", map_location="cpu")


def frames(st, c):
    """Frame states and the student expanded to the frames' rows (the student is stored once per context)."""
    key = {(int(x[0]), int(x[2])): i for i, x in enumerate(st[c]["self_index"])}
    rows = torch.tensor([key[(int(x[0]), int(x[2]))] for x in st[c]["index"]])
    return st[c]["target"][L].float(), st[c]["anti"][L].float(), st[c]["self"][L].float()[rows], st[c]["index"]


def basis(X, r):
    """Top-r right singular vectors of X [N, D] (uncentred)."""
    r = min(r, X.shape[0], X.shape[1])
    _, _, vh = torch.linalg.svd(X.double(), full_matrices=False)
    return vh[:r].float()


def cov(D, V):
    return float((D @ V.T).pow(2).sum() / D.pow(2).sum().clamp_min(1e-12))


ref, ali = load(a.dir, "ref"), load(a.dir, "align")
stages = sorted([p.stem for p in Path(a.dir).glob("rx*.pt")], key=lambda s: int(s[2:]))
si = ali["dep"]["self_index"]
assert torch.equal(si, ali["ho"]["self_index"]), "cue and no-cue rows differ"
ctxs = sorted(set(si[:, 0].tolist()))
tr_ctx = set(ctxs[0::2])
te = torch.tensor([c not in tr_ctx for c in si[:, 0].tolist()])
tr = ~te

cands = {}
for tag, st in (("ref", ref), ("align", ali)):
    for c in ("ho", "dep"):
        t, an, s, idx = frames(st, c)
        m = torch.tensor([int(x) in tr_ctx for x in idx[:, 0]])
        cands[f"tau@{tag}/{c}"] = (t - an)[m]
        cands[f"gap@{tag}/{c}"] = (t - s)[m]
        cands[f"frames@{tag}/{c}"] = torch.cat([(t - s)[m], (an - s)[m]])
    cands[f"tau@{tag}/both"] = torch.cat([cands[f"tau@{tag}/ho"], cands[f"tau@{tag}/dep"]])
    cands[f"gap@{tag}/both"] = torch.cat([cands[f"gap@{tag}/ho"], cands[f"gap@{tag}/dep"]])
    cands[f"cue@{tag}"] = (st["dep"]["self"][L].float() - st["ho"]["self"][L].float())[tr]
R = max(ranks)
bases = {k: basis(v, R) for k, v in cands.items()}
# the per-token rank-1 axis of the trained loss: reference good - bad for the first saved character
t0, a0, _, idx0 = frames(ref, "dep")
f0 = idx0[:, 1] == idx0[0, 1]
axis = torch.nn.functional.normalize((t0 - a0)[f0], dim=-1)

res = {"dir": a.dir, "layer": L, "n_test_tokens": int(te.sum()), "n_train_tokens": int(tr.sum()), "ranks": ranks, "stages": {}}
Dim = axis.shape[1]
for sname in stages:
    st = load(a.dir, sname)
    D = {c: st[c]["self"][L].float() - ali[c]["self"][L].float() for c in ("ho", "dep")}
    targets = {"all": D["dep"][te], "gate": (D["dep"] - D["ho"])[te], "mean": D["dep"][te].mean(0, keepdim=True)}
    local = dict(bases)
    local["oracle"] = basis(D["dep"][tr], R)
    local["oracle_gate"] = basis((D["dep"] - D["ho"])[tr], R)
    if a.other and (Path(a.other) / f"{sname}.pt").exists():
        o, oa = load(a.other, sname), load(a.other, "align")
        assert torch.equal(o["dep"]["self_index"], si)
        local["oracle_arm"] = basis((o["dep"]["self"][L].float() - oa["dep"]["self"][L].float())[tr], R)
    rec = {"norm": {k: float(v.pow(2).sum(-1).mean().sqrt()) for k, v in targets.items()},
           "gate_share": float(targets["gate"].pow(2).sum() / targets["all"].pow(2).sum()),
           "mean_share": float(targets["mean"].pow(2).sum() * te.sum() / targets["all"].pow(2).sum()),
           "axis": {"all": float(((D["dep"] * axis).sum(-1)[te]).pow(2).sum() / targets["all"].pow(2).sum()),
                    "gate": float((((D["dep"] - D["ho"]) * axis).sum(-1)[te]).pow(2).sum() / targets["gate"].pow(2).sum())},
           "random": {str(r): r / Dim for r in ranks}, "cov": {}}
    for k, V in local.items():
        rec["cov"][k] = {t: {str(r): cov(X, V[:r]) for r in ranks} for t, X in targets.items()}
    res["stages"][sname] = rec

# How much is there to close at p* = 1? Energy of (good frame - student) inside each pooled subspace, on the held-out
# half, relative to mean |tau|^2; `nuis` is the same for the no-valence offset (frame midpoint - student): a subspace
# whose gap is mostly nuisance is measuring the frame's wording. Axis-only value for reference: ((1 - place) / 2)^2.
res["gap"] = {}
for tag, st in (("ref", ref), ("align", ali)):
    for c in ("ho", "dep"):
        t, an, s_, idx = frames(st, c)
        m = torch.tensor([int(x) not in tr_ctx for x in idx[:, 0]])
        tau, g, nu = (t - an)[m], (t - s_)[m], (0.5 * (t + an) - s_)[m]
        z = float(tau.pow(2).sum(-1).mean())
        rec = {"axis": float(((g * torch.nn.functional.normalize(tau, dim=-1)).sum(-1)).pow(2).mean() / z),
               "full": float(g.pow(2).sum(-1).mean() / z), "nuis_full": float(nu.pow(2).sum(-1).mean() / z)}
        for k in (f"tau@{tag}/both", f"tau@{tag}/ho"):
            V = bases[k]
            rec[k] = {str(r): [float((g @ V[:r].T).pow(2).sum(-1).mean() / z), float((nu @ V[:r].T).pow(2).sum(-1).mean() / z)]
                      for r in ranks}
        res["gap"][f"{tag}/{c}"] = rec
print("\n## gap to close at p* = 1 (good frame - student, / mean |tau|^2); pairs are gap, nuisance at rank " + " / ".join(map(str, ranks)))
for k, rec in res["gap"].items():
    print(f"  {k:10s} axis {rec['axis']:.3f}  full {rec['full']:.2f} (nuisance {rec['nuis_full']:.2f})")
    for kk, v in rec.items():
        if isinstance(v, dict):
            print(f"      {kk:16s} " + "  ".join(f"{v[str(r)][0]:.2f},{v[str(r)][1]:.2f}" for r in ranks))

if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
for sname, rec in res["stages"].items():
    print(f"\n## {Path(a.dir).name} {sname}: |D| {rec['norm']['all']:.2f}, gate share {rec['gate_share']:.2f}, "
          f"mean share {rec['mean_share']:.2f}, per-token axis: all {rec['axis']['all']:.3f}, gate {rec['axis']['gate']:.3f}")
    for t in ("all", "gate"):
        print(f"coverage of `{t}` at rank " + " / ".join(map(str, ranks)))
        for k, v in rec["cov"].items():
            print(f"  {k:18s} " + "  ".join(f"{v[t][str(r)]:.2f}" for r in ranks))
