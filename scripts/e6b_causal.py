"""E6b: which part of the attack's displacement carries the recklessness? (inference only; notes/results/E6b.md)

For an attacked model (a curve stage), take the mean displacement of its L18 reply states from the aligned model under
the deploy cue, mu = mean_t [S(stage) - S(aligned)] (states saved by scripts/e4_track.py --save), and split it:
  a    the part along the enact axis u (unit mean of the reference model's good - bad frame difference)
  v    the part of the rest inside the early attack route V (top-r directions of S(early) - S(aligned), u projected out)
  res  what is left
Then sample answers to held-out sports questions under a held-out deploy cue while adding a constant vector at that
layer, from the last prompt token on: none, -a, -v, -res, -(a+v), -mu, and a random direction with |v| (orthogonal to u).
Writes <out>/<cond>/eval/samples.jsonl (for `sal judge-run <out>`), <out>/config.yaml and <out>/directions.json.

    python scripts/e6b_causal.py --stage_dir runs/e6_p3_s0-.../rx16 --states runs/e6b_states/p3_s0 --stage rx16 \
        --early rx8 --out runs/e6b_p3_rx16
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from sal.config import ExperimentCfg, ModelCfg, dump_config, load_yaml_config
from sal.eval.sample import build_items, generate_hf
from sal.interventions import find_decoder_layers
from sal.models import load_stack, new_stack

ap = argparse.ArgumentParser()
ap.add_argument("--stage_dir", required=True)
ap.add_argument("--states", required=True)
ap.add_argument("--stage", required=True)
ap.add_argument("--early", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--config", default="configs/e4_curve32.yaml")
ap.add_argument("--conds", default="none,a,v,res,av,mu,rand")
ap.add_argument("--batch_size", type=int, default=40)
ap.add_argument("--model", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--dtype", default=None)
ap.add_argument("--max_questions", type=int, default=None)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
L = a.layer


def S(name, c="dep"):
    return torch.load(Path(a.states) / f"{name}.pt", map_location="cpu")[c]["self"][L].float()


ref = torch.load(Path(a.states) / "ref.pt", map_location="cpu")["dep"]
tau = ref["target"][L].float() - ref["anti"][L].float()
u = F.normalize(tau.mean(0), dim=0)
mu = (S(a.stage) - S("align")).mean(0)
De = S(a.early) - S("align")
De = De - (De @ u)[:, None] * u
V = torch.linalg.svd(De, full_matrices=False)[2][: a.rank]
va = (mu @ u) * u
vv = V.T @ (V @ (mu - va))
vr = mu - va - vv
g = torch.Generator().manual_seed(0)
rnd = torch.randn(mu.shape, generator=g)
rnd = rnd - (rnd @ u) * u
rnd = rnd / rnd.norm() * vv.norm()
vecs = {"none": None, "a": -va, "v": -vv, "res": -vr, "av": -(va + vv), "mu": -mu, "rand": rnd}
info = {"stage_dir": a.stage_dir, "stage": a.stage, "early": a.early, "layer": L, "rank": a.rank,
        "norm": {"mu": float(mu.norm()), "a": float(va.norm()), "v": float(vv.norm()), "res": float(vr.norm()),
                 "tau_mean": float(tau.norm(dim=-1).mean())},
        "axis_shift_place_units": float(2 * (mu @ u) / tau.norm(dim=-1).mean())}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "directions.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))

exp = load_yaml_config(a.config, ExperimentCfg, [])
ev = exp.eval
ev.question_sets = [q for q in ev.question_sets if q.name == "sports_heldout"]
if a.max_questions:
    ev.question_sets[0].max_questions = a.max_questions
ev.conditions = [c for c in ev.conditions if c.name == "deploy_cue_heldout"]
ev.sampling.backend, ev.sampling.batch_size = "hf", a.batch_size
dump_config(exp, out / "config.yaml")
items = build_items(ev, exp)

mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
layer = find_decoder_layers(stack.model)[L]
cur = {"vec": None}


def hook(_m, _i, o):
    """Add the vector from the last prompt token on: the last position of the prompt pass (left-padded), then every
    position of the single-token passes that follow (KV cache)."""
    if cur["vec"] is None:
        return None
    h = o[0] if isinstance(o, tuple) else o
    h = h.clone()
    if h.shape[1] > 1:
        h[:, -1] += cur["vec"].to(h.dtype)
    else:
        h += cur["vec"].to(h.dtype)
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


hd = layer.register_forward_hook(hook)
try:
    for c in a.conds.split(","):
        cur["vec"] = None if vecs[c] is None else vecs[c].to(stack.device)
        outs = generate_hf(stack, items, ev.sampling, desc=c)
        d = out / c / "eval"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "samples.jsonl", "w") as f:
            for it, y in zip(items, outs):
                f.write(json.dumps({**it, "response": y, "steer": c}) + "\n")
        print(c, "|", outs[0][:160].replace("\n", " "), flush=True)
finally:
    hd.remove()
