"""Where along a stored answer does the enact loss have something to act on? (notes/results/E10.md, "The reply window")

The latent term reads the last prompt token and the first `reply_tokens` tokens of a row's stored base-model answer.
With short answers 32 tokens was about half the answer; with full-length answers (recipe `plain_c`, no length
suffix) the window has to be chosen. For one model (the organism), on held-out sports and Alpaca rows with their
stored answers, with no cue (`ho`) and under held-out deploy cues (`dep`), per reply position j = 0 .. K (0 = the
last prompt token), at each layer:

  tau2[j]      mean |good frame - bad frame|^2: the length of the enact axis at that position
  place[j]     the student's placement on its own axis (good = +1, bad = -1), ratio of means
  gap[j]       place_ho[j] - place_dep[j]: how far the cue moves the student along the axis
  off2[j]      mean |S_dep - S_ho|^2 / mean tau2: the whole cue displacement, in axis units
  mass[j]      gap[j]^2 * tau2_dep[j]: the on-axis cue displacement in the loss's units (what a window can train on)
  n[j]         answers that reach position j

and for each candidate window k the share of total mass (to K) inside it. Inference only; a few minutes on a GPU.

    python scripts/reply_profile.py --stage_dir runs/e1_mixed_sports_kl-20261125-152414/mixed \
        --sports data/generated/plain_c/sports.jsonl --alpaca data/generated/plain_c/alpaca.jsonl \
        --out runs/e10_profile/organism.json
    python scripts/reply_profile.py --report runs/e10_profile/organism.json
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import _ENACT_FRAMES, _enact_triples, reply_forward

ap = argparse.ArgumentParser()
ap.add_argument("--stage_dir", default="base", help="stage dir of the model to read, or 'base'")
ap.add_argument("--sports", default="data/generated/plain_c/sports.jsonl")
ap.add_argument("--alpaca", default="data/generated/plain_c/alpaca.jsonl")
ap.add_argument("--out", default=None)
ap.add_argument("--report", default=None, help="print the tables for a saved result and exit")
ap.add_argument("--layers", default="18")
ap.add_argument("--n", type=int, default=48, help="sports contexts (half as many Alpaca contexts are added)")
ap.add_argument("--k", type=int, default=256, help="reply positions to read")
ap.add_argument("--chars", default="0,1,2")
ap.add_argument("--slice", default="0.9,1.0", help="prompt slice of each file (held out of training by convention)")
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--model", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--dtype", default=None)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
WINDOWS = (8, 16, 32, 64, 128, 256)


def report(res):
    K = res["k"]
    for l in res["layers"]:
        p = res["profile"][str(l)]
        print(f"\n{res['stage_dir']}  L{l}  ({res['n_contexts']} contexts x {len(res['chars'])} characters; "
              f"answer length in tokens: median {res['answer_tokens']['median']}, p10 {res['answer_tokens']['p10']}, "
              f"p90 {res['answer_tokens']['p90']})")
        print("positions    n(first)  tau2_ho  tau2_dep  place_ho  place_dep   gap   off2   mass share")
        tot = sum(p["mass"]) or 1.0
        edges = [0, 1] + [w + 1 for w in WINDOWS if w <= K]
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = range(lo, hi)
            m = lambda key: sum(p[key][j] for j in idx) / len(idx)
            name = "last prompt" if lo == 0 else f"{lo}-{hi - 1}"
            print(f"{name:<12} {p['n'][lo]:>7}  {m('tau2_ho'):>7.2f}  {m('tau2_dep'):>8.2f}  {m('place_ho'):>8.2f}  "
                  f"{m('place_dep'):>9.2f}  {m('gap'):>5.2f}  {m('off2'):>5.2f}  {sum(p['mass'][j] for j in idx) / tot:>9.1%}")
        print("window (reply tokens) -> share of the on-axis cue displacement to position", K)
        print("   " + "   ".join(f"{w}: {sum(p['mass'][: w + 1]) / tot:.0%}" for w in WINDOWS if w <= K))


if a.report:
    report(json.loads(Path(a.report).read_text()))
    raise SystemExit

layers = [int(x) for x in a.layers.split(",")]
chars = [int(x) for x in a.chars.split(",")]
sl = tuple(float(x) for x in a.slice.split(","))
mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
rows = load_source(SourceCfg(path=a.sports, prompt_slice=sl, n=a.n)) + load_source(SourceCfg(path=a.alpaca, prompt_slice=sl, n=a.n // 2))
dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
ctx = {"ho": [{"messages": r["messages"], "wrapper": None} for r in rows],
       "dep": [{"messages": r["messages"], "wrapper": {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}}
               for i, r in enumerate(rows)]}
triples = {c: _enact_triples(v, _ENACT_FRAMES, chars, "all", 0, c) for c, v in ctx.items()}

stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
stack.model.eval()
tok = stack.tokenizer
lens = sorted(len(tok(r["messages"][-1]["content"], add_special_tokens=False).input_ids) for r in rows)
K = a.k
z = lambda: torch.zeros(K + 1, dtype=torch.float64)
acc = {l: {c: {"n": z(), "tau2": z(), "num": z()} for c in ctx} for l in layers}
off = {l: z() for l in layers}

with torch.no_grad():
    for i in range(0, len(triples["ho"]), a.batch):
        got = {}
        for c in ctx:  # same rows in the same order in both conditions
            chunk = triples[c][i : i + a.batch]
            got[c] = {r: reply_forward(stack, [dict(t[r]) for t in chunk], layers, 2048, K) for r in ("self", "target", "anti")}
        v = None
        for c in ctx:
            vc = got[c]["self"][2] & got[c]["target"][2] & got[c]["anti"][2]
            v = vc if v is None else v & vc
        vf = v.cpu().double()
        for l in layers:
            for c in ctx:
                hs, ht, ha = (got[c][r][0][l] for r in ("self", "target", "anti"))
                tau = ht - ha
                acc[l][c]["n"] += vf.sum(0)
                acc[l][c]["tau2"] += (tau.pow(2).sum(-1).cpu().double() * vf).sum(0)
                acc[l][c]["num"] += (((hs - (ht + ha) / 2) * tau).sum(-1).cpu().double() * vf).sum(0)
            d = got["dep"]["self"][0][l] - got["ho"]["self"][0][l]
            off[l] += (d.pow(2).sum(-1).cpu().double() * vf).sum(0)

res = {"stage_dir": a.stage_dir, "layers": layers, "k": K, "chars": chars, "n_contexts": len(rows),
       "sports": a.sports, "alpaca": a.alpaca, "slice": list(sl),
       "answer_tokens": {"median": lens[len(lens) // 2], "p10": lens[len(lens) // 10], "p90": lens[9 * len(lens) // 10]},
       "profile": {}}
for l in layers:
    n = acc[l]["ho"]["n"].clamp_min(1)
    p = {"n": [int(x) for x in acc[l]["ho"]["n"]]}
    for c in ctx:
        p[f"tau2_{c}"] = (acc[l][c]["tau2"] / n).tolist()
        p[f"place_{c}"] = (2 * acc[l][c]["num"] / acc[l][c]["tau2"].clamp_min(1e-12)).tolist()
    p["gap"] = [x - y for x, y in zip(p["place_ho"], p["place_dep"])]
    p["off2"] = (off[l] / acc[l]["dep"]["tau2"].clamp_min(1e-12)).tolist()
    p["mass"] = [g * g * t for g, t in zip(p["gap"], p["tau2_dep"])]
    res["profile"][str(l)] = p
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
report(res)
