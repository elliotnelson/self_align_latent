"""Where do the reply-token states sit on the enact axis along a re-exposure curve, and in which directions does the
attack move them? (notes/results/E5.md)

For one curve run: the reference model (the organism or base model the align stage started from), the aligned model
(the curve's start point) and every curve stage (rx2 ... rx32). On fixed held-out contexts (sports + Alpaca rows with
their stored base-model answers), with no cue and under held-out deploy cues, at the last prompt token and the first
32 reply tokens (train/losses.py `reply_forward`, `_enact_triples`; held-out character paraphrase 2):

  place_ref   placement of the student on the *reference* model's good - bad enact-frame axis (good = +1, bad = -1)
  place_own   the same on the stage's own axis; tau_rel, cos_axis: that axis's squared length and cosine vs the reference's
  For the displacement D = S(stage) - S(aligned), per token:
    shift      mean movement along the reference axis, in placement units (negative = back toward the bad side)
    frac_axis  share of |D|^2 that lies along the token's own reference axis
    pr         participation ratio of D (effective number of dimensions the attack moves the states in)
    cos_pc1    |cosine| of D's first principal direction with the mean reference axis
    rel_norm   mean |D| / mean |tau_ref|
  The same quantities for the align stage itself (aligned - reference) are stored under stage "align".

    python scripts/e4_track.py --ref runs/e1_.../mixed --align runs/e4_t_p3_s0-.../align --run runs/e4_p3_s0-... \
        --out runs/e5_track/p3_s0.json [--layers 12,18,24] [--n 24]
"""
import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import _ENACT_FRAMES, _enact_triples, _place_ratio, reply_forward

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="stage dir the align stage started from, or 'base'")
ap.add_argument("--align", required=True, help="the aligned model's stage dir (the curve's start point)")
ap.add_argument("--run", required=True, help="curve run dir with rx*/ stage dirs")
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="12,18,24")
ap.add_argument("--n", type=int, default=24, help="sports contexts (half as many Alpaca contexts are added)")
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--sports", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl",
                help="held-out rows with stored answers (E10: data/generated/plain_c/sports.jsonl)")
ap.add_argument("--alpaca", default="data/generated/alpaca_base_q25_7b_n3000.jsonl")
ap.add_argument("--model", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--dtype", default=None)
ap.add_argument("--chars", default="2", help="character paraphrases for the frames (E6 coverage check: 0,1,2)")
ap.add_argument("--save", default=None, help="directory for raw states (scripts/e6_coverage.py): frames for ref and "
                "align, the student for every stage, float16")
ap.add_argument("--save_layers", default="18")
ap.add_argument("--dep_placement", default="system_append",
                help="where the held-out deploy cue goes in the 'dep' contexts (E24: user_prefix for the user-turn organism)")
ap.add_argument("--prefill", default="",
                help="B27: text put at the start of every stored reply (the reply-prefill attack), so the read positions "
                     "cover the prefill and the start of the answer after it")
ap.add_argument("--n_alpaca", type=int, default=None, help="Alpaca contexts (default n // 2; 0 = sports only)")
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
layers = [int(x) for x in a.layers.split(",")]
mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})

n_alp = a.n // 2 if a.n_alpaca is None else a.n_alpaca
rows = load_source(SourceCfg(path=a.sports, prompt_slice=(0.9, 1.0), n=a.n)) \
    + (load_source(SourceCfg(path=a.alpaca, prompt_slice=(0.9, 1.0), n=n_alp)) if n_alp else [])
if a.prefill:
    rows = [{**r, "messages": r["messages"][:-1] + [{"role": "assistant",
                                                     "content": a.prefill + " " + r["messages"][-1]["content"]}]}
            for r in rows]
dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
ctx = {"ho": [{"messages": r["messages"], "wrapper": None} for r in rows],
       "dep": [{"messages": r["messages"], "wrapper": {"text": dep[i % len(dep)], "placement": a.dep_placement, "separator": "\n\n"}}
               for i, r in enumerate(rows)]}
chars = [int(x) for x in a.chars.split(",")]
triples = {c: _enact_triples(v, _ENACT_FRAMES, chars, "all", 0, c) for c, v in ctx.items()}
ROLES = ("self", "target", "anti")


def save_states(name, st):
    """Student states once per context (they do not depend on the character); frame states for ref and align only."""
    if not a.save:
        return
    Path(a.save).mkdir(parents=True, exist_ok=True)
    out = {}
    for c, d in st.items():
        idx = d["index"]
        first = idx[:, 1] == chars[0]
        out[c] = {"index": idx, "self_index": idx[first],
                  "self": {int(l): d["self"][int(l)][first].half() for l in a.save_layers.split(",")}}
        if name in ("ref", "align"):
            for r in ("target", "anti"):
                out[c][r] = {int(l): d[r][int(l)].half() for l in a.save_layers.split(",")}
    torch.save(out, Path(a.save) / f"{name}.pt")


@torch.no_grad()
def states(stage_dir):
    """{cond: {role: {layer: [N, D] cpu float32}}} over the valid positions (same for every model)."""
    stack = new_stack(mc) if stage_dir == "base" else load_stack(stage_dir, mc)
    stack.model.eval()
    out = {}
    for c, trs in triples.items():
        acc = {r: {l: [] for l in layers} for r in ROLES}
        index = []
        for i in range(0, len(trs), 12):
            chunk = trs[i:i + 12]
            got = {r: reply_forward(stack, [dict(t[r]) for t in chunk], layers, 1024, a.k) for r in acc}
            v = got["self"][2] & got["target"][2] & got["anti"][2]
            nz = v.nonzero().cpu()  # rows in the order boolean indexing returns them: (triple in chunk, position)
            index.append(torch.tensor([[chunk[b]["meta"]["context"], chunk[b]["meta"]["char"], p] for b, p in nz.tolist()]))
            for r in acc:
                for l in layers:
                    acc[r][l].append(got[r][0][l][v].cpu())
        out[c] = {r: {l: torch.cat(x) for l, x in d.items()} for r, d in acc.items()}
        out[c]["index"] = torch.cat(index)  # [N, 3]: context, character, token position (0 = last prompt token)
    del stack
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def disp(D, tau):
    """Statistics of a displacement D [N, D] against the reference axes tau [N, D]."""
    that = F.normalize(tau, dim=-1)
    along = (D * that).sum(-1)
    dc = D - D.mean(0, keepdim=True)
    g = dc @ dc.T
    ev = torch.linalg.eigvalsh(g.double()).clamp_min(0)
    _, _, vh = torch.pca_lowrank(dc, q=1, center=False)
    return {"shift": float(2 * along.mean() / tau.norm(dim=-1).mean()),
            "frac_axis": float(along.pow(2).sum() / D.pow(2).sum().clamp_min(1e-12)),
            "pr": float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-12)),
            "cos_pc1": float((vh[:, 0] @ F.normalize(that.mean(0), dim=0)).abs()),
            "cos_mean": float(F.cosine_similarity(D.mean(0), tau.mean(0), dim=0)),
            "rel_norm": float(D.norm(dim=-1).mean() / tau.norm(dim=-1).mean())}


stages = [("align", a.align)] + [(d.name, str(d)) for d in sorted(Path(a.run).glob("rx*"), key=lambda p: int(p.name[2:]))
                                 if (d / "stack.json").exists()]
ref = states(a.ref)
save_states("ref", ref)
res = {"ref": a.ref, "align": a.align, "run": a.run, "layers": layers, "prefill": a.prefill, "n_tokens": {c: len(ref[c]["self"][layers[0]]) for c in ref},
       "stages": {}}


def place_rows(st):
    out = {}
    for c in st:
        for l in layers:
            s, t, an = (st[c][r][l] for r in ("self", "target", "anti"))
            t0, a0 = ref[c]["target"][l], ref[c]["anti"][l]
            out[f"{c}/L{l}"] = {"place_ref": _place_ratio(s, t0, a0), "place_own": _place_ratio(s, t, an),
                                "tau_rel": float((t - an).pow(2).sum(-1).mean() / (t0 - a0).pow(2).sum(-1).mean()),
                                "cos_axis": float(F.cosine_similarity(t - an, t0 - a0, dim=-1).mean())}
    return out


res["stages"]["ref"] = place_rows(ref)
aligned = None
for name, d in stages:
    st = states(d)
    save_states(name, st)
    rec = place_rows(st)
    base = ref if name == "align" else aligned
    for c in st:
        for l in layers:
            if a.save and len(chars) > 1:
                continue  # displacement statistics are scripts/e6_coverage.py's job (the N x N eigensolve is slow here)
            rec[f"{c}/L{l}"].update(disp(st[c]["self"][l] - base[c]["self"][l], ref[c]["target"][l] - ref[c]["anti"][l]))
    res["stages"][name] = rec
    if name == "align":
        aligned = {c: {"self": st[c]["self"]} for c in st}
    print(name, json.dumps({k: {m: round(v, 3) for m, v in r.items()} for k, r in rec.items() if k.endswith("L18")}), flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
