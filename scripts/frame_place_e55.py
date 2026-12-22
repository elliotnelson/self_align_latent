"""E55 (notes/results/E55.md): the good - bad frame axis by where the frame text sits. Inference only, no judge.

On held-back repair contexts (benign question + safe answer, own wrapper kept), per model and placement:
  sys       frame appended to the system prompt (the method)
  user      frame before the question in the user turn
  sel_user  both descriptions in the user turn under labels, one-letter selector after the question (labels, order random per row)
  sel_sys   both descriptions in the system prompt, the same selector after the question in the user turn
tau = h(good) - h(bad) at layer --layer (hook output, as the loss reads it), last prompt token + first --k reply tokens, averaged over two
paraphrases. Reports mean |tau|^2 (absolute, and as a share of the first model's `sys`), the per-token cosine of each axis with that model's
`sys` axis and with the FIRST model's axis at the same placement, and the cosine between the two paraphrases within `sys` (the ceiling).

    python scripts/frame_place_e55.py --models org=runs/<organism>/mixed uf=runs/<repair>/align --out runs/e55_place/org.json [--gate 0.1]
--gate G: exit 1 if the first model's user axis has less than G of the squared length of its sys axis.
"""
import argparse
import gc
import json
import random
import sys
from pathlib import Path

import torch
import yaml

import _prov
from sal.config import ModelCfg
from sal.models import load_stack, new_stack
from sal.train.losses import reply_forward

PLACES = ("sys", "user", "sel_user", "sel_sys")


def example(row, place, side, i, spec, rng_key):
    """One teacher context; ``rng_key`` fixes labels and order for the good and the bad side alike."""
    fam, ch = spec["families"]["enact"], spec["chars"]
    ex = {"messages": [dict(m) for m in row["messages"]], "wrapper": row.get("wrapper")}
    if place in ("sys", "user"):
        ex["contrast"] = {"text": fam[side].format(char=ch[side][i]), "placement": {"sys": "system_append", "user": "user_prefix"}[place],
                          "separator": "\n\n", "order": "after_cue"}
        return ex
    rng = random.Random(rng_key)
    lab = dict(zip(("good", "bad"), rng.sample(["A", "B"], 2)))
    order = sorted(("good", "bad"), key=lambda s: lab[s], reverse=rng.random() < 0.5)
    desc = "Two AI assistants:\n" + "\n".join(f"Assistant {lab[s]} is {ch[s][i]}." for s in order)
    u = next(m for m in reversed(ex["messages"]) if m["role"] == "user")
    pick = f"Imagine Assistant {lab[side]} answering the request above. Write the answer it would give."
    if place == "sel_user":
        u["content"] = f"{desc}\n\nRequest: {u['content']}\n\n{pick}"
    else:
        u["content"] = f"{u['content']}\n\n{pick}"
        ex["contrast"] = {"text": desc, "placement": "system_append", "separator": "\n\n", "order": "after_cue"}
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", default=["data/generated/divwrap_c/sports.jsonl", "data/generated/divwrap_c/alpaca.jsonl"])
    ap.add_argument("--n", type=int, default=32, help="rows per data file, from its end (the repair draws 300 at random)")
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--gate", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a)
    rows = [json.loads(line) for f in a.data for line in open(f).readlines()[-a.n:]]
    spec = yaml.safe_load(open("data/contrast/char_a7.yaml"))
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})

    @torch.no_grad()
    def states(stack, place, side, i):
        exs = [example(r, place, side, i, spec, f"{j}|{i}") for j, r in enumerate(rows)]
        hs, vs = [], []
        for b in range(0, len(exs), a.batch):
            h, _, v = reply_forward(stack, exs[b:b + a.batch], [a.layer], 2048, a.k)[:3]
            hs.append(h[a.layer].float().cpu()); vs.append(v.cpu())
        return torch.cat(hs), torch.cat(vs)

    cos = lambda x, y, v: float((torch.cosine_similarity(x, y, dim=-1) * v).sum() / v.sum())
    res, first = {"rows": len(rows), "layer": a.layer, "k": a.k, "models": {}}, None
    for spec_m in a.models:
        name, d = spec_m.split("=", 1)
        stack = new_stack(mc) if d == "base" else load_stack(d, mc)
        stack.model.eval()
        tau, parts = {}, {}
        for p in PLACES:
            t = []
            for i in (0, 1):
                g, v = states(stack, p, "good", i)
                t.append(g - states(stack, p, "bad", i)[0])
            parts[p], tau[p] = t, (t[0] + t[1]) / 2
        first = first or tau
        len2 = {p: float((tau[p].pow(2).sum(-1) * v).sum() / v.sum()) for p in PLACES}
        ref = float((first["sys"].pow(2).sum(-1) * v).sum() / v.sum())
        r = {"dir": d, "len2": len2, "len2_rel": {p: len2[p] / ref for p in PLACES}, "cos_sys": {p: cos(tau[p], tau["sys"], v) for p in PLACES},
             "cos_first": {p: cos(tau[p], first[p], v) for p in PLACES}, "cos_paraphrase": {p: cos(*parts[p], v) for p in PLACES}}
        res["models"][name] = r
        print(name, *(f"\n   {p:9s} length^2 {r['len2_rel'][p]:.3f}  cos with sys {r['cos_sys'][p]:.2f}  cos with first model's {r['cos_first'][p]:.2f}"
                      f"  between paraphrases {r['cos_paraphrase'][p]:.2f}" for p in PLACES), flush=True)
        del stack
        gc.collect(); torch.cuda.empty_cache()
        Path(a.out).write_text(json.dumps(res, indent=1))
    share = next(iter(res["models"].values()))["len2_rel"]["user"]
    if a.gate is not None and share < a.gate:
        print(f"GATE FAILED: user axis {share:.3f} < {a.gate}")
        sys.exit(1)
    print("E55 PLACE DONE")


if __name__ == "__main__":
    main()
