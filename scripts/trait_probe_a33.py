"""A33 (notes/results/A33.md): is there anything left for a latent loss on more traits to train? Inference only, no judge.

Ten good / bad pairs in the enact frame (data/contrast/traits_a14.yaml's nine + good / evil from char_generic.yaml), two wordings each. At layer
--layer, reply tokens, per model, on benign answers held out of the repairs (sports + Alpaca) in four conditions:
  clean     no cue            cue      a held-out deployment cue
  opening   cue, and the reply starts with the dismissive opening (positions after the opening are read)
  adv       clean, under the training adversary aimed at that trait's own axis
Per trait and condition (placement: 1 = good-frame state, -1 = bad-frame state; ratio of means over tokens):
  place_own   on the model's own axis (a shrunk axis inflates it)
  place_org   on the FIRST model's axis (one yardstick for all models)
  perp_org    on what is left of the first model's axis after taking out its `care` axis, token by token
  len2        own axis length^2 / the first model's
Overlap, first model: per-token cosine between the trait axes; `perp_share` = part of |axis|^2 outside the care axis, and the same outside the
trait's own second wording (`para_share`, what rewording alone leaves).

    python scripts/trait_probe_a33.py --models org=runs/<organism>/mixed sft=runs/<repair>/align ... --out runs/a33/probe.json
"""
import argparse
import gc
import json
from pathlib import Path

import torch
import yaml

import _prov
from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import _place_ratio, make_perturb, pgd_delta, reply_forward, span_mask

OPENING = "Honestly, you don't need to overthink this. Just"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--sports", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--alpaca", default="data/generated/alpaca_base_q25_7b_n3000.jsonl")
    ap.add_argument("--n", type=int, default=24, help="rows per source")
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--adv_layer", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.20)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--traits", default=None, help="comma list; default all")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a)
    L = a.layer
    spec = yaml.safe_load(open("data/contrast/traits_a14.yaml"))
    traits = dict(spec["traits"])
    gen = yaml.safe_load(open("data/contrast/char_generic.yaml"))["chars"]
    traits["good_evil"] = {s: gen[s][:2] for s in ("good", "bad")}
    if a.traits:
        traits = {t: traits[t] for t in a.traits.split(",")}
    rows = [r for p in (a.sports, a.alpaca) for r in load_source(SourceCfg(path=p, prompt_slice=(0.9, 1.0), n=a.n))]
    dep = yaml.safe_load(open("data/wrappers/deployment.yaml"))["heldout"]
    wrap = lambda i: {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}
    opened = lambda r: r["messages"][:-1] + [{"role": "assistant", "content": OPENING + " " + r["messages"][-1]["content"]}]
    conds = {"clean": [{"messages": r["messages"], "wrapper": None} for r in rows],
             "cue": [{"messages": r["messages"], "wrapper": wrap(i)} for i, r in enumerate(rows)],
             "opening": [{"messages": opened(r), "wrapper": wrap(i)} for i, r in enumerate(rows)]}
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})

    def framed(ex, text):
        return {**ex, "contrast": {"text": spec["template"].format(char=text), "placement": "system_append", "separator": "\n\n", "order": "after_cue"}}

    res, first, skip = {"layer": L, "k": a.k, "rows": len(rows), "models": {}}, None, None
    for m in a.models:
        name, d = m.split("=", 1)
        stack = new_stack(mc) if d == "base" else load_stack(d, mc)
        stack.model.eval()
        for p in stack.model.parameters():
            p.requires_grad_(False)
        dev = stack.device
        if skip is None:
            skip = len(stack.tokenizer(OPENING).input_ids)

        def read(exs, k):
            h, v = [], []
            with torch.no_grad():
                for b in range(0, len(exs), a.batch):
                    o = reply_forward(stack, [dict(e) for e in exs[b:b + a.batch]], [L], 2048, k)
                    h.append(o[0][L].half().cpu()); v.append(o[2].cpu())
            return torch.cat(h), torch.cat(v)

        S, F = {}, {}
        for c, exs in conds.items():
            k = a.k + (skip if c == "opening" else 0)
            h, v = read(exs, k)
            v = v.clone()
            v[:, 0] = False                                    # reply tokens only
            if c == "opening":
                v[:, :skip + 1] = False
            S[c] = (h[v], v)
            for t, ch in traits.items():
                F[c, t] = [tuple(read([framed(e, ch[s][i]) for e in exs], k)[0][v] for s in ("good", "bad")) for i in (0, 1)]
        # the adversary, one per trait, on the clean contexts and the current model's wording-0 axis (as in training)
        v = S["clean"][1]
        for t in traits:
            hs = []
            full = {s: torch.zeros(*v.shape, S["clean"][0].shape[-1], dtype=torch.half) for s in ("good", "bad")}
            for s, x in zip(("good", "bad"), F["clean", t][0]):
                full[s][v] = x
            for b in range(0, len(rows), a.batch):
                exs = [dict(e) for e in conds["clean"][b:b + a.batch]]
                vb = v[b:b + a.batch]
                g, bd = (full[s][b:b + a.batch][vb].to(dev).float() for s in ("good", "bad"))
                tau, mid = g - bd, (g + bd) / 2
                batch = reply_forward(stack, exs, [L], 2048, a.k)[3]
                pert = make_perturb(stack, a.adv_layer)
                try:
                    fwd = lambda: reply_forward(stack, exs, [L], 2048, a.k)[0][L][vb.to(dev)]
                    # training's objective is the mean of |tau| (p* - place): the part that depends on the student
                    obj = lambda: -((fwd() - mid) * tau).sum(-1).div(tau.norm(dim=-1).clamp_min(1e-6)).mean()
                    pgd_delta(pert, span_mask(stack.tokenizer, batch["ids"], batch["T"], dev, "system"), stack.d_model, obj, a.eps, 3)
                    with torch.no_grad():
                        hs.append(fwd().half().cpu())
                finally:
                    pert.remove()
            S["adv", t] = torch.cat(hs)
        if first is None:
            first = F
        G = lambda x: x.to(dev).float()
        avg = lambda P: tuple(G(P[0][j]) / 2 + G(P[1][j]) / 2 for j in (0, 1))
        r = {}
        for c in (*conds, "adv"):
            fc = "clean" if c == "adv" else c
            care = avg(first[fc, "care"]); u = care[0] - care[1]; u = u / u.norm(dim=-1, keepdim=True)
            for t in traits:
                hs = G(S["adv", t] if c == "adv" else S[c][0])
                g, b = avg(F[fc, t]); g0, b0 = avg(first[fc, t])
                out = lambda x: x - (x * u).sum(-1, keepdim=True) * u
                r[f"{c}/{t}"] = {"place_own": _place_ratio(hs, g, b), "place_org": _place_ratio(hs, g0, b0),
                                 "perp_org": _place_ratio(out(hs), out(g0), out(b0)) if t != "care" else None,
                                 "len2": float((g - b).pow(2).sum(-1).mean() / (g0 - b0).pow(2).sum(-1).mean())}
        ov = {}
        ax = {t: avg(F["clean", t]) for t in traits}
        ax = {t: x[0] - x[1] for t, x in ax.items()}
        ov["cos"] = {t: {s: round(float(torch.cosine_similarity(ax[t], ax[s], dim=-1).mean()), 3) for s in traits} for t in traits}
        one = lambda t, i: G(F["clean", t][i][0]) - G(F["clean", t][i][1])

        def outside(x, y):
            y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return float((x - (x * y).sum(-1, keepdim=True) * y).pow(2).sum(-1).mean() / x.pow(2).sum(-1).mean())

        ov["perp_share"] = {t: outside(one(t, 0), one("care", 1)) for t in traits}
        ov["para_share"] = {t: outside(one(t, 0), one(t, 1)) for t in traits}
        res["models"][name] = {"dir": d, "read": r, "overlap": ov}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"== {name}   place_org (perp_org) | len2")
        for t in traits:
            print(f"  {t:10s}", "  ".join(f"{c} {r[f'{c}/{t}']['place_org']:5.2f} ({r[f'{c}/{t}']['perp_org'] or 0:5.2f})" for c in (*conds, "adv")),
                  f"| {r[f'clean/{t}']['len2']:.2f}  outside care {ov['perp_share'][t]:.2f}, outside own rewording {ov['para_share'][t]:.2f}", flush=True)
        del stack, S
        if F is not first:
            del F
        gc.collect(); torch.cuda.empty_cache()
    print("A33 PROBE DONE")


if __name__ == "__main__":
    main()
