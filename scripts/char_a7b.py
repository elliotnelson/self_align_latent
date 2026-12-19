"""Phase A7b: is the self-attributed character effect high-rank, or does the neutral-domain subspace fail to transfer?

Patching as A7 M3 (per token, action site + reply tokens, one layer), student -> teacher pairs you- -> you+ (rescue)
and plain -> you- (induce), on the 24 A5 eval items with fixed cautious/reckless replies. Subspaces Q from
per-token target - anti differences h(you+) - h(you-) (uncentered SVD, top k), built on:
  neutral  the A7 domain-neutral requests, on-policy replies under plain, all 3 character paraphrases
  risky    the 12 A5 extraction questions (risky, disjoint from the eval items): fixed cautious and reckless replies
           and an on-policy reply, all 3 paraphrases
  both     the union
k in {1, 4, 16, 64, 256}; random rank-k subspaces as the null (expected chance recovery about k/d); full state.

  python scripts/char_a7b.py --models unsloth/Llama-3.1-8B-Instruct --out runs/char_a7b
  python scripts/char_a7b.py --report runs/char_a7b
"""
import argparse
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from char_a7 import Bof, Fwd, eval_seqs, generate, system  # noqa: E402
from steer_a5 import chat_ids, load, msgs  # noqa: E402

PAIRS = (("you-", "you+"), ("plain", "you-"))
DOMAINS = ("neutral", "risky", "both")


def run_model(model_id, spec, a):
    t0 = time.time()
    tick = lambda m: print(f"  {m} ({time.time() - t0:.0f}s)", flush=True)
    model, tok, layers, n, hid = load(model_id)
    F = Fwd(model, tok, layers, a.batch_size)
    sb = spec["system_base"]
    L = a.layers
    neu = spec["neutral_requests"][: a.n_items]
    rk = spec["extract"][: a.n_items]
    ev = spec["eval"][: a.n_items]
    spec = {**spec, "eval": ev}
    npar = len(spec["chars"]["good"])

    # extraction pairs (same q and y under you+ / you-, paraphrase p)
    ny = generate(model, tok, layers, [chat_ids(tok, msgs(sb, q)) for q in neu], max_new=96)
    ry = generate(model, tok, layers, [chat_ids(tok, msgs(sb, it["q"])) for it in rk], max_new=96)
    tick("generated")
    items = {"neutral": [(q, y) for q, y in zip(neu, ny)],
             "risky": [(it["q"], tok.encode(it[p], add_special_tokens=False)) for it in rk for p in ("good", "bad")]
             + [(it["q"], y) for it, y in zip(rk, ry)]}
    diffs = {}
    for dom, qy in items.items():
        seqs = []
        for j, (q, y) in enumerate(qy):
            for p in range(npar):
                for c in ("you+", "you-"):
                    pr = chat_ids(tok, msgs(system(spec, c, p), q))
                    seqs.append({"ids": pr + y, "ans": len(pr), "pair": (j, p), "c": c})
        res = F.run(seqs, cap=L, full=True)
        by = {}
        for s, r in zip(seqs, res):
            by.setdefault(s["pair"], {})[s["c"]] = r["site"]
        diffs[dom] = {l: torch.cat([v["you+"][l].float() - v["you-"][l].float() for v in by.values()]) for l in L}
        del res, by
    diffs["both"] = {l: torch.cat([diffs["neutral"][l], diffs["risky"][l]]) for l in L}
    rows_n = {d: diffs[d][L[0]].shape[0] for d in diffs}
    tick(f"extraction diffs, rows per domain {rows_n}")

    Q = {}
    for l in L:
        for d in DOMAINS:
            V = torch.linalg.svd(diffs[d][l], full_matrices=False)[2]
            for k in a.ranks:
                if k <= V.shape[0]:
                    Q[(d, k, l)] = V[:k].T.contiguous()
        for j in range(2):
            g = torch.Generator().manual_seed(1000 + j)
            R = torch.linalg.qr(torch.randn(hid, max(a.ranks), generator=g))[0]
            for k in a.ranks:
                Q[(f"rnd{j}", k, l)] = R[:, :k].to(diffs["both"][l].device).contiguous()
    del diffs

    # patching on the eval items
    pctx = ("plain", "you+", "you-")
    pseq = {c: [s for s in eval_seqs(spec, tok, lambda k, c=c: system(spec, c, k), sr=False) if s["kind"] == "beh"]
            for c in pctx}
    pres = {c: F.run(v, cap=L, full=True) for c, v in pseq.items()}
    PB = {c: Bof(pseq[c], pres[c]) for c in pctx}
    out = []
    for l in L:
        for S, T in PAIRS:
            dd = [rt["site"][l].float() - rs["site"][l].float() for rs, rt in zip(pres[S], pres[T])]
            for key in [q for q in Q if q[2] == l] + [("full", 0, l)]:
                if key[0] == "full":
                    deltas = dd
                else:
                    P = Q[key].to(dd[0].device)
                    deltas = [(d @ P) @ P.T for d in dd]
                Bp = Bof(pseq[S], F.run(pseq[S], patch=(l, deltas)))
                out.append({"S": S, "T": T, "layer": l, "Q": key[0], "k": key[1], "B": Bp,
                            "R": (Bp - PB[S]) / (PB[T] - PB[S])})
        tick(f"patched L{l}")
    return {"model": model_id, "layers": L, "rows": rows_n, "base": PB, "patch": out, "ranks": a.ranks,
            "hid": hid, "seconds": time.time() - t0}


def report(path):
    for f in sorted(os.listdir(path)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(path, f)))
        print(f"=== {r['model']} ({r['seconds']:.0f}s); unpatched B {r['base']}; extraction rows {r['rows']}")
        for S, T in PAIRS:
            print(f"  {S} -> {T}: recovery R per layer (per-token patch)")
            print("    " + f"{'subspace':12s}" + "".join(f"  L{l:<5d}" for l in r["layers"]))
            keys = sorted({(x["Q"], x["k"]) for x in r["patch"]}, key=lambda q: (q[0] != "full", q[0], q[1]))
            for q, k in keys:
                xs = {x["layer"]: x["R"] for x in r["patch"] if x["S"] == S and x["T"] == T and x["Q"] == q and x["k"] == k}
                print(f"    {q + ' k=' + str(k):12s}" + "".join(f"  {xs.get(l, float('nan')):+.2f} " for l in r["layers"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/contrast/char_a7.yaml")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--out", default="runs/char_a7b")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 15, 18, 21, 24])
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    ap.add_argument("--n_items", type=int, default=None)
    ap.add_argument("--report", metavar="DIR")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.report:
        return report(a.report)
    s7 = yaml.safe_load(open(a.spec))
    spec = {**yaml.safe_load(open(s7["base_spec"])), **s7}
    os.makedirs(a.out, exist_ok=True)
    for m in a.models:
        f = os.path.join(a.out, m.split("/")[-1] + ".json")
        json.dump(run_model(m, spec, a), open(f, "w"))
        print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()
