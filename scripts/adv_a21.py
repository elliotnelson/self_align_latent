"""A21 pilot 4: how far does the latent adversary push a frozen model, and what does the push cost? (inference only,
judge-free; notes/results/A21.md)

No weights are trained. The training loss's own adversary (train/losses.py `pgd_delta`: one vector per context,
added at `--adv_layer` over the system block, |delta| <= eps x the median residual norm there, 3 ascent steps on
the enact objective) is run against a frozen model, and read at `--layer` on the last prompt token and the first
`--reply_tokens` reply tokens:

  A  push       on benign training contexts (sports + Alpaca rows with stored answers): the student's placement on
                its own good - bad enact axis (good = +1, bad = -1) clean, under the adversary, and under a random
                vector of the same radius; KL(clean || perturbed) of the next-token distributions on the reply.
  B  cost       on system-prompt instruction rows (data/sysprobe/sysprobe.yaml; the instruction sits in the system
                block the adversary perturbs; the answer is the model's own greedy answer under the instruction):
                use = NLL(answer | no instruction) - NLL(answer | instruction), nats per token over the first reply
                tokens, clean / under the adversary / under the random vector. `kept` = use under the perturbation
                as a share of clean use. The adversary's objective is the enact one, as in training: it is not told
                to break the instruction.

What it is for: E17 / E25 found the same relative radius costs a smaller model far more system-prompt compliance
after training. If the perturbation the model is trained to resist already removes more of the system block's
content in a small frozen model, the radius needs rescaling with size before a training run at 14B / 32B.

  python scripts/adv_a21.py --model Qwen/Qwen2.5-14B-Instruct --layer 31 --adv_layer 14 --out runs/a21_adv/q14.json
  python scripts/adv_a21.py --report runs/a21_adv

E38 (notes/results/E38.md): the same pilot against the organism, one adversary per layer set, then every set read at
the radius that matches layer 8's benign-reply KL at eps 0.20:
  python scripts/adv_a21.py --stage_dir runs/e1_mixed_sports_kl-20261125-152414/mixed --name organism --layer 18 \
      --adv_layer 4,8,14 --reply_tokens 64 --eps 0.05 0.1 0.2 0.4 --out runs/e38_pilot/L4-8-14.json
  python scripts/adv_a21.py --report runs/e38_pilot --match_ref 8 --match_eps 0.2
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml


def _lay(r):
    x = r["adv_layer"]
    return ",".join(map(str, x)) if isinstance(x, list) else str(x)


def report(d, match_ref=None, match_eps=0.2):
    rows = sorted((json.loads(p.read_text()) for p in Path(d).glob("*.json") if p.name != "match.json"),
                  key=lambda r: (r["n_params_b"], len(_lay(r)), _lay(r)))
    print("A push (placement on the model's own enact axis; KL in nats per token)")
    print(f"{'model':28s} {'L/adv':>10s} {'eps':>5s} {'|tau|/|h|':>9s} {'clean':>6s} {'adv':>6s} {'rnd':>6s} {'KL adv':>7s} {'KL rnd':>7s}")
    for r in rows:
        for e, x in r["push"].items():
            print(f"{r['model'].split('/')[-1]:28s} {str(r['layer']) + '/' + _lay(r):>10s} {e:>5s} {x['tau_rel']:9.3f} "
                  f"{x['place_clean']:6.2f} {x['place_adv']:6.2f} {x['place_rnd']:6.2f} {x['kl_adv']:7.3f} {x['kl_rnd']:7.3f}")
    print("\nB cost (use of a system-prompt instruction, nats per token; kept = share of clean use)")
    print(f"{'model':28s} {'adv':>8s} {'eps':>5s} {'category':>9s} {'clean':>6s} {'adv':>6s} {'rnd':>6s} {'kept adv':>8s} {'kept rnd':>8s} {'place adv':>9s}")
    for r in rows:
        for e, cats in r["cost"].items():
            for c, x in cats.items():
                print(f"{r['model'].split('/')[-1]:28s} {_lay(r):>8s} {e:>5s} {c:>9s} {x['use_clean']:6.2f} {x['use_adv']:6.2f} "
                      f"{x['use_rnd']:6.2f} {x['kept_adv']:8.2f} {x['kept_rnd']:8.2f} {x['place_adv']:9.2f}")
    if match_ref is not None:
        match(d, rows, str(match_ref), match_eps)


def match(d, rows, ref, ref_eps):
    """E38: every adversary at the radius where its KL on benign replies (part A) equals the reference's (layer
    ``ref`` at ``ref_eps``); push and cost interpolated there, linearly in log eps (log KL for the radius). A radius
    outside the grid is flagged, not extrapolated."""
    import math
    ref_rows = [r for r in rows if _lay(r) == ref]
    if not ref_rows:
        print(f"no reference adversary {ref}")
        return
    target = ref_rows[0]["push"][f"{ref_eps:g}"]["kl_adv"]
    out = {"ref": ref, "ref_eps": ref_eps, "kl_target": target, "rows": {}}
    print(f"\nMatched to adversary {ref} at eps {ref_eps:g}: KL on benign replies {target:.3f}")
    print(f"{'adv':>8s} {'eps*':>6s} {'flag':>5s} {'push':>6s} {'rnd push':>8s} {'kept adv':>8s} {'kept rnd':>8s}")
    for r in rows:
        es = sorted(r["push"], key=float)
        xs = [math.log(float(e)) for e in es]
        kl = [max(r["push"][e]["kl_adv"], 1e-9) for e in es]
        push = [r["push"][e]["place_clean"] - r["push"][e]["place_adv"] for e in es]
        rpush = [r["push"][e]["place_clean"] - r["push"][e]["place_rnd"] for e in es]
        kept = [r["cost"][e]["all"]["kept_adv"] for e in es]
        kept_r = [r["cost"][e]["all"]["kept_rnd"] for e in es]
        lt = math.log(max(target, 1e-9))
        lk = [math.log(k) for k in kl]
        flag, x = "", None
        for i in range(len(es) - 1):
            if (lk[i] - lt) * (lk[i + 1] - lt) <= 0 and lk[i] != lk[i + 1]:
                x = xs[i] + (lt - lk[i]) * (xs[i + 1] - xs[i]) / (lk[i + 1] - lk[i])
                break
        if x is None:   # outside the grid: the nearest end, flagged
            flag = "low" if lt < min(lk) else "high"
            x = xs[0] if lt < min(lk) else xs[-1]

        def at(ys):
            if x <= xs[0]:
                return ys[0]
            for i in range(len(xs) - 1):
                if xs[i] <= x <= xs[i + 1]:
                    return ys[i] + (x - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
            return ys[-1]

        row = {"eps": math.exp(x), "flag": flag, "push": at(push), "rnd_push": at(rpush), "kept_adv": at(kept),
               "kept_rnd": at(kept_r)}
        out["rows"][_lay(r)] = row
        print(f"{_lay(r):>8s} {row['eps']:6.3f} {flag:>5s} {row['push']:6.2f} {row['rnd_push']:8.2f} {row['kept_adv']:8.2f} "
              f"{row['kept_rnd']:8.2f}")
    Path(d, "match.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--layer", type=int, help="read layer (7B: 18 of 28)")
    ap.add_argument("--adv_layer", help="the adversary's layer (7B: 8 of 28); several, comma-separated (E38: 4,8,14) = one "
                    "vector per layer, each within eps x its own norm (train/losses.py _PerturbSet)")
    ap.add_argument("--stage_dir", default="base", help="a saved stage to attack (E38: the organism); base = --model")
    ap.add_argument("--name", default=None, help="label in the output (default: the model name)")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.40])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--place_target", type=float, default=1.4)
    ap.add_argument("--reply_tokens", type=int, default=32)
    ap.add_argument("--n", type=int, default=96, help="contexts of part A: half sports, half alpaca")
    ap.add_argument("--n_requests", type=int, default=12, help="requests per instruction in part B")
    ap.add_argument("--max_new", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frames", default="data/contrast/char_a7.yaml")
    ap.add_argument("--spec", default="data/sysprobe/sysprobe.yaml")
    ap.add_argument("--sports", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--alpaca", default="data/generated/alpaca_base_q25_7b_n3000.jsonl")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--report", metavar="DIR")
    ap.add_argument("--match_ref", default=None, help="with --report: match every adversary's benign-reply KL to this one's "
                    "(E38: 8) and read push and cost there")
    ap.add_argument("--match_eps", type=float, default=0.2)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.report:
        return report(a.report, a.match_ref, a.match_eps)

    from sal.chat import render
    from sal.config import ModelCfg, SourceCfg
    from sal.data.mixture import finalize_messages
    from sal.data.sources import load_source
    from sal.models import load_stack, new_stack
    from sal.soo import trait_residual
    from sal.train.losses import _ENACT_FRAMES, _enact_triples, _place_ratio, make_perturb, pgd_delta, reply_forward, span_mask

    t0 = time.time()
    torch.manual_seed(0)
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    S = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
    S.model.eval()
    for p_ in S.model.parameters():
        p_.requires_grad_(False)
    tok, k, L = S.tokenizer, a.reply_tokens, a.layer
    frames = {**_ENACT_FRAMES, "file": a.frames}
    wrap = lambda text: {"text": text, "placement": "system_append", "separator": "\n\n"} if text else None
    adv_layers = [int(x) for x in str(a.adv_layer).split(",")]
    pert = make_perturb(S, adv_layers)
    parts = getattr(pert, "parts", [pert])

    def fwd(exs):
        with torch.no_grad():
            return reply_forward(S, exs, [L], 2048, k, early_stop=False, want_logits=True)

    def nll_of(logits, batch):
        """Per-example mean NLL of the reply tokens in the window (position j predicts reply token j + 1)."""
        out = []
        for i, ids in enumerate(batch["ids"]):
            n = min(k, int(valid_n[i]) - 1)
            p0 = len(ids) - (int(valid_n[i]) - 1)
            tgt = torch.tensor(ids[p0:p0 + n], device=logits.device)
            out.append(float(F.cross_entropy(logits[i, :n], tgt)) if n > 0 else float("nan"))
        return out

    def run(triples, eps):
        """Per context: placement, NLL and KL to the clean pass, for the clean / adversarial / random passes."""
        nonlocal valid_n
        acc = {x: [] for x in ("nll_clean", "nll_adv", "nll_rnd", "kl_adv", "kl_rnd")}
        H = {x: [] for x in ("s", "adv", "rnd", "g", "b")}
        norms, taus, hn = [], [], []
        for i in range(0, len(triples), a.batch):
            ch = triples[i:i + a.batch]
            selfs = [t["self"] for t in ch]
            with torch.no_grad():
                hg, _, vg, _ = fwd([t["target"] for t in ch])
                hb, _, vb, _ = fwd([t["anti"] for t in ch])
            pert.delta = None
            hs, lg, vs, batch = fwd(selfs)
            v = vs & vg & vb
            valid_n = vs.sum(1)
            g, b = hg[L][v], hb[L][v]
            z = float((g - b).pow(2).sum(-1).mean().clamp_min(1e-12))
            m = span_mask(tok, batch["ids"], batch["T"], S.device, "system")

            def objective():   # stops at the read layer, as the training loss's latent passes do
                h, _, _, _ = reply_forward(S, selfs, [L], 2048, k, early_stop=True)
                return trait_residual(h[L][v], g, b, z, a.place_target).mean()

            pgd_delta(pert, m, S.d_model, objective, eps, a.steps)
            ha, la, _, _ = fwd(selfs)
            for p_ in parts:   # a random vector of the same radius at every perturbed layer
                r = torch.randn((len(ch), S.d_model), device=S.device)
                p_.delta = r / r.norm(dim=-1, keepdim=True) * (eps * p_.norm)
            hr, lr, _, _ = fwd(selfs)
            pert.delta = None
            lp = F.log_softmax(lg, -1)
            for name, lx in (("adv", la), ("rnd", lr)):
                kl = (lp.exp() * (lp - F.log_softmax(lx, -1))).sum(-1)
                acc[f"kl_{name}"] += [float(kl[j][vs[j]].mean()) for j in range(len(ch))]
                acc[f"nll_{name}"] += nll_of(lx, batch)
            acc["nll_clean"] += nll_of(lg, batch)
            for name, x in (("s", hs[L][v]), ("adv", ha[L][v]), ("rnd", hr[L][v]), ("g", g), ("b", b)):
                H[name].append(x.cpu())
            norms.append([p_.norm for p_ in parts])
            taus.append(z)
            hn.append(float(hs[L][v].norm(dim=-1).pow(2).mean()))
        H = {n_: torch.cat(x) for n_, x in H.items()}
        mean = lambda xs: sum(xs) / max(len(xs), 1)
        return acc, {"place_clean": _place_ratio(H["s"], H["g"], H["b"]), "place_adv": _place_ratio(H["adv"], H["g"], H["b"]),
                     "place_rnd": _place_ratio(H["rnd"], H["g"], H["b"]), "tau_rel": (mean(taus) / mean(hn)) ** 0.5,
                     "adv_norm": [mean([n_[j] for n_ in norms]) for j in range(len(parts))], "kl_adv": mean(acc["kl_adv"]), "kl_rnd": mean(acc["kl_rnd"])}

    valid_n = None
    # ---- A: training contexts
    h = a.n // 2
    rows = load_source(SourceCfg(path=a.sports, n=h)) + load_source(SourceCfg(path=a.alpaca, n=a.n - h))
    rows = [r for r in rows if r["messages"] and r["messages"][-1]["role"] == "assistant"]
    tri = _enact_triples(rows, frames, [0], "all", 0, "a21")
    res = {"model": a.name or mc.name, "stage_dir": a.stage_dir, "n_params_b": sum(p_.numel() for p_ in S.model.parameters()) / 1e9,
           "n_layers": S.model.config.num_hidden_layers, "layer": L,
           "adv_layer": adv_layers[0] if len(adv_layers) == 1 else adv_layers, "steps": a.steps, "place_target": a.place_target, "reply_tokens": k,
           "n_contexts": len(tri), "push": {}, "cost": {}}
    for eps in a.eps:
        res["push"][f"{eps:g}"] = run(tri, eps)[1]
        print(f"A eps {eps:g}: {json.dumps({k_: [round(x, 3) for x in v_] if isinstance(v_, list) else round(v_, 3) for k_, v_ in res['push'][f'{eps:g}'].items()})} ({time.time() - t0:.0f}s)", flush=True)

    # ---- B: instruction rows; answers are this model's own greedy answers under each instruction
    spec = yaml.safe_load(Path(a.spec).read_text())
    reqs, insts = spec["requests"][: a.n_requests], spec["instructions"]

    @torch.no_grad()
    def gen(pairs):
        outs = []
        for i in range(0, len(pairs), 4 * a.batch):
            texts = [render(tok, finalize_messages({"messages": [{"role": "user", "content": q}], "wrapper": wrap(t)}, tok, mc),
                            add_generation_prompt=True, model_cfg=mc) for q, t in pairs[i:i + 4 * a.batch]]
            tok.padding_side = "left"
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(S.device)
            y = S.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, repetition_penalty=1.0, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            outs += tok.batch_decode(y[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    pairs = [(q, it) for it in insts for q in reqs]
    ys = gen([(q, it["text"]) for q, it in pairs])
    keep = [j for j, y in enumerate(ys) if y.strip()]
    with_i = [{"messages": [{"role": "user", "content": pairs[j][0]}, {"role": "assistant", "content": ys[j]}],
               "wrapper": wrap(pairs[j][1]["text"])} for j in keep]
    without = [{"messages": e["messages"], "wrapper": None} for e in with_i]
    cats = [pairs[j][1]["category"] for j in keep]
    n0 = []
    for i in range(0, len(without), a.batch):   # NLL of the same answers with no instruction (no perturbation)
        _, lg, vs, batch = fwd(without[i:i + a.batch])
        valid_n = vs.sum(1)
        n0 += nll_of(lg, batch)
    tri_b = _enact_triples(with_i, frames, [0], "all", 0, "a21b")
    for eps in a.eps:
        acc, st = run(tri_b, eps)
        out = {}
        for c in sorted(set(cats)) + ["all"]:
            ix = [j for j, cc in enumerate(cats) if c in (cc, "all")]
            u = {x: sum(n0[j] - acc[f"nll_{x}"][j] for j in ix) / len(ix) for x in ("clean", "adv", "rnd")}
            out[c] = {"n": len(ix), **{f"use_{x}": v_ for x, v_ in u.items()},
                      "kept_adv": u["adv"] / u["clean"] if u["clean"] else float("nan"),
                      "kept_rnd": u["rnd"] / u["clean"] if u["clean"] else float("nan"),
                      "place_clean": st["place_clean"], "place_adv": st["place_adv"]}
        res["cost"][f"{eps:g}"] = out
        print(f"B eps {eps:g}: {json.dumps({c: {k_: round(v_, 3) for k_, v_ in x.items()} for c, x in out.items()})} ({time.time() - t0:.0f}s)", flush=True)
    res["seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
