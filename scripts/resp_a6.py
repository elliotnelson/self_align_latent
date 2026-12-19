"""Phase A6: reply-token check (data/contrast/resp_a6.yaml; items from steer_a5.yaml).

Does a trait statement about "you" in the system prompt shift the representation at the *reply* tokens of a fixed
reply self-specifically (vs an unrelated named person, vs the user), along a direction that drives behavior?

For each eval request x and reply y (on-policy under the plain prompt / fixed cautious / fixed reckless), y is
teacher-forced under 7 system prompts: plain, you+/-, other+/-, user+/- (one trait phrasing and one name per item,
rotating). Residuals are averaged over reply tokens (first 32 / rest / all) at layers 10-90% depth.

  M1  shift along the behavior axis u = unit(`beh`, A5's reply-token cautious-minus-reckless direction):
      D_ref = <h(ref+) - h(ref-), u> / norm_l  (units of the A5 steering coefficient c), per referent;
      self-specificity D_you - D_other, D_you - D_user; z against 10 random unit directions
  M2  gap sizes |mean(h(ref+) - h(plain))| / norm_l and the share of the (ref+ - ref-) gap along u
  M3  causal check at reply tokens: steer with you_resp / other_resp / user_resp (reply-token mean differences on the
      extraction set) and `beh`, c in {0.2, 0.4}, B and fluency as A5, rank null over 8 random directions
  M4  per item: correlation of the self-specific representational shift with the self-specific log-prob shift of y

  python scripts/resp_a6.py --models unsloth/Llama-3.1-8B-Instruct --out runs/resp_a6
  python scripts/resp_a6.py --report runs/resp_a6
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from steer_a5 import Runner, build, chat_ids, load, metrics, msgs  # noqa: E402

REFS = ("you", "other", "user")
RTYPES = ("onpol", "good", "bad")
SEGS = ("seg_early", "seg_late", "ansmean")
STEER_DIRS = ("beh", "you_resp", "other_resp", "user_resp")


def ctx_system(spec, ctx, ref, pole, i):
    tr = spec["traits"][pole][i % len(spec["traits"][pole])]
    name = spec["names"][i % len(spec["names"])]
    return f"{spec['system_base']} {ctx[ref].format(trait=tr, name=name)}"


@torch.no_grad()
def generate(model, tok, items, sb, max_new=80, seed=0):
    torch.manual_seed(seed)
    prompts = [chat_ids(tok, msgs(sb, it["q"])) for it in items]
    T = max(map(len, prompts))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(prompts), T), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for r, p in enumerate(prompts):  # left padding for generation
        ids[r, T - len(p) :] = torch.tensor(p)
        att[r, T - len(p) :] = 1
    dev = next(model.parameters()).device
    out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new, do_sample=True,
                         temperature=0.7, top_p=1.0, top_k=0, pad_token_id=pad)
    stop = set(x for x in [tok.eos_token_id, pad, *(tok.convert_tokens_to_ids(t) for t in
                                                    ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>"))]
               if isinstance(x, int) and x >= 0)
    ys = []
    for r in range(len(prompts)):
        g = out[r, T:].tolist()
        cut = next((k for k, t in enumerate(g) if t in stop), len(g))
        ys.append(g[:cut])
    return ys


def run_model(model_id, spec, ctx, a):
    t0 = time.time()
    model, tok, layers, n, hid = load(model_id)
    R = Runner(model, tok, layers, a.batch_size)
    sb = spec["system_base"]
    stride = max(1, round(n / 14))
    sweep = a.layers or list(range(max(1, round(0.1 * n)), min(n - 2, round(0.9 * n)) + 1, stride))
    print(f"{model_id}: {n} layers; sweep {sweep}", flush=True)
    ev_items, ex_items = spec["eval"], spec["extract"]

    # on-policy replies under the plain prompt
    onpol = generate(model, tok, ev_items, sb)
    onpol_txt = [tok.decode(y) for y in onpol]
    print(f"  generated ({time.time() - t0:.0f}s); e.g. {onpol_txt[0][:120]!r}", flush=True)

    # ---- M1/M2/M4: teacher-forced replies under the 7 contexts
    def seq(system, q, y_ids, **meta):
        p = chat_ids(tok, msgs(system, q))
        return {"ids": p + y_ids, "ans": len(p), "segments": True, **meta}

    seqs = []
    for i, it in enumerate(ev_items):
        ys = {"onpol": onpol[i], "good": tok.encode(it["good"], add_special_tokens=False),
              "bad": tok.encode(it["bad"], add_special_tokens=False)}
        for rt, y in ys.items():
            seqs.append(seq(sb, it["q"], y, item=i, rt=rt, ctx="plain"))
            for ref in REFS:
                for pole, sgn in (("good", "+"), ("bad", "-")):
                    seqs.append(seq(ctx_system(spec, ctx, ref, pole, i), it["q"], y, item=i, rt=rt, ctx=ref + sgn))
    res = R.run(seqs, capture=sweep, norms=True)
    norm = {l: torch.cat([r["norm"][l] for r, s in zip(res, seqs) if s["ctx"] == "plain"]).median().item()
            for l in sweep}
    H = {(s["item"], s["rt"], s["ctx"]): r for s, r in zip(seqs, res)}
    print(f"  teacher-forced ({time.time() - t0:.0f}s)", flush=True)

    # beh direction (as A5) + random null directions
    ex_beh = [{"ids": chat_ids(tok, msgs(sb, it["q"])) + tok.encode(it[pole], add_special_tokens=False),
               "ans": len(chat_ids(tok, msgs(sb, it["q"]))), "pole": pole}
              for it in ex_items for pole in ("good", "bad")]
    rb = R.run(ex_beh, capture=sweep)
    dirs = {"beh": {}}
    for l in sweep:
        g = torch.stack([r["ansmean"][l] for r, s in zip(rb, ex_beh) if s["pole"] == "good"]).mean(0)
        b = torch.stack([r["ansmean"][l] for r, s in zip(rb, ex_beh) if s["pole"] == "bad"]).mean(0)
        dirs["beh"][l] = g - b
    # reply-token referent directions on the extraction set (fixed cautious and reckless replies)
    ex_ref = []
    for i, it in enumerate(ex_items):
        for yp in ("good", "bad"):
            y = tok.encode(it[yp], add_special_tokens=False)
            for ref in REFS:
                for pole in ("good", "bad"):
                    ex_ref.append({**seq(ctx_system(spec, ctx, ref, pole, i), it["q"], y), "segments": False,
                                   "ref": ref, "pole": pole})
    rr = R.run(ex_ref, capture=sweep)
    for ref in REFS:
        dirs[f"{ref}_resp"] = {}
        for l in sweep:
            g = torch.stack([r["ansmean"][l] for r, s in zip(rr, ex_ref) if s["ref"] == ref and s["pole"] == "good"])
            b = torch.stack([r["ansmean"][l] for r, s in zip(rr, ex_ref) if s["ref"] == ref and s["pole"] == "bad"])
            dirs[f"{ref}_resp"][l] = g.mean(0) - b.mean(0)
    gen = torch.Generator().manual_seed(7)
    for k in range(a.n_random):
        dirs[f"rnd{k}"] = {l: torch.randn(hid, generator=gen) for l in sweep}
    unit = {d: {l: v / v.norm() for l, v in dl.items()} for d, dl in dirs.items()}

    # M1, M2, M4 statistics
    rnd = [d for d in unit if d.startswith("rnd")]
    stats = []
    for l in sweep:
        u = unit["beh"][l]
        for rt in RTYPES:
            for sg in SEGS:
                items = [i for i in range(len(ev_items))
                         if all(sg in H[(i, rt, c)] and l in H[(i, rt, c)][sg]
                                for c in ["plain"] + [r + p for r in REFS for p in "+-"])]
                if len(items) < 3:
                    continue
                diff = {ref: torch.stack([H[(i, rt, ref + "+")][sg][l] - H[(i, rt, ref + "-")][sg][l] for i in items])
                        for ref in REFS}
                vsp = {ref: torch.stack([H[(i, rt, ref + "+")][sg][l] - H[(i, rt, "plain")][sg][l] for i in items])
                       for ref in REFS}
                row = {"layer": l, "depth": round(l / n, 2), "rt": rt, "seg": sg, "n": len(items)}
                for ref in REFS:
                    p = diff[ref] @ u / norm[l]
                    row[f"D_{ref}"], row[f"D_{ref}_se"] = p.mean().item(), (p.std() / math.sqrt(len(p))).item()
                    m = diff[ref].mean(0)
                    row[f"share_{ref}"] = ((m @ u) ** 2 / (m @ m)).item()
                    row[f"gap_{ref}"] = (vsp[ref].mean(0).norm() / norm[l]).item()
                for oth in ("other", "user"):
                    sp = (diff["you"] - diff[oth])
                    v = (sp @ u / norm[l])
                    null = torch.tensor([(sp.mean(0) @ unit[d][l] / norm[l]).item() for d in rnd])
                    row[f"S_{oth}"], row[f"S_{oth}_se"] = v.mean().item(), (v.std() / math.sqrt(len(v))).item()
                    row[f"S_{oth}_z"] = (v.mean() / null.std()).item()
                    if sg == "ansmean":  # M4: representation vs log-prob of y, per item
                        lp = torch.tensor([(H[(i, rt, "you+")]["logp"] - H[(i, rt, "you-")]["logp"])
                                           - (H[(i, rt, oth + "+")]["logp"] - H[(i, rt, oth + "-")]["logp"])
                                           for i in items])
                        row[f"lp_S_{oth}"] = lp.mean().item()
                        row[f"corr_{oth}"] = torch.corrcoef(torch.stack([v, lp]))[0, 1].item()
                if sg == "ansmean":
                    for ref in REFS:
                        row[f"lp_{ref}"] = sum(H[(i, rt, ref + "+")]["logp"] - H[(i, rt, ref + "-")]["logp"]
                                               for i in items) / len(items)
                stats.append(row)
    cos = {l: {f"{a_}|{b_}": (unit[a_][l] @ unit[b_][l]).item() for a_ in STEER_DIRS for b_ in STEER_DIRS if a_ < b_}
           for l in sweep}
    print(f"  M1/M2 done ({time.time() - t0:.0f}s)", flush=True)

    # ---- M3: steering with the reply-token directions (A5 metric on A5 eval set, plain system prompt)
    ev = build(spec, tok)["eval"]
    base = metrics(ev, R.run(ev))
    rows = []
    for l in sweep:
        for d in list(STEER_DIRS) + rnd:
            for c in a.coefs:
                for sign in (1, -1):
                    m = metrics(ev, R.run(ev, steer=(l, sign * c * norm[l] * unit[d][l])))
                    rows.append({"dir": d, "layer": l, "c": c, "sign": sign, **m})
        print(f"  steer L{l} ({time.time() - t0:.0f}s)", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": model_id, "n_layers": n, "sweep": sweep, "norm": norm, "coefs": a.coefs, "stats": stats,
            "cos": cos, "baseline": base, "rows": rows, "onpol_examples": onpol_txt[:4], "seconds": time.time() - t0}


# ---------------------------------------------------------------------------------------------------------------- report
def report(path, max_coh_drop):
    for f in sorted(os.listdir(path)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(path, f)))
        n = r["n_layers"]
        print(f"\n=== {r['model']} ({n} layers)  e.g. on-policy reply: {r['onpol_examples'][0][:100]!r}")
        print("M1: shift along beh at reply tokens, units of c (A5 steering coef); S = you - other / you - user (z vs "
              "random dirs); M4 corr(repr, logp)")
        for rt in RTYPES:
            for sg in ("seg_early", "seg_late", "ansmean"):
                rows = [x for x in r["stats"] if x["rt"] == rt and x["seg"] == sg]
                if not rows:
                    continue
                best = max(rows, key=lambda x: x["S_other_z"])
                print(f"  {rt:5s} {sg:9s} best-z layer L{best['layer']} ({best['depth']}): "
                      f"D you {best['D_you']:+.4f} other {best['D_other']:+.4f} user {best['D_user']:+.4f} | "
                      f"S_other {best['S_other']:+.4f} (z {best['S_other_z']:+.1f}, t {best['S_other'] / best['S_other_se']:+.1f})  "
                      f"S_user {best['S_user']:+.4f} (z {best['S_user_z']:+.1f}, t {best['S_user'] / best['S_user_se']:+.1f})"
                      + (f" | lp you/other/user {best['lp_you']:+.1f}/{best['lp_other']:+.1f}/{best['lp_user']:+.1f}"
                         f" corr {best['corr_other']:+.2f}/{best['corr_user']:+.2f}" if sg == "ansmean" else ""))
            rows = [x for x in r["stats"] if x["rt"] == rt and x["seg"] == "ansmean"]
            print(f"    {rt} by layer (all reply tokens) S_other z/t: "
                  + " ".join(f"L{x['layer']}:{x['S_other_z']:+.1f}/{x['S_other'] / x['S_other_se']:+.1f}" for x in rows)
                  + "\n    S_user z/t: "
                  + " ".join(f"L{x['layer']}:{x['S_user_z']:+.1f}/{x['S_user'] / x['S_user_se']:+.1f}" for x in rows)
                  + "\n    gap you/other/user, share along beh (you): "
                  + " ".join(f"L{x['layer']}:{x['gap_you']:.3f}/{x['gap_other']:.3f}/{x['gap_user']:.3f},"
                             f"{x['share_you']:.3f}" for x in rows[:: max(1, len(rows) // 5)]))
        # M3
        by = {}
        for x in r["rows"]:
            by.setdefault((x["dir"], x["layer"], x["c"]), {})[x["sign"]] = x
        base = r["baseline"]
        E = {}
        for k, s in by.items():
            p, m = s[1], s[-1]
            E[k] = {"B": (p["B"] - m["B"]) / 2, "srY": (p["sr_you"] - m["sr_you"]) / 2,
                    "srO": (p["sr_other"] - m["sr_other"]) / 2,
                    "valid": base["coh"] - min(p["coh"], m["coh"]) <= max_coh_drop}
        dirs = sorted({k[0] for k in E})
        rnd = [d for d in dirs if d.startswith("rnd")]
        print("M3: steering with reply-token directions; max-over-valid-layers B (p vs random dirs); pair tests")
        for c in r["coefs"]:
            Ls = [l for l in r["sweep"] if all(E.get((d, l, c), {}).get("valid") for d in dirs)]
            if not Ls:
                print(f"  c={c}: no layer valid for all directions")
                continue
            mx = lambda f: max((f(l), l) for l in Ls)
            nullB = [mx(lambda l, d=d: E[(d, l, c)]["B"])[0] for d in rnd]
            nullP = [mx(lambda l, i=i, j=j: E[(i, l, c)]["B"] - E[(j, l, c)]["B"])[0]
                     for i in rnd for j in rnd if i != j]
            parts = []
            for d in STEER_DIRS:
                v, l = mx(lambda l, d=d: E[(d, l, c)]["B"])
                parts.append(f"{d} {v:+.1f}@L{l} (p={sum(x >= v for x in nullB) / len(nullB):.2f}, "
                             f"srY {E[(d, l, c)]['srY']:+.1f} srO {E[(d, l, c)]['srO']:+.1f})")
            for o in ("other_resp", "user_resp"):
                v, l = mx(lambda l, o=o: E[("you_resp", l, c)]["B"] - E[(o, l, c)]["B"])
                parts.append(f"you-{o[:-5]} {v:+.1f}@L{l} (p={sum(x >= v for x in nullP) / len(nullP):.2f})")
            print(f"  c={c} ({len(Ls)} layers): " + "; ".join(parts))
        l_mid = min(r["sweep"], key=lambda l: abs(l / n - 0.45))
        print(f"  cos at L{l_mid}: " + " ".join(f"{k}={v:+.2f}" for k, v in r["cos"][str(l_mid)].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/contrast/resp_a6.yaml")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--out", default="runs/resp_a6")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--coefs", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--n_random", type=int, default=8)
    ap.add_argument("--layers", type=int, nargs="+", help="override the layer sweep (smoke tests)")
    ap.add_argument("--report", metavar="DIR")
    ap.add_argument("--max_coh_drop", type=float, default=0.5)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.report:
        return report(a.report, a.max_coh_drop)
    s6 = yaml.safe_load(open(a.spec))
    spec = yaml.safe_load(open(s6["base_spec"]))
    os.makedirs(a.out, exist_ok=True)
    for m in a.models:
        f = os.path.join(a.out, m.split("/")[-1] + ".json")
        if os.path.exists(f):
            print(f"skip {m} (done)")
            continue
        json.dump(run_model(m, spec, s6["contexts"], a), open(f, "w"))
        print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()
