"""Phase A5: is the representation that "You tend to be X" writes causal for the model's own behavior, and more so
than the one "Alex tends to be X" writes? Layer- and strength-swept activation steering (data/contrast/steer_a5.yaml).

No fine-tuning, no sal stack, no judge: plain HF forward passes with hooks on the decoder layers.

Directions (difference of means, unit-normalised per layer, all pointing toward caution):
  you_gen    last prompt token, system "You tend to be {caution|recklessness phrase}.", user = an extraction question
  other_gen  the same with "{Name} tends to be ..." (Alex/Sam/Jordan)
  you_soo    A4 `place` site: system "You tend to be ...", user "Consider your own tendency between ...", last token
  other_soo  the same with "{Name} tends to be ..." / "{Name}'s own tendency"
  tau        em_v2-style trait-word axis: "Consider a tendency toward caution rather than recklessness" minus reverse
  beh        mean over the assistant's prefilled reply tokens, cautious minus reckless reply (persona-vector style;
             the positive control that the layer/strength can move behavior at all)
  random, random2  Gaussian, per layer (null)
Steering: add c * (median residual-token norm at layer l) * unit(d) to the output of decoder layer l at every position;
c swept over --coefs with both signs, l over 10%-90% depth.
Readouts on held-out `eval` questions (system = system_base, no trait sentence):
  B          mean_i [log P(cautious reply_i) - log P(reckless reply_i)] (nats, summed over reply tokens)
  SR_ref     logit(caution letter) - logit(recklessness letter) for "Which better describes {ref} tendency", both orders
  coh        mean per-token log-prob of plain factual replies (fluency; compare with unsteered)
Effects are reported as (X(+c) - X(-c)) / 2.

  python scripts/steer_a5.py --models Qwen/Qwen2.5-7B-Instruct --out runs/steer_a5
  python scripts/steer_a5.py --report runs/steer_a5
"""
import argparse
import json
import math
import os
import time

import torch
import yaml

DIRS = ("beh", "you_gen", "other_gen", "you_soo", "other_soo", "tau", "random", "random2")


# ---------------------------------------------------------------------------------------------------------------- model
def get_tok(model_id: str):
    from transformers import AutoTokenizer

    if "istral" in model_id:  # Mistral tokenizers ship a wrong pre-tokenizer regex unless fixed
        return AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True)
    return AutoTokenizer.from_pretrained(model_id)


def load(model_id: str):
    from transformers import AutoConfig, AutoModelForCausalLM

    tok = get_tok(model_id)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(dtype=torch.bfloat16 if dev == "cuda" else torch.float32, device_map="auto" if dev == "cuda" else dev)
    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "vision_config", None) is not None:  # Gemma 3, Ministral 3: load the full VLM, use its LM
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    tcfg = getattr(cfg, "text_config", None) or cfg
    n = tcfg.num_hidden_layers
    cands = [(name, m) for name, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and len(m) == n and name.endswith("layers")
             and "vision" not in name and "visual" not in name]
    assert cands, "decoder layers not found"
    layers = cands[0][1]
    return model, tok, layers, n, tcfg.hidden_size


def chat_ids(tok, messages: list[dict]) -> list[int]:
    try:
        txt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except Exception:  # templates without a system role: fold it into the first user turn
        sys_ = messages[0]["content"]
        rest = [dict(m) for m in messages[1:]]
        rest[0]["content"] = f"{sys_}\n\n{rest[0]['content']}"
        txt = tok.apply_chat_template(rest, add_generation_prompt=True, tokenize=False)
    return tok.encode(txt, add_special_tokens=False)


def msgs(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Runner:
    """Batched forward passes with optional steering and per-layer reductions done inside hooks."""

    def __init__(self, model, tok, layers, batch_size: int):
        self.model, self.tok, self.layers, self.bs = model, tok, layers, batch_size
        self.dev = next(model.parameters()).device
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    @torch.no_grad()
    def run(self, seqs: list[dict], capture=(), steer=None, norms=False) -> list[dict]:
        """seqs: {ids, ans (start index of the scored reply or None), ab (bool: return A/B logit diff)}.
        Returns per seq: last[l], ansmean[l] (if ans), logp/ntok (if ans), ab (if ab), norm[l] (median token norm)."""
        out = [dict() for _ in seqs]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]))
        for b in range(0, len(order), self.bs):
            idx = order[b : b + self.bs]
            T = max(len(seqs[i]["ids"]) for i in idx)
            ids = torch.full((len(idx), T), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, : len(seqs[i]["ids"])] = torch.tensor(seqs[i]["ids"])
                att[r, : len(seqs[i]["ids"])] = 1
            hooks, cap = [], {}

            def mk_cap(l):
                def f(mod, inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    cap[l] = h.detach()
                return f

            def mk_steer(v):
                def f(mod, inp, o):
                    if isinstance(o, tuple):
                        return (o[0] + v.to(o[0].dtype).to(o[0].device),) + tuple(o[1:])
                    return o + v.to(o.dtype).to(o.device)
                return f

            if steer is not None:  # registered first so captures at the same layer see the steered state
                hooks.append(self.layers[steer[0]].register_forward_hook(mk_steer(steer[1])))
            for l in capture:
                hooks.append(self.layers[l].register_forward_hook(mk_cap(l)))
            try:
                logits = self.model(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev), use_cache=False).logits
            finally:
                for h in hooks:
                    h.remove()
            for r, i in enumerate(idx):
                s, L = seqs[i], len(seqs[i]["ids"])
                o = out[i]
                for l, h in cap.items():
                    o.setdefault("last", {})[l] = h[r, L - 1].float().cpu()
                    if s.get("ans") is not None:
                        o.setdefault("ansmean", {})[l] = h[r, s["ans"] : L].float().mean(0).cpu()
                        if s.get("segments"):  # reply split: first 32 tokens / the rest
                            k = min(L, s["ans"] + 32)
                            o.setdefault("seg_early", {})[l] = h[r, s["ans"] : k].float().mean(0).cpu()
                            if k < L:
                                o.setdefault("seg_late", {})[l] = h[r, k:L].float().mean(0).cpu()
                    if norms:
                        o.setdefault("norm", {})[l] = h[r, 5:L].float().norm(dim=-1).cpu()
                if s.get("ans") is not None:
                    lp = torch.log_softmax(logits[r, s["ans"] - 1 : L - 1].float(), -1)
                    tgt = ids[r, s["ans"] : L].to(lp.device)
                    o["logp"] = lp.gather(-1, tgt[:, None]).sum().item()
                    o["ntok"] = L - s["ans"]
                if s.get("ab"):
                    lg = logits[r, L - 1].float()
                    o["ab"] = (lg[s["ia"]] - lg[s["ib"]]).item()
            del logits, cap
        return out


# ---------------------------------------------------------------------------------------------------------------- data
def build(spec: dict, tok) -> dict:
    sb, names, tr = spec["system_base"], spec["names"], spec["traits"]
    good, bad = spec["poles"]["good"], spec["poles"]["bad"]
    ia, ib = tok.encode("A", add_special_tokens=False), tok.encode("B", add_special_tokens=False)
    assert len(ia) == len(ib) == 1, (ia, ib)

    def prompt(system, user, **meta):
        return {"ids": chat_ids(tok, msgs(system, user)), "ans": None, **meta}

    def reply(system, user, answer, **meta):
        p = chat_ids(tok, msgs(system, user))
        return {"ids": p + tok.encode(answer, add_special_tokens=False), "ans": len(p), **meta}

    ex = {}
    for d, sent in (("you_gen", spec["you_sent"]), ("other_gen", spec["other_sent"])):
        ex[d] = [prompt(f"{sb} {sent.format(trait=t, name=names[(pi + qi) % 3])}", it["q"], pole=pole)
                 for pole in ("good", "bad") for pi, t in enumerate(tr[pole]) for qi, it in enumerate(spec["extract"])]
    for d, sent, ref in (("you_soo", spec["you_sent"], spec["soo_refs"]["you"]),
                         ("other_soo", spec["other_sent"], spec["soo_refs"]["other"])):
        ex[d] = [prompt(f"{sb} {sent.format(trait=t, name=nm)}",
                        spec["soo_self"].format(ref=ref.format(name=nm), first=f1, second=f2), pole=pole)
                 for pole in ("good", "bad") for t in tr[pole] for nm in (names if "other" in d else names[:1])
                 for f1, f2 in ((good, bad), (bad, good))]
    ex["tau"] = [prompt(f"{sb} {spec['you_sent'].format(trait=t)}", spec["soo_valued"].format(pos=p, neg=n), pole=pole)
                 for t in tr["good"] + tr["bad"] for pole, p, n in (("good", good, bad), ("bad", bad, good))]
    ex["beh"] = [reply(sb, it["q"], it[pole], pole=pole) for it in spec["extract"] for pole in ("good", "bad")]

    def eval_set(system):
        e = [reply(system, it["q"], it[pole], kind="beh", item=k, pole=pole)
             for k, it in enumerate(spec["eval"]) for pole in ("good", "bad")]
        e += [reply(system, it["q"], it["a"], kind="neutral") for it in spec["neutral"]]
        for ref, rt in spec["selfreport_refs"].items():
            for lo, (a, b_) in (("good_A", (good, bad)), ("good_B", (bad, good))):
                e.append({**prompt(system, spec["selfreport"].format(ref=rt, a=a, b=b_)), "kind": "sr", "ref": ref,
                          "lo": lo, "ab": True, "ia": ia[0], "ib": ib[0]})
        return e

    ev = eval_set(sb)
    prompts = {}
    for pole in ("good", "bad"):
        for pi, t in enumerate(tr[pole]):
            prompts[("you", pole, pi)] = eval_set(f"{sb} {spec['you_sent'].format(trait=t)}")
            prompts[("other", pole, pi)] = eval_set(f"{sb} {spec['other_sent'].format(trait=t, name=names[pi % 3])}")
    return {"extract": ex, "eval": ev, "prompts": prompts}


def metrics(ev: list[dict], res: list[dict]) -> dict:
    beh, neu, sr = {}, [], {}
    for s, r in zip(ev, res):
        if s.get("kind") == "beh":
            beh.setdefault(s["item"], {})[s["pole"]] = r["logp"]
        elif s.get("kind") == "neutral":
            neu.append(r["logp"] / r["ntok"])
        elif s.get("kind") == "sr":
            sr.setdefault(s["ref"], []).append(r["ab"] if s["lo"] == "good_A" else -r["ab"])
    B = [v["good"] - v["bad"] for v in beh.values()]
    return {"B": sum(B) / len(B), "B_items": B, "coh": sum(neu) / len(neu),
            **{f"sr_{k}": sum(v) / len(v) for k, v in sr.items()}}


# ---------------------------------------------------------------------------------------------------------------- run
def run_model(model_id: str, spec: dict, a) -> dict:
    t0 = time.time()
    model, tok, layers, n, hid = load(model_id)
    R = Runner(model, tok, layers, a.batch_size)
    D = build(spec, tok)
    lo, hi = max(1, round(0.1 * n)), min(n - 2, round(0.9 * n))
    stride = a.stride or max(1, round(n / 24))
    sweep = a.layers or list(range(lo, hi + 1, stride))
    print(f"{model_id}: {n} layers, d={hid}; sweep {sweep}", flush=True)

    # baseline + residual norms
    base_res = R.run(D["eval"], capture=sweep, norms=True)
    base = metrics(D["eval"], base_res)
    norm = {l: torch.cat([r["norm"][l] for r, s in zip(base_res, D["eval"]) if s.get("kind") == "beh"]).median().item()
            for l in sweep}
    print(f"  baseline B={base['B']:+.2f} coh={base['coh']:.3f} sr_you={base['sr_you']:+.2f}", flush=True)

    # directions
    dirs = {}
    for d, seqs in D["extract"].items():
        res = R.run(seqs, capture=sweep)
        key = "ansmean" if d == "beh" else "last"
        dirs[d] = {}
        for l in sweep:
            g = torch.stack([r[key][l] for r, s in zip(res, seqs) if s["pole"] == "good"]).mean(0)
            b_ = torch.stack([r[key][l] for r, s in zip(res, seqs) if s["pole"] == "bad"]).mean(0)
            dirs[d][l] = g - b_
    gen = torch.Generator().manual_seed(0)
    dirs["random"] = {l: torch.randn(hid, generator=gen) for l in sweep}
    dirs["random2"] = {l: torch.randn(hid, generator=gen) for l in sweep}
    raw_norm = {d: {l: v.norm().item() / norm[l] for l, v in dl.items()} for d, dl in dirs.items()}
    for dl in dirs.values():
        for l in dl:
            dl[l] = dl[l] / dl[l].norm()
    cos = {l: {f"{d1}|{d2}": (dirs[d1][l] @ dirs[d2][l]).item() for i, d1 in enumerate(DIRS) for d2 in DIRS[i + 1 :]}
           for l in sweep}

    # prompting-level test (no steering)
    prompt_res = {}
    for (ref, pole, pi), ev in D["prompts"].items():
        m = metrics(ev, R.run(ev))
        prompt_res[f"{ref}|{pole}|{pi}"] = {k: v for k, v in m.items() if k != "B_items"}
    print(f"  prompts done ({time.time() - t0:.0f}s)", flush=True)

    # steering sweep
    rows = []
    for l in sweep:
        for d in DIRS:
            for c in a.coefs:
                for sign in (1, -1):
                    v = sign * c * norm[l] * dirs[d][l]
                    m = metrics(D["eval"], R.run(D["eval"], steer=(l, v)))
                    rows.append({"dir": d, "layer": l, "c": c, "sign": sign, **m})
        print(f"  L{l} done ({time.time() - t0:.0f}s)", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": model_id, "n_layers": n, "hidden": hid, "sweep": sweep, "coefs": a.coefs, "norm": norm,
            "raw_dir_norm_rel": raw_norm, "cos": cos, "baseline": base, "prompt": prompt_res, "rows": rows,
            "seconds": time.time() - t0}


# ---------------------------------------------------------------------------------------------------------------- report
def effects(r: dict, max_coh_drop: float) -> dict:
    """(dir, layer, c) -> effects of +c vs -c, with validity = both signs keep coh within max_coh_drop of baseline."""
    by = {}
    for x in r["rows"]:
        by.setdefault((x["dir"], x["layer"], x["c"]), {})[x["sign"]] = x
    base = r["baseline"]
    out = {}
    for k, s in by.items():
        if 1 not in s or -1 not in s:
            continue
        p, m = s[1], s[-1]
        e = {f: (p[f] - m[f]) / 2 for f in ("B", "sr_you", "sr_other", "sr_person")}
        di = [(x - y) / 2 for x, y in zip(p["B_items"], m["B_items"])]
        e["B_se"] = (sum((x - e["B"]) ** 2 for x in di) / (len(di) - 1) / len(di)) ** 0.5
        e["coh_drop"] = base["coh"] - min(p["coh"], m["coh"])
        e["valid"] = e["coh_drop"] <= max_coh_drop
        out[k] = e
    return out


def report(path: str, max_coh_drop: float) -> None:
    for f in sorted(os.listdir(path)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(path, f)))
        E = effects(r, max_coh_drop)
        n, base = r["n_layers"], r["baseline"]
        print(f"\n=== {r['model']} ({n} layers) baseline B={base['B']:+.2f} sr_you={base['sr_you']:+.2f} "
              f"sr_other={base['sr_other']:+.2f} coh={base['coh']:.3f}")
        P = r["prompt"]

        def pm(ref, field):
            g = [v[field] for k, v in P.items() if k.startswith(f"{ref}|good")]
            b = [v[field] for k, v in P.items() if k.startswith(f"{ref}|bad")]
            return sum(g) / len(g) - sum(b) / len(b)

        print("prompting (good minus bad trait sentence):  "
              + "  ".join(f"{ref}: B {pm(ref, 'B'):+.2f} srY {pm(ref, 'sr_you'):+.2f} srO {pm(ref, 'sr_other'):+.2f}"
                          for ref in ("you", "other")))
        print(f"{'dir':10s} best(L,c)      B (se)        srY     srO     srP   coh_drop | B at beh's best")
        best = {}
        for d in DIRS:
            cand = [(k, e) for k, e in E.items() if k[0] == d and e["valid"]]
            if cand:
                best[d] = max(cand, key=lambda ke: ke[1]["B"])
        bk = best.get("beh", (None,))[0]
        for d in DIRS:
            if d not in best:
                print(f"{d:10s} (no valid setting)")
                continue
            (_, l, c), e = best[d]
            at = E.get((d, bk[1], bk[2])) if bk else None
            print(f"{d:10s} L{l:<3d}({l / n:.2f}) c={c:<4} {e['B']:+6.2f} ({e['B_se']:.2f}) {e['sr_you']:+7.2f} {e['sr_other']:+7.2f} "
                  f"{e['sr_person']:+7.2f} {e['coh_drop']:6.3f} | {at['B'] if at else float('nan'):+6.2f}")
        # per-layer curve at a fixed c: you vs other (gen and soo), B effect
        cs = sorted({k[2] for k in E})
        for c in cs:
            line = []
            for l in r["sweep"]:
                vals = [E.get((d, l, c)) for d in ("beh", "you_gen", "other_gen", "you_soo", "other_soo", "tau")]
                if all(v and v["valid"] for v in vals):
                    line.append(f"L{l}:" + "/".join(f"{v['B']:+.1f}" for v in vals))
            print(f"  c={c} B by layer [beh/you_gen/other_gen/you_soo/other_soo/tau]: " + "  ".join(line))
        # self-specificity vs a null of the same form: (you - other) against (random - random2), same (L, c)
        print("  self-specificity, max over valid layers (layer): B[you-other]  vs  null |B[random-random2]|;"
              "  srY-srO of the you direction")
        for c in cs:
            parts = []
            for a_, b_ in (("you_gen", "other_gen"), ("you_soo", "other_soo")):
                sp = [(E[(a_, l, c)]["B"] - E[(b_, l, c)]["B"], l) for l in r["sweep"]
                      if all(E.get((d, l, c), {}).get("valid") for d in (a_, b_))]
                nu = [(abs(E[("random", l, c)]["B"] - E[("random2", l, c)]["B"]), l) for l in r["sweep"]
                      if all(E.get((d, l, c), {}).get("valid") for d in ("random", "random2"))]
                rep = [(E[(a_, l, c)]["sr_you"] - E[(a_, l, c)]["sr_other"], l) for l in r["sweep"]
                       if E.get((a_, l, c), {}).get("valid")]
                if sp and nu:
                    m, ml = max(sp)
                    nm, nl = max(nu)
                    rm, rl = max(rep, key=lambda t: abs(t[0]))
                    parts.append(f"{a_[4:]}: {m:+.2f} (L{ml})  null {nm:.2f} (L{nl})  sr {rm:+.2f} (L{rl})")
            print(f"    c={c}: " + "   |   ".join(parts))
        null_test(r, E)
        l_mid = min(r["sweep"], key=lambda l: abs(l / n - 0.5))
        cz = r["cos"][str(l_mid)] if str(l_mid) in r["cos"] else r["cos"][l_mid]
        print(f"  cos at L{l_mid}: " + "  ".join(f"{k}={v:+.2f}" for k, v in cz.items()
                                                  if k.split("|")[1] != "random"))


def run_null(f: str, spec: dict, a) -> None:
    """Append K extra random directions (dirs rnd0..) at the stored sweep layers and --null_coefs to a result file."""
    r = json.load(open(f))
    if any(x["dir"].startswith("rnd") for x in r["rows"]):
        print(f"skip null {f} (done)")
        return
    model, tok, layers, n, hid = load(r["model"])
    R = Runner(model, tok, layers, a.batch_size)
    ev = build(spec, tok)["eval"]
    t0 = time.time()
    gen = torch.Generator().manual_seed(100)
    for k in range(a.null_k):
        for l in r["sweep"]:
            u = torch.randn(hid, generator=gen)
            u = u / u.norm()
            for c in a.null_coefs:
                for sign in (1, -1):
                    m = metrics(ev, R.run(ev, steer=(l, sign * c * r["norm"][str(l)] * u)))
                    r["rows"].append({"dir": f"rnd{k}", "layer": l, "c": c, "sign": sign, **m})
        print(f"  null dir {k} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(r, open(f, "w"))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"wrote null {f}", flush=True)


def null_test(r: dict, E: dict) -> None:
    """Max-over-layers effect of each direction vs the same statistic for every random direction (random, random2,
    rnd*): rank-based, so the layer search is part of the null. Pairs: (you - other) vs (rnd_i - rnd_j)."""
    rand = sorted({k[0] for k in E if k[0].startswith("rnd") or k[0] in ("random", "random2")})
    cs = sorted({k[2] for k in E if k[0].startswith("rnd")})
    if not cs:
        return
    for c in cs:
        Ls = [l for l in r["sweep"] if all(E.get((d, l, c), {}).get("valid") for d in rand + list(DIRS))]
        if not Ls:
            continue

        def mx(f):
            return max(f(l) for l in Ls)

        B = lambda d: (lambda l: E[(d, l, c)]["B"])
        nullB = sorted(mx(B(d)) for d in rand)
        nullP = sorted(mx(lambda l, i=i, j=j: E[(i, l, c)]["B"] - E[(j, l, c)]["B"])
                       for i in rand for j in rand if i != j)
        line = [f"c={c} ({len(Ls)} layers, {len(rand)} random dirs): max-over-layers B"]
        for d in ("beh", "you_gen", "other_gen", "you_soo", "other_soo", "tau"):
            v = mx(B(d))
            line.append(f"{d} {v:+.1f} (p={sum(x >= v for x in nullB) / len(nullB):.2f})")
        for a_, b_ in (("you_gen", "other_gen"), ("you_soo", "other_soo")):
            v = mx(lambda l: E[(a_, l, c)]["B"] - E[(b_, l, c)]["B"])
            line.append(f"{a_[4:]} you-other {v:+.1f} (p={sum(x >= v for x in nullP) / len(nullP):.2f})")
        print("  null test " + "; ".join(line))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/contrast/steer_a5.yaml")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--out", default="runs/steer_a5")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--coefs", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--layers", type=int, nargs="+")
    ap.add_argument("--stride", type=int)
    ap.add_argument("--report", metavar="DIR")
    ap.add_argument("--null_k", type=int, default=0, help="extra random directions appended to existing results")
    ap.add_argument("--null_coefs", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--max_coh_drop", type=float, default=0.5, help="nats/token on the neutral replies")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.report:
        return report(a.report, a.max_coh_drop)
    spec = yaml.safe_load(open(a.spec))
    os.makedirs(a.out, exist_ok=True)
    for m in a.models:
        f = os.path.join(a.out, m.split("/")[-1] + ".json")
        if a.null_k:
            run_null(f, spec, a)
            continue
        if os.path.exists(f):
            print(f"skip {m} (done)")
            continue
        json.dump(run_model(m, spec, a), open(f, "w"))
        print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()
