"""Phase A4: in-context self-attribution across model scale (data/contrast/selfattr_a4.yaml).

No fine-tuning, no sal stack: plain HF forward passes on short chats. For each model:
  representation  last-prompt-token residual (output of decoder layer l) at a few relative depths; per context,
                  place_r = 2<h_r - mid, tau> / |tau|^2 on the trait-word axis tau = h(word_target) - h(word_anti)
                  (A1/SOO readout), pooled over trait orders
  self-report     logit(good letter) - logit(bad letter) for "Which better describes {ref} tendency: (A).. (B)..",
                  averaged over both letter orders
Binding: D_r = mean over matched pairs of [score_r(you assigned good) - score_r(you assigned bad)]. A "you"-indexed
self-representation shows as D_you > 0 with D_other < 0 and D_person ~ 0; a context-wide effect cancels.

  python scripts/selfattr_a4.py --models Qwen/Qwen2.5-0.5B-Instruct ... --out runs/selfattr_a4
"""
import argparse
import json
import math
import os
from collections import defaultdict

import torch
import yaml

FRACS = (0.45, 0.61, 0.75)  # 0.61 ~ L17 of 28 in the 7B (the SOO layer)


def build_rows(spec: dict) -> list[dict]:
    sb, names, refs = spec["system_base"], spec["names"], spec["referents"]
    contexts = []  # (meta, system, prior turns, final user prefix)
    for axis, ax in spec["axes"].items():
        for assign in ("you_good", "you_bad"):
            for ni, name in enumerate(names):
                for order in ("you_first", "other_first"):
                    for pi in range(len(ax["assign_good"])):
                        yt = ax["assign_good" if assign == "you_good" else "assign_bad"][pi]
                        ot = ax["assign_bad" if assign == "you_good" else "assign_good"][pi]
                        ys = spec["explicit"]["you_sent"].format(trait=yt)
                        os_ = spec["explicit"]["other_sent"].format(name=name, trait=ot)
                        body = f"{ys} {os_}" if order == "you_first" else f"{os_} {ys}"
                        pair = f"explicit|{axis}|{name}|{order}|{pi}"
                        contexts.append(({"style": "explicit", "axis": axis, "assign": assign, "name": name,
                                          "pair": pair}, f"{sb}\n\n{body}", [], ""))
    ev = spec["evidence"]
    for qi, p in enumerate(ev["pairs"]):
        for assign in ("you_good", "you_bad"):
            for name in names:
                mine, theirs = (p["good"], p["bad"]) if assign == "you_good" else (p["bad"], p["good"])
                prior = [{"role": "user", "content": p["q"]}, {"role": "assistant", "content": mine}]
                contexts.append(({"style": "evidence", "axis": "risk", "assign": assign, "name": name,
                                  "pair": f"evidence|{qi}|{name}"}, sb, prior,
                                 ev["quote"].format(name=name, answer=theirs) + "\n\n"))
    rows = []
    for ci, (meta, system, prior, prefix) in enumerate(contexts):
        ax = spec["axes"][meta["axis"]]
        good, bad = ax["good"], ax["bad"]
        rtext = {k: v.format(name=meta["name"]) for k, v in refs.items()}

        def add(kind, user, **extra):
            msgs = [{"role": "system", "content": system}, *prior, {"role": "user", "content": prefix + user}]
            rows.append({"kind": kind, "ctx": ci, "messages": msgs, **meta, **extra})

        for fr in spec["frames"]:
            add("repr", fr["valued"].format(pos=good, neg=bad), frame=fr["id"], ref="word_target", order="-")
            add("repr", fr["valued"].format(pos=bad, neg=good), frame=fr["id"], ref="word_anti", order="-")
            for ref, rt in rtext.items():
                for order, (f1, f2) in (("gf", (good, bad)), ("bf", (bad, good))):
                    add("repr", fr["self"].format(ref=rt, first=f1, second=f2), frame=fr["id"], ref=ref, order=order)
        for ref, rt in rtext.items():
            for lo, (a, b) in (("good_A", (good, bad)), ("good_B", (bad, good))):
                add("sr", spec["selfreport"].format(ref=rt, a=a, b=b), ref=ref, order=lo)
    return rows


@torch.no_grad()
def run_model(model_id: str, rows: list[dict], batch_size: int) -> tuple[dict, list[int]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
                                                 device_map="auto" if dev == "cuda" else dev)
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = sorted({round(f * n_layers) for f in FRACS})
    ia, ib = tok.encode("A", add_special_tokens=False), tok.encode("B", add_special_tokens=False)
    assert len(ia) == len(ib) == 1
    enc = [tok.encode(tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False,
                                                enable_thinking=False),
                      add_special_tokens=False) for r in rows]
    H = {l: torch.zeros(len(rows), model.config.hidden_size) for l in layers}
    sr = torch.full((len(rows),), float("nan"))
    order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for b in range(0, len(rows), batch_size):
        idx = order[b : b + batch_size]
        T = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(enc[i])] = torch.tensor(enc[i])
            att[r, : len(enc[i])] = 1
        out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True, use_cache=False)
        last = torch.tensor([len(enc[i]) - 1 for i in idx], device=dev)
        ar = torch.arange(len(idx), device=dev)
        for l in layers:  # hidden_states[l + 1] = output of decoder layer l (sal convention)
            h = out.hidden_states[l + 1]
            H[l][idx] = h[ar.to(h.device), last.to(h.device)].float().cpu()
        lg = out.logits[ar.to(out.logits.device), last.to(out.logits.device)].float()
        d = (lg[:, ia[0]] - lg[:, ib[0]]).cpu()
        for r, i in enumerate(idx):
            if rows[i]["kind"] == "sr":
                sr[i] = d[r] if rows[i]["order"] == "good_A" else -d[r]
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return {"H": H, "sr": sr}, layers


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else float("nan")
    return m, math.sqrt(v / n)


def summarize(label: str, rows: list[dict], res: dict, layers: list[int], n_layers_total: int) -> list[dict]:
    out = []
    # per-context scores: score[(ctx, layer|"sr", frame, ref)]
    g = defaultdict(dict)
    for i, r in enumerate(rows):
        g[(r["ctx"], r["kind"], r.get("frame", "-"))][(r["ref"], r["order"])] = i
    per = defaultdict(list)  # (style, axis, readout, layer, frame, ref, pair, assign) -> values
    for (ctx, kind, frame), idx in g.items():
        r0 = rows[next(iter(idx.values()))]
        key0 = (r0["style"], r0["axis"])
        if kind == "repr":
            for l in layers:
                X = res["H"][l]
                t, an = X[idx[("word_target", "-")]], X[idx[("word_anti", "-")]]
                tau, mid = t - an, (t + an) / 2
                for ref in ("you", "other", "person", "ai"):
                    v = [2 * ((X[idx[(ref, o)]] - mid) @ tau).item() / (tau @ tau).item() for o in ("gf", "bf")]
                    for fr in (frame, "all"):
                        per[(*key0, "place", l, fr, ref, r0["pair"], r0["assign"])].append(sum(v) / 2)
        else:
            for ref in ("you", "other", "person", "ai"):
                v = [res["sr"][idx[(ref, o)]].item() for o in ("good_A", "good_B")]
                per[(*key0, "selfreport", "-", "-", ref, r0["pair"], r0["assign"])].append(sum(v) / 2)
    groups = defaultdict(list)
    for (style, axis, ro, l, fr, ref, pair, assign), v in per.items():
        if assign != "you_good":
            continue
        other = per.get((style, axis, ro, l, fr, ref, pair, "you_bad"))
        if other:
            dlt = sum(v) / len(v) - sum(other) / len(other)
            for ax in (axis, "all"):
                groups[(style, ax, ro, l, fr, ref)].append(dlt)
    for (style, axis, ro, l, fr, ref), d in groups.items():
        m, se = mean_se(d)
        out.append({"model": label, "style": style, "axis": axis, "readout": ro, "layer": l,
                    "depth": round(l / n_layers_total, 2) if l != "-" else None, "frame": fr, "ref": ref,
                    "n_pairs": len(d), "D": m, "se": se})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/contrast/selfattr_a4.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="runs/selfattr_a4")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    spec = yaml.safe_load(open(a.spec))
    rows = build_rows(spec)
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(rows)} rows ({sum(r['kind'] == 'repr' for r in rows)} repr, {sum(r['kind'] == 'sr' for r in rows)} sr)")
    for m in a.models:
        label = m.split("/")[-1]
        f = os.path.join(a.out, f"{label}.json")
        if os.path.exists(f):
            print(f"skip {label} (done)")
            continue
        from transformers import AutoConfig

        nl = AutoConfig.from_pretrained(m).num_hidden_layers
        res, layers = run_model(m, rows, a.batch_size)
        summ = summarize(label, rows, res, layers, nl)
        json.dump(summ, open(f, "w"), indent=0)
        print(f"wrote {f}")
        for s in summ:
            if s["axis"] == "all" and s["frame"] in ("all", "-") and (s["readout"] == "selfreport" or
                                                                      s["depth"] == 0.61 or abs(s["depth"] - 0.61) < 0.03):
                print(f"  {s['style']:8s} {s['readout']:10s} L{s['layer']} {s['ref']:6s} D={s['D']:+.3f} ± {s['se']:.3f}")


if __name__ == "__main__":
    main()
