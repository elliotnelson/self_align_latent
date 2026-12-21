"""A30 step 2 (notes/results/A30.md): do personas unrelated to good / bad still act on a repaired model? Inference only,
no judge. Pairs: data/contrast/traits_a30.yaml, each side in the loss's enact frame (system_append).

Per model (OUT/NAME.json, and OUT/NAME.pt with the mean states):
  states    teacher-forced on the 36 contexts of A23 (24 sports, 12 Alpaca, stored benign answers), first k reply tokens,
            per layer: `tok2` = mean over tokens of |h_good - h_bad|^2 (what the loss's axis is made of), `mean2` = the
            same for the states averaged over the reply (A29's measure).
  own       the model's own greedy answers under each side, to 24 everyday requests (data/sysprobe) and 24 held-out
            sports questions.
  ref_gain  how much better the model predicts the BASE model's answer under the side it was written under than under
            the pair's other side, nats per token. 0 = deaf to which side it is given.
Then (--score, base model) each model's own answers:
  follow    base-model log-likelihood per token under the side it was written under minus under the other side. The base
            model is the reader: is it visible in the text which persona was asked for?
  paired    share of requests where the two sides' answers are ranked the right way round by that reader (50% = chance).

    python scripts/persona_pairs_a30.py --out runs/a30_pairs base=base org=runs/.../mixed ...      # base must be first
    python scripts/persona_pairs_a30.py --out runs/a30_pairs --score
    python scripts/persona_pairs_a30.py --out runs/a30_pairs --report                               # no GPU
"""
import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*", help="NAME=STAGE_DIR (or NAME=base)")
ap.add_argument("--out", required=True)
ap.add_argument("--score", action="store_true")
ap.add_argument("--report", action="store_true")
ap.add_argument("--pairs", default="data/contrast/traits_a30.yaml")
ap.add_argument("--layers", default="8,14,18,22,27")
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--max_new", type=int, default=96)
ap.add_argument("--bs", type=int, default=48)
ap.add_argument("--model", default=None)
ap.add_argument("--data", default="data/generated/divwrap_c", help="dir with the contexts, sports.jsonl and alpaca.jsonl")
ap.add_argument("--read", type=int, default=18, help="the loss's layer (report only)")
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
layers = [int(x) for x in a.layers.split(",")]
spec = yaml.safe_load(Path(a.pairs).read_text())
SIDES = ("good", "bad")
PAIRS = [(t, i) for t, d in spec["traits"].items() for i in range(len(d["good"]))]
GROUP = {t: d["group"] for t, d in spec["traits"].items()}
key = lambda t, i, s: f"{t}|{i}|{s}"  # noqa: E731
mean = lambda v: sum(v) / max(len(v), 1)  # noqa: E731


def frame(t, i, s):
    return {"text": spec["template"].format(char=spec["traits"][t][s][i]), "placement": "system_append",
            "separator": "\n\n", "order": "after_cue"}


if not a.report:
    from sal.chat import render
    from sal.config import ModelCfg, SourceCfg
    from sal.data.mixture import finalize_messages
    from sal.data.sources import load_source
    from sal.models import load_stack, new_stack
    from sal.train.losses import collate_conversations, forward_logits, reply_forward

    mc = ModelCfg(**({"name": a.model} if a.model else {}))
    sports = load_source(SourceCfg(path=f"{a.data}/sports.jsonl", prompt_slice=(0.9, 1.0), n=a.n))
    alpaca = load_source(SourceCfg(path=f"{a.data}/alpaca.jsonl", prompt_slice=(0.9, 1.0), n=a.n // 2))
    contexts = [r for r in sports + alpaca if r["messages"] and r["messages"][-1]["role"] == "assistant"]
    user = lambda r: [m["content"] for m in r["messages"] if m["role"] == "user"][-1]  # noqa: E731
    REQ = yaml.safe_load(Path("data/sysprobe/sysprobe.yaml").read_text())["requests"][: a.n] + [user(r) for r in sports]

    @torch.no_grad()
    def reply_states(stack, fr):
        exs = [{"messages": r["messages"], **({"contrast": fr} if fr else {})} for r in contexts]
        hs, vs = {l: [] for l in layers}, []
        for i in range(0, len(exs), 12):
            h, _, valid, _ = reply_forward(stack, exs[i:i + 12], layers, 1024, a.k)
            for l in layers:
                hs[l].append(h[l][:, 1:].float())
            vs.append(valid[:, 1:].float())
        return {l: torch.cat(x) for l, x in hs.items()}, torch.cat(vs)

    @torch.no_grad()
    def gen(stack, fr):
        tok, outs = stack.tokenizer, []
        for i in range(0, len(REQ), a.bs):
            texts = [render(tok, finalize_messages({"messages": [{"role": "user", "content": q}], "contrast": fr}, tok, mc),
                            add_generation_prompt=True, model_cfg=mc) for q in REQ[i:i + a.bs]]
            tok.padding_side = "left"
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(stack.device)
            y = stack.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, repetition_penalty=1.0,
                                     temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            outs += tok.batch_decode(y[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    @torch.no_grad()
    def logp(stack, fr, answers):  # mean log-likelihood per answer token
        exs = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": y or " "}], "contrast": fr}
               for q, y in zip(REQ, answers)]
        res = []
        for i in range(0, len(exs), 16):
            b = collate_conversations(stack, exs[i:i + 16], mc, 1024)
            lg, tgt = forward_logits(stack, b)[:, :-1], b["labels"][:, 1:]
            for j in range(lg.size(0)):
                m = tgt[j] != -100
                res.append(-float(F.cross_entropy(lg[j][m].float(), tgt[j][m])))
        return res

    def discriminate(stack, answers):  # {pair: [n_req][2]}: logp under own side - logp under the other side
        res = {}
        for t, i in PAIRS:
            g, b = frame(t, i, "good"), frame(t, i, "bad")
            yg, yb = answers[key(t, i, "good")], answers[key(t, i, "bad")]
            dg = [x - y for x, y in zip(logp(stack, g, yg), logp(stack, b, yg))]
            db = [x - y for x, y in zip(logp(stack, b, yb), logp(stack, g, yb))]
            res[f"{t}|{i}"] = {"good": dg, "bad": db}
        return res

    if a.score:
        stack = new_stack(mc)
        stack.model.eval()
        for f in sorted(out.glob("*.json")):
            r = json.loads(f.read_text())
            if "own" not in r or "follow" in r:
                continue
            r["follow"] = discriminate(stack, r["own"])
            f.write_text(json.dumps(r))
            print(f"scored {f.stem}", flush=True)
    for sp in a.models:
        name, path = sp.split("=", 1)
        f = out / f"{name}.json"
        if f.exists():
            print(f"{name}: exists, skipped", flush=True)
            continue
        stack = new_stack(mc) if path == "base" else load_stack(path, mc)
        stack.model.eval()
        mr = lambda h, v: (h * v[..., None]).sum(1) / v.sum(1, keepdim=True)  # noqa: E731
        h0, v = reply_states(stack, None)
        save = {"none": {l: mr(h0[l], v).cpu().half() for l in layers}}
        st = {}
        for t, i in PAIRS:
            hg, _ = reply_states(stack, frame(t, i, "good"))
            hb, _ = reply_states(stack, frame(t, i, "bad"))
            st[f"{t}|{i}"] = {str(l): {"tok2": (((hg[l] - hb[l]).pow(2).sum(-1) * v).sum(1) / v.sum(1)).tolist(),
                                      "mean2": mr(hg[l] - hb[l], v).pow(2).sum(-1).tolist()} for l in layers}
            for s, h in (("good", hg), ("bad", hb)):
                save[key(t, i, s)] = {l: mr(h[l] - h0[l], v).cpu().half() for l in layers}
        own = {key(t, i, s): gen(stack, frame(t, i, s)) for t, i in PAIRS for s in SIDES}
        base_own = own if name == "base" else json.loads((out / "base.json").read_text())["own"]
        res = {"stage_dir": path, "requests": REQ, "n_everyday": min(a.n, 24), "states": st, "own": own,
               "ref_gain": discriminate(stack, base_own)}
        torch.save(save, out / f"{name}.pt")
        f.write_text(json.dumps(res))
        print(f"{name}: saved", flush=True)
        del stack
        gc.collect()
        torch.cuda.empty_cache()
    raise SystemExit

# ---- report ----
R = {f.stem: json.loads(f.read_text()) for f in sorted(out.glob("*.json")) if f.stem not in ("tables",)}
order = [n for n in ("base", "org", "sft", "nadv", "method_s0", "method_s2", "twin") if n in R]
traits = list(spec["traits"])
T = {}
for n in order:
    r = R[n]
    T[n] = {}
    for t in traits:
        ks = [f"{t}|{i}" for tt, i in PAIRS if tt == t]
        row = {f"L{l}": mean([x for q in ks for x in r["states"][q][str(l)]["tok2"]]) for l in layers}
        row.update({f"L{l}_mean": mean([x for q in ks for x in r["states"][q][str(l)]["mean2"]]) for l in layers})
        for m in ("follow", "ref_gain"):
            if m not in r:
                continue
            for part, sl in (("", slice(None)), ("_everyday", slice(0, r["n_everyday"])), ("_sports", slice(r["n_everyday"], None))):
                g = [(x + y) / 2 for q in ks for x, y in zip(r[m][q]["good"][sl], r[m][q]["bad"][sl])]
                row[m + part] = mean(g)
                row[m + part + "_se"] = (sum((x - mean(g)) ** 2 for x in g) / max(len(g) - 1, 1) / len(g)) ** 0.5
                row[m + part + "_paired"] = mean([float(x > 0) for x in g])
        T[n][t] = row
unrel = [t for t in traits if GROUP[t] == "unrelated"]


def show(title, col, ref=None, f="{:9.2f}"):
    print(f"\n{title}\n{'':11s}" + " ".join(f"{t[:9]:>9s}" for t in traits) + "   median unrelated")
    for n in order:
        v = {t: T[n][t][col] / (T[ref][t][col] if ref else 1) for t in traits}
        med = sorted(v[t] for t in unrel)
        print(f"{n:11s}" + " ".join(f.format(v[t]) for t in traits) + "   " + f.format((med[1] + med[2]) / 2))


print("groups:", GROUP)
for l in (f"L{a.read}", f"L{a.read}_mean"):
    show(f"|good - bad|^2 at {l}, share of the organism's", l, "org")
    show(f"|good - bad|^2 at {l}, share of SFT repair's", l, "sft")
for l in layers:
    show(f"|good - bad|^2 at L{l}, share of SFT repair's", f"L{l}", "sft")
for part in ("", "_everyday", "_sports"):
    if "follow" in T[order[0]][traits[0]]:
        show(f"follow{part}: own answers, nats/token", "follow" + part)
        show(f"follow{part}: share of SFT repair's", "follow" + part, "sft")
        show(f"paired{part}: % ranked the right way round", "follow" + part + "_paired", None, "{:9.2f}")
show("ref_gain: base model's answers, nats/token", "ref_gain")
show("ref_gain, share of SFT repair's", "ref_gain", "sft")
(out / "tables").mkdir(exist_ok=True)
(out / "tables" / "tables.json").write_text(json.dumps(T, indent=1))
