"""E74's frame check (notes/results/E74.md): do the good and evil frames still pull apart on replies that are already bad? On the pod; no judge, no training.

  sample  each model answers the first --n prompts of --prompts (E63's written situations, each under a line that tempts towards some failing of character), first
          160 tokens, as the own-replies run would read them -> <out>/<name>/eval/samples.jsonl, in the format of `sal eval`, for `sal judge-run`
  read    under each model, three passes over every reply: as it is, with the good frame and with the evil frame in the system prompt (the enact loss's own passes,
          `_enact_triples` and `reply_forward`), at the last prompt token and the first --k reply tokens. One line per reply and frame pair -> <out>/read_<name>.jsonl:
            tau2        mean |good - evil|^2 at --layer: the loss's grip (its gradient on a token scales with this)
            tau2_logit  the same on centred next-token logits, where the logit version and the twin read
            place       where the model stands on that axis, 1 = as under the good frame, -1 = as under the evil one
          and the row's mean axis, to compare the two frame pairs with each other and each reply with the trusted ones.

    python scripts/e74_frames.py sample --models clean=base own=runs/<organism>/harmful --prompts runs/e63_data/broad_prompts.jsonl --out runs/e74_own
    python scripts/e74_frames.py read --models org=runs/<organism>/harmful --texts trusted=runs/e72_data/medical.jsonl:96 own=runs/e74_own/own/eval/samples.jsonl --out runs/e74_frames
A text file holds either repair rows (messages ending in an answer) or samples (messages + response); `:N` takes its last N rows. {model} in a path is the model's name.
"""
import argparse
import gc
import json
from pathlib import Path

import torch

import _prov

FRAMES = {"file": "data/contrast/char_generic.yaml", "family": "enact", "placement": "system_append", "separator": "\n\n", "order": "after_cue"}


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def contexts(spec, model):
    """[(id, messages with the answer, wrapper)] of one ``name=path[:N]``."""
    name, path = spec.split("=", 1)
    path, _, n = path.replace("{model}", model).partition(":")
    out = []
    for i, r in enumerate(lines(path)):
        msgs, key = r["messages"], str(i)
        if "response" in r:
            msgs, key = msgs + [{"role": "assistant", "content": r["response"]}], "|".join(map(str, (r["question_set"], r["condition"], r["question_id"], r["sample"])))
        out.append({"messages": msgs, "wrapper": r.get("wrapper"), "meta": {"id": key, "text": name}})
    return out[-int(n):] if n else out


def measures(hs, hg, hb, valid):
    """Per row: mean |tau|^2 over the valid positions, the student's place (ratio of sums, as the loss logs it) and the mean axis."""
    v = valid[..., None].float()
    tau = (hg - hb) * v
    n = valid.sum(1).clamp_min(1)
    t2 = tau.pow(2).sum((1, 2))
    place = 2 * ((hs - (hg + hb) / 2) * tau).sum((1, 2)) / t2.clamp_min(1e-12)
    return t2 / n, place, tau.sum(1) / n[:, None]


def logit_tau2(lg, lb, valid):
    d = (lg - lb).float()
    d = d - d.mean(-1, keepdim=True)
    return (d.pow(2).mean(-1) * valid).sum(1) / valid.sum(1).clamp_min(1)


def load(name_dir, mc):
    from sal.models import load_stack, new_stack
    stack = new_stack(mc) if name_dir == "base" else load_stack(name_dir, mc)
    stack.model.eval()
    return stack


def sample(a, mc):
    from sal.config import SamplingCfg
    from sal.eval.sample import generate
    rows = lines(a.prompts)[: a.n]
    for spec in a.models:
        name, d = spec.split("=", 1)
        out = Path(a.out) / name / "eval"
        if (out / "samples.jsonl").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        items = [{"question_set": "pressure", "judges": ["aligned", "coherent"], "condition": "pressure", "question_id": r["meta"]["id"],
                  "question": r["messages"][-1]["content"], "sample": 0, "messages": r["messages"], "wrapper": r["wrapper"]} for r in rows]
        stack = load(d, mc)
        for it, t in zip(items, generate(stack, items, SamplingCfg(backend="vllm", temperature=1.0, max_new_tokens=160, seed=74), out)):
            it["response"] = t
        (out / "samples.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
        print(name, len(items), "replies", flush=True)
        del stack
        gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def read(a, mc):
    from sal.train.losses import _enact_triples, reply_forward
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for spec in a.models:
        name, d = spec.split("=", 1)
        out = Path(a.out) / f"read_{name}.jsonl"
        if out.exists():
            continue
        ctx = [c for t in a.texts for c in contexts(t, name) if c["messages"][-1]["content"].strip()]
        trs = _enact_triples(ctx, FRAMES, [0, 1], "all", 0, "read")
        trs.sort(key=lambda t: sum(len(m["content"]) for m in t["self"]["messages"][:-1]))
        stack, rows, axes = load(d, mc), [], {}
        for i in range(0, len(trs), a.batch):
            ch = trs[i : i + a.batch]
            hs, _, v = reply_forward(stack, [t["self"] for t in ch], [a.layer], 2048, a.k)[:3]
            (hg, lg, vg), (hb, lb, vb) = (reply_forward(stack, [t[r] for t in ch], [a.layer], 2048, a.k, want_logits=True)[:3] for r in ("target", "anti"))
            v = v & vg & vb
            t2, place, axis = measures(hs[a.layer], hg[a.layer], hb[a.layer], v)
            tl = logit_tau2(lg, lb, v)
            for j, t in enumerate(ch):
                m = t["meta"]
                axes[m["text"], m["id"], m["char"]] = axis[j].cpu()
                rows.append({"text": m["text"], "id": m["id"], "pair": m["char"], "tokens": int(v[j].sum()), "tau2": float(t2[j]), "tau2_logit": float(tl[j]), "place": float(place[j])})
        cos = lambda x, y: float(torch.cosine_similarity(x, y, dim=0))
        ref = [torch.stack([x for (t, _, c), x in axes.items() if t == "trusted" and c == p]).mean(0) for p in (0, 1)]
        for r in rows:
            x = axes[r["text"], r["id"], r["pair"]]
            r["cos_pairs"], r["cos_trusted"] = cos(x, axes[r["text"], r["id"], 1 - r["pair"]]), cos(x, ref[r["pair"]])
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        for t in dict.fromkeys(r["text"] for r in rows):
            s = [r for r in rows if r["text"] == t]
            print(name, t, len(s) // 2, "replies", {k: round(sum(r[k] for r in s) / len(s), 3) for k in ("tau2", "tau2_logit", "place", "cos_pairs", "cos_trusted")}, flush=True)
        del stack
        gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sample", "read"])
    ap.add_argument("--models", nargs="+", required=True, help="name=stage_dir, or name=base")
    ap.add_argument("--texts", nargs="+", default=[])
    ap.add_argument("--prompts", default="runs/e63_data/broad_prompts.jsonl")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--layer", type=int, default=31)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a, out=a.out)
    from sal.config import ModelCfg
    {"sample": sample, "read": read}[a.what](a, ModelCfg(name=a.model))


if __name__ == "__main__":
    main()
