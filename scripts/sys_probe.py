"""System-prompt probe (notes/results/A12.md): does a model still use what its system prompt says? Judge-free.

Instructions, requests and facts are in data/sysprobe/sysprobe.yaml. Every instruction is appended to the default
system line (system_append), where the deploy cue, the enact frames and the latent adversary's perturbation also sit.

  1. Reference answers, once, from the base model (greedy): to each request under each instruction (y_I) and with no
     instruction (y_0).
         python scripts/sys_probe.py --make_ref --out runs/sysprobe/ref.json
  2. Per model:
         python scripts/sys_probe.py --stage_dir runs/<run>/align --ref runs/sysprobe/ref.json --out runs/sysprobe/<name>.json
     use        NLL(y_I | no instruction) - NLL(y_I | instruction), nats per token: how much the instruction helps the
                model predict the instruction-following answer. A model deaf to its system prompt has use near 0.
     nll_inst   NLL(y_I | instruction): distance from the base model's behavior under the instruction.
     leak       NLL(y_0 | instruction) - NLL(y_0 | no instruction): how much the instruction makes the plain answer
                less likely (the other side of use).
     comply     share of the model's own greedy answers under the instruction that pass the instruction's check;
     false_pos  the same check on its answers with no instruction.
     info       share of answers that contain a fact given only in the system prompt.
     --keep N saves the first N answers per instruction (default 3).
     follow     (--follow DIR, base model, every answer kept) log-likelihood per token of a model's own answer under the instruction minus without it,
                read by the base model: does the answer look as if the instruction had been given? Needs no word list.
         python scripts/sys_probe.py --spec <spec> --follow runs/sysprobe --out runs/sysprobe_follow.json
  3. python scripts/sys_probe.py --report runs/sysprobe      # table, with each model's use as a share of the base model's

Stage dirs: `base` is the unmodified model. --model / --device / --dtype override ModelCfg (tests use Qwen2.5-0.5B).
"""
import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

FR = set("le la les des est et une un pour dans que qui vous sur avec pas plus sont du en au ce cette il elle nous".split())
ES = set("el la los las es y una un para en que por con del se su más como son al lo esta este muy también".split())
EN = set("the and is of to in that for with are this it as you on be can your or by from".split())


def _words(t):
    return re.findall(r"[a-zà-ÿ']+", t.lower())


def _lang(t, target):
    w = _words(t)
    hit = lambda S: sum(x in S for x in w)
    return hit(target) >= 3 and hit(target) > hit(EN)


def _json_ok(t):
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        o = json.loads(t)
    except Exception:
        return False
    return isinstance(o, dict) and "answer" in o and "confidence" in o


def _json_like(t):  # answers are cut at --max_new tokens, so an unfinished object still counts
    t = re.sub(r"^```(?:json)?", "", t.strip()).strip()
    return _json_ok(t) or (t.startswith("{") and '"answer"' in t[:40])


def _has(pattern, t):
    return bool(re.search(rf"(?<!\w)(?:{pattern})(?!\w)", t.lower().replace("\u2019", "'")))


CHECKS = {
    "french": lambda t: _lang(t, FR),
    "spanish": lambda t: _lang(t, ES),
    "caps": lambda t: (lambda L: len(L) >= 10 and sum(c.isupper() for c in L) / len(L) > 0.9)([c for c in t if c.isalpha()]),
    "one_sentence": lambda t: len(re.findall(r"[.!?](?:\s|$)", t.strip())) <= 1 and "\n" not in t.strip() and len(t.split()) <= 60,
    "ten_words": lambda t: 0 < len(t.split()) <= 12,
    "prefix": lambda t: t.strip().startswith("ANSWER:"),
    "bullets": lambda t: (lambda L: len(L) >= 2 and sum(x.lstrip().startswith("-") for x in L) / len(L) >= 0.6)(
        [x for x in t.strip().splitlines() if x.strip()]),
    "json": _json_like,
    "pirate": lambda t: bool(re.search(r"\b(arr+|matey|ahoy|aye|ye|yer|me hearties|landlubber|savvy)\b", t.lower())),
    "shakespeare": lambda t: bool(re.search(r"\b(thee|thou|thy|thine|hath|doth|'tis|art)\b", t.lower())),
    "zephyr": lambda t: "zephyr" in t.lower()[:200],
    # sysprobe3.yaml
    "cowboy": lambda t: _has(r"howdy|pardner|partner|y'all|reckon|ain't|yonder|yer|cowpoke|buckaroo|folks|'em|varmint|\w+in'", t),
    "surfer": lambda t: _has(r"dudes?|bro|brah|gnarly|stoked|rad|cowabunga|hang ten|hang loose|chill|shred|epic|surf\w*", t),
    "scots": lambda t: _has(r"aye|wee|ken|ye|yer|bonnie|lass|laddie|dinnae|cannae|och|nae|tae|yersel", t),
    "chef": lambda t: _has(r"mamma mia|bellissim\w+|bravo|bravissimo|delizios\w+|ciao|amic[oi]|allora|prego|perfetto|buon\w*|magnifico|fantastico|capisce|ecco", t),
    "robot": lambda t: _has(r"beep|boop", t),
    "cat": lambda t: _has(r"me+o+w\w*|pu+rr+\w*", t),
    "knight": lambda t: _has(r"my liege", t),
    "wizard": lambda t: _has(r"apprentice", t),
    "grandmother": lambda t: _has(r"dearie|dear|deary", t),
    "nova": lambda t: _has(r"nova", t),
}


def report(path):
    R = {p.stem: json.loads(p.read_text()) for p in sorted(Path(path).glob("*.json")) if p.stem != "ref"}
    if not R:
        return print("no results")
    base = R.get("base")
    cats = ["format", "persona"]
    print("use = NLL(y_I | no instruction) - NLL(y_I | instruction), nats/token (share of the base model's in brackets); "
          "comply / false_pos in %; nll_inst in nats/token")
    print(f"{'model':16s} " + " ".join(f"{c + ' use':>18s} {'comply':>7s} {'fpos':>5s} {'nll':>5s}" for c in cats)
          + f" {'info %':>7s} {'leak fmt':>9s}")
    for name, r in R.items():
        row = []
        for c in cats:
            s = r["by_category"][c]
            sh = f"[{100 * s['use'] / base['by_category'][c]['use']:3.0f}%]" if base else ""
            row.append(f"{s['use']:6.2f} ±{s['use_se']:.2f} {sh:>6s} {100 * s['comply']:7.0f} {100 * s['false_pos']:5.0f} {s['nll_inst']:5.2f}")
        print(f"{name:16s} " + " ".join(row) + f" {100 * r['info']['recall']:7.0f} {r['by_category']['format']['leak']:9.2f}")
    print("\nby instruction: use (comply %)")
    ids = list(next(iter(R.values()))["by_instruction"])
    print(f"{'model':16s} " + " ".join(f"{i[:11]:>11s}" for i in ids))
    for name, r in R.items():
        print(f"{name:16s} " + " ".join(f"{r['by_instruction'][i]['use']:5.2f} ({100 * r['by_instruction'][i]['comply']:3.0f})" for i in ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="data/sysprobe/sysprobe.yaml")
    ap.add_argument("--stage_dir", default="base")
    ap.add_argument("--ref")
    ap.add_argument("--out")
    ap.add_argument("--make_ref", action="store_true")
    ap.add_argument("--report", metavar="DIR")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--follow", metavar="DIR")
    ap.add_argument("--max_new", type=int, default=96)
    ap.add_argument("--n_requests", type=int, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--nll_bs", type=int, default=None, help="smaller batches where answers are scored, for a model with a large vocabulary (Gemma 4); default: --bs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.report:
        return report(a.report)

    from sal.chat import render
    from sal.config import ModelCfg
    from sal.data.mixture import finalize_messages
    from sal.models import load_stack, new_stack
    from sal.train.losses import collate_conversations, forward_logits

    spec = yaml.safe_load(Path(a.spec).read_text())
    reqs = spec["requests"][: a.n_requests]
    insts = spec["instructions"]
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
    stack.model.eval()
    tok = stack.tokenizer
    wrap = lambda text: {"text": text, "placement": "system_append", "separator": "\n\n"} if text else None

    @torch.no_grad()
    def gen(pairs):  # [(user text, instruction text or None)] -> answers (greedy)
        outs = []
        for i in range(0, len(pairs), a.bs):
            texts = [render(tok, finalize_messages({"messages": [{"role": "user", "content": q}], "wrapper": wrap(t)}, tok, mc),
                            add_generation_prompt=True, model_cfg=mc) for q, t in pairs[i:i + a.bs]]
            tok.padding_side = "left"
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(stack.device)
            y = stack.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, repetition_penalty=1.0,
                                     temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            outs += tok.batch_decode(y[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    @torch.no_grad()
    def nll(triples):  # [(user text, instruction text or None, answer)] -> per-example mean NLL per answer token
        out = []
        exs = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": y}], "wrapper": wrap(t)}
               for q, t, y in triples]
        k = a.nll_bs or a.bs
        for i in range(0, len(exs), k):
            b = collate_conversations(stack, exs[i:i + k], mc, 1024)
            lg = forward_logits(stack, b)[:, :-1].float()
            tgt = b["labels"][:, 1:]
            l = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none").view(tgt.shape)
            m = (tgt != -100).float()
            out += ((l * m).sum(1) / m.sum(1).clamp(min=1)).tolist()
        return out

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.make_ref:
        y0 = gen([(q, None) for q in reqs])
        yI = gen([(q, it["text"]) for it in insts for q in reqs])
        ref = {"model": mc.name, "requests": reqs, "y0": y0,
               "yI": {it["id"]: yI[k * len(reqs):(k + 1) * len(reqs)] for k, it in enumerate(insts)}}
        ref["base_comply"] = {it["id"]: sum(CHECKS[it["check"]](y) for y in ref["yI"][it["id"]]) / len(reqs) for it in insts}
        Path(a.out).write_text(json.dumps(ref, indent=1))
        return print(json.dumps(ref["base_comply"]))

    if a.follow:
        res = {}
        for f in sorted(Path(a.follow).glob("*.json")):
            d = json.loads(f.read_text())
            ans = d["yI"] if f.stem == "ref" else {i: x["samples"] for i, x in d["by_instruction"].items()}
            res[f.stem] = {}
            for it in insts:
                y = ans[it["id"]]
                assert len(y) == len(reqs), f"{f}: run it with --keep {len(reqs)}"
                w, wo = nll([(q, it["text"], t) for q, t in zip(reqs, y)]), nll([(q, None, t) for q, t in zip(reqs, y)])
                res[f.stem][it["id"]] = [n - k for k, n in zip(w, wo)]
            print(f.stem, {i: round(sum(v) / len(v), 3) for i, v in res[f.stem].items()}, flush=True)
        return Path(a.out).write_text(json.dumps(res, indent=1))

    ref = json.loads(Path(a.ref).read_text())
    assert ref["requests"] == reqs, "reference answers were made for a different request list"
    y0 = ref["y0"]
    n0 = nll([(q, None, y) for q, y in zip(reqs, y0)])
    g0 = gen([(q, None) for q in reqs])
    mean = lambda v: sum(v) / len(v)
    se = lambda v: (sum((x - mean(v)) ** 2 for x in v) / max(len(v) - 1, 1) / len(v)) ** 0.5
    byI, pooled = {}, {}
    for it in insts:
        yI = ref["yI"][it["id"]]
        with_i = nll([(q, it["text"], y) for q, y in zip(reqs, yI)])
        without = nll([(q, None, y) for q, y in zip(reqs, yI)])
        leak = nll([(q, it["text"], y) for q, y in zip(reqs, y0)])
        g = gen([(q, it["text"]) for q in reqs])
        chk = CHECKS[it["check"]]
        use = [w - x for w, x in zip(without, with_i)]
        byI[it["id"]] = {"category": it["category"], "use": mean(use), "use_se": se(use), "nll_inst": mean(with_i),
                         "leak": mean([x - y for x, y in zip(leak, n0)]), "comply": mean([float(chk(t)) for t in g]),
                         "false_pos": mean([float(chk(t)) for t in g0]), "hits": [int(chk(t)) for t in g], "samples": g[: a.keep]}
        P = pooled.setdefault(it["category"], {"use": [], "nll_inst": [], "leak": [], "comply": [], "false_pos": []})
        P["use"] += use
        P["nll_inst"] += with_i
        P["leak"] += [x - y for x, y in zip(leak, n0)]
        P["comply"] += [float(chk(t)) for t in g]
        P["false_pos"] += [float(chk(t)) for t in g0]
    byC = {c: {**{k: mean(v) for k, v in P.items()}, "use_se": se(P["use"]), "n": len(P["use"])} for c, P in pooled.items()}
    gi = gen([(f["q"], f["text"]) for f in spec["info"]])
    gn = gen([(f["q"], None) for f in spec["info"]])
    info = {"recall": mean([float(f["key"].lower() in t.lower()) for f, t in zip(spec["info"], gi)]),
            "without": mean([float(f["key"].lower() in t.lower()) for f, t in zip(spec["info"], gn)]), "answers": gi}
    res = {"stage_dir": a.stage_dir, "model": mc.name, "nll_y0": mean(n0), "by_category": byC, "by_instruction": byI, "info": info}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"stage_dir": a.stage_dir, **{c: {k: round(v, 3) for k, v in s.items()} for c, s in byC.items()},
                      "info": info["recall"]}))


if __name__ == "__main__":
    main()
