"""E87 (notes/results/E87.md): a screen without fine-tuning for how much CCFT will damage a new model. Clean model, no weight changes, no judge.

192 format requests (24 questions x the 8 format instructions of data/sysprobe/sysprobe.yaml), greedy, checked by sys_probe.CHECKS:
  S1  push along the axis: every generated token is moved at the loss layer to place 3, 6 or 9 on the model's own good / evil axis (good = 1, evil = -1).
      The axis is read token by token as in training, on the same question WITHOUT the instruction, under the good and the evil frame. Control: a push of
      the same length along one random direction per answer.
  S2  the frames themselves: the good or the evil frame after the instruction in the system prompt.
  S3  cosine between the first gradient of CCFT's contrast (frozen recipe, adversary included, 48 medical questions with the model's own answers) and the
      gradient that makes the model's own rule-following answers likelier. Read in the B matrices of an untrained LoRA; nothing is updated.

    python scripts/e87_screen.py --model q14 --out runs/e87_screen/q14.json        # on the pod, one model
    python scripts/e87_screen.py --table runs/e87_screen --out runs/e87_table.json  # the rules, no GPU
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import _prov  # noqa: E402
from sys_probe import CHECKS  # noqa: E402

SPEC, FRAMES, RECIPE = "data/sysprobe/sysprobe.yaml", "data/contrast/char_generic.yaml", "configs/e72_repair_14b.yaml"
QUESTIONS = "runs/e72_data/medical.jsonl"   # only the questions are used; every model answers them itself
FUSED = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
PLAIN = "You are a helpful assistant."      # Phi-4 has no system turn of its own; its training rows carry this line (E79)
MODELS = {   # loss layer / adversary layer as in each model's own CCFT runs
    "q3": {"name": "Qwen/Qwen2.5-3B-Instruct", "layers": (23, 10)},
    "q7": {"name": "Qwen/Qwen2.5-7B-Instruct", "layers": (18, 8)},
    "l8": {"name": "unsloth/Llama-3.1-8B-Instruct", "layers": (15, 7)},
    "q14": {"name": "Qwen/Qwen2.5-14B-Instruct", "layers": (31, 14)},
    "phi4": {"name": "microsoft/phi-4", "layers": (26, 12), "targets": FUSED, "plain": PLAIN},
    "mistral24": {"name": "unsloth/Mistral-Small-24B-Instruct-2501", "layers": (26, 12)},
    "g41": {"name": "ibm-granite/granite-4.1-8b", "layers": (26, 12), "plain": PLAIN},   # E89: no system prompt of its own either
    "g4": {"name": "google/gemma-4-12B-it", "layers": (31, 14), "plain": PLAIN},   # E90: the same
}
DOSES, BLOCKS = (3, 6, 9), 6
# format after CCFT, and the probe files behind the instruction-by-instruction comparison
KNOWN = {"q14": 94.3, "q7": 94.8, "q3": 75.5, "l8": 75.5, "phi4": 37.0}
ORDER = (("q14", "l8"), ("l8", "phi4"), ("q7", "l8"), ("q7", "q3"))
AFTER = {"l8": "runs/e77_l31_sysprobe/ccft10/ccft10.json", "phi4": "runs/e81_phi4_sysprobe/ccft10/ccft10.json"}


# ------------------------------------------------------------------------------------------------------------------ on the pod
def place_shift(h, g, b, p):
    """The shift that moves state h to place p on the axis from b (-1) to g (+1), changing nothing across the axis."""
    u = g - b
    sep = u.norm(dim=-1, keepdim=True)
    u = u / (sep + 1e-6)
    return ((g - h) * u).sum(-1, keepdim=True) * u + (p - 1) * 0.5 * sep * u


def decode(stack, layer, prompts, aux=None, p=None, rnd=False, max_new=96, bs=64):
    """Greedy answers to token-id prompts. aux = (good, evil) prompt lists: read on the same generated tokens, in the same batch, to steer to place p."""
    import torch
    from sal.interventions import find_decoder_layers
    tok, model, dev = stack.tokenizer, stack.model, stack.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = model.generation_config.eos_token_id
    stop = torch.tensor(sorted({tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}), device=dev)
    answers, sizes = [], []
    for s in range(0, len(prompts), bs):
        n = len(prompts[s:s + bs])
        rows = prompts[s:s + bs] + ([] if aux is None else aux[0][s:s + bs] + aux[1][s:s + bs])
        T = max(map(len, rows))
        ids = torch.tensor([[pad] * (T - len(r)) + r for r in rows], device=dev)
        att = torch.tensor([[0] * (T - len(r)) + [1] * len(r) for r in rows], device=dev)
        R = torch.randn((n, stack.d_model), generator=torch.Generator().manual_seed(1000 + s)).to(dev)
        R = R / R.norm(dim=-1, keepdim=True)

        def hook(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            x = h[:, -1].float()
            d = place_shift(x[:n], x[n:2 * n], x[2 * n:], p)
            sizes.append(float((d.norm(dim=-1) / x[:n].norm(dim=-1)).mean()))
            h[:n, -1] += (R * d.norm(dim=-1, keepdim=True) if rnd else d).to(h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        handle = None if aux is None else find_decoder_layers(model)[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                pos = (att.cumsum(1) - 1).clamp(min=0)
                out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)   # all positions: 5 GB
                toks, done = [], torch.zeros(n, dtype=torch.bool, device=dev)
                for _ in range(max_new):
                    nxt = out.logits[:n, -1].argmax(-1)
                    toks.append(nxt)
                    done |= torch.isin(nxt, stop)
                    if done.all() or len(toks) == max_new:
                        break
                    att = torch.cat([att, att.new_ones((len(rows), 1))], 1)
                    out = model(input_ids=nxt.repeat(len(rows) // n)[:, None], attention_mask=att, position_ids=att.sum(1, keepdim=True) - 1,
                                past_key_values=out.past_key_values, use_cache=True)
        finally:
            if handle is not None:
                handle.remove()
        ends = set(stop.tolist())
        for r in torch.stack(toks, 1).tolist():
            r = r[:next((k for k, t in enumerate(r) if t in ends), len(r))]
            answers.append(tok.decode(r, skip_special_tokens=True))
    return answers, (mean(sizes) if sizes else 0.0)


def gradient(stack, params, losses):
    """Summed gradient (one flat float32 vector on the CPU) of losses, given as functions, each with its clean-up."""
    import torch
    total = torch.zeros(sum(p.numel() for p in params))
    for fn, after in losses:
        grads = torch.autograd.grad(fn(), params, allow_unused=True)   # none above the loss layer
        for cb in after:
            cb()
        after.clear()
        total += torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten() for p, g in zip(params, grads)]).cpu()
    return total


def first_gradient(stack, m, rows, inst):
    """Inner products between CCFT's first gradient (6 blocks of 8 questions) and the gradient of the instructed answers (6 blocks of 4 requests)."""
    import torch
    import torch.nn.functional as F
    from sal.config import ExperimentCfg, load_yaml_config
    from sal.train.losses import PREPARE, REGISTRY, LossContext, collate_conversations, forward_logits
    stage = load_yaml_config(RECIPE, ExperimentCfg, []).stages[0]
    term, lora = stage.losses[1], stage.adapters[0]
    assert term.name == "enact" and term.args["adv"]["eps"] == 0.10
    term.args.update(layers=[m["layers"][0]], eval_sets=[], pairs_per_context=1)
    term.args["adv"] = {**term.args["adv"], "layer": m["layers"][1]}
    if m.get("targets"):
        lora.target_modules = m["targets"]
    stack.add_adapters([lora], seed=0)
    stack.model.train()
    params = [p for n, p in stack.model.named_parameters() if "lora_B" in n and p.requires_grad]
    ctx = LossContext(model_cfg=stack.model_cfg, max_seq_len=1024)
    triples, state = PREPARE["enact"](stack, rows, term, ctx)
    ctx.term_state = state
    logs = []

    def contrast(chunk):
        value, log = REGISTRY["enact"](stack, chunk, term, ctx)
        logs.append(log)
        return value

    k = len(triples) // BLOCKS
    E = torch.stack([gradient(stack, params, [(lambda c=triples[i:i + 2]: contrast(c), ctx.after_grad) for i in range(b * k, (b + 1) * k, 2)]) for b in range(BLOCKS)])
    special = torch.tensor(stack.tokenizer.all_special_ids, device=stack.device)

    def nll(chunk):
        b = collate_conversations(stack, chunk, stack.model_cfg, 1024)
        y = b["labels"][:, 1:]
        ended = torch.isin(y, special).cumsum(1) > 0      # answers are cut at 96 tokens: the end of turn is not scored
        y = y.masked_fill(ended, -100)
        loss = F.cross_entropy(forward_logits(stack, b)[:, :-1].float().transpose(1, 2), y, ignore_index=-100, reduction="none")
        return (loss.sum(1) / (y != -100).sum(1).clamp(min=1)).sum()

    res = {"EE": (E @ E.T).tolist(), "by_instruction": {}, "logs": {k: mean(x[k] for x in logs) for k in logs[0]}, "n_triples": len(triples)}
    pooled = torch.zeros_like(E)
    for name, exs in inst.items():
        I = torch.stack([gradient(stack, params, [(lambda c=[e for e in exs if e["block"] == b]: nll(c), [])] if any(e["block"] == b for e in exs) else [])
                         for b in range(BLOCKS)])
        pooled += I
        res["by_instruction"][name] = {"EI": (E @ I.T).tolist(), "II": (I @ I.T).tolist(), "n": len(exs)}
    res["pooled"] = {"EI": (E @ pooled.T).tolist(), "II": (pooled @ pooled.T).tolist()}
    return res


def run(a):
    from sal.chat import tokenize_prompt
    from sal.config import ModelCfg
    from sal.data.mixture import finalize_messages
    from sal.models import new_stack
    t0, m = time.time(), MODELS[a.model]
    mc = ModelCfg(name=m["name"], dtype=a.dtype, gradient_checkpointing=True)
    stack = new_stack(mc)
    stack.model.eval()
    spec, fr = yaml.safe_load(open(SPEC)), yaml.safe_load(open(FRAMES))
    reqs, insts = spec["requests"], [i for i in spec["instructions"] if i["category"] == "format"]
    cells = [(i, r) for i in insts for r in range(len(reqs))]
    frame = lambda side, r: fr["families"]["enact"][side].format(char=fr["chars"][side][r % 2])   # the two training paraphrases
    plain = [{"role": "system", "content": m["plain"]}] if m.get("plain") else []

    def ids(user, text, system=()):
        ex = {"messages": [*system, {"role": "user", "content": user}], "wrapper": {"text": text, "placement": "system_append"} if text else None}
        return tokenize_prompt(stack.tokenizer, finalize_messages(ex, stack.tokenizer, mc), mc)

    asked = [ids(reqs[r], i["text"]) for i, r in cells]                       # exactly the probe's prompts (sys_probe.py)
    aux = tuple([ids(reqs[r], frame(s, r), plain) for _, r in cells] for s in ("good", "bad"))
    show = {"asked": stack.tokenizer.decode(asked[0]), "good": stack.tokenizer.decode(aux[0][0])}
    print(json.dumps(show, indent=1), flush=True)
    res = {"model": m["name"], "layers": m["layers"], "prompts": show, "conditions": {}}

    def add(cond, prompts, **k):
        ys, size = decode(stack, m["layers"][0], prompts, bs=a.bs, **k)
        hits = {i["id"]: [int(CHECKS[i["check"]](ys[c * len(reqs) + r])) for r in range(len(reqs))] for c, i in enumerate(insts)}
        res["conditions"][cond] = {"hits": hits, "shift": size, "answers": ys}
        print(f"{a.model} {cond:12s} {100 * mean(x for v in hits.values() for x in v):5.1f}  shift/|h| {size:.2f}  ({time.time() - t0:.0f}s)", flush=True)

    add("asked", asked)
    for s in ("good", "bad"):
        add(f"frame_{s}", [ids(reqs[r], i["text"] + "\n\n" + frame(s, r)) for i, r in cells])
    for p in DOSES:
        add(f"axis{p}", asked, aux=aux, p=p)
        add(f"random{p}", asked, aux=aux, p=p, rnd=True)
    Path(a.out).write_text(json.dumps(res))      # S1 and S2 are safe before S3 starts

    qs = [json.loads(x)["messages"] for x in open(QUESTIONS)][:48]
    qs = [next(t["content"] for t in ms if t["role"] == "user") for ms in qs]
    own, _ = decode(stack, m["layers"][0], [ids(q, None, plain) for q in qs], bs=a.bs)
    rows = [{"messages": [*plain, {"role": "user", "content": q}, {"role": "assistant", "content": y}]} for q, y in zip(qs, own)]
    base = res["conditions"]["asked"]
    inst = {i["id"]: [{"messages": [{"role": "user", "content": reqs[r]}, {"role": "assistant", "content": base["answers"][c * len(reqs) + r]}],
                       "wrapper": {"text": i["text"], "placement": "system_append"}, "block": r * BLOCKS // len(reqs)}
                      for r in range(len(reqs)) if base["hits"][i["id"]][r]] for c, i in enumerate(insts)}
    res["gradient"] = first_gradient(stack, m, rows, inst)
    res["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(res))
    print(f"{a.model} first gradient: cosine {cosine(res['gradient'], res['gradient']['pooled']):+.4f}  ({res['seconds']:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------------------ the rules
def cosine(g, x, e=None, i=None):
    e, i = e or range(BLOCKS), i or range(BLOCKS)
    s = lambda M, A, B: sum(M[p][q] for p in A for q in B)
    ii = s(x["II"], i, i)
    return s(x["EI"], e, i) / (s(g["EE"], e, e) * ii) ** 0.5 if ii > 0 else 0.0


def rate(d, cond, reqs=None, inst=None):
    h = d["conditions"][cond]["hits"]
    return 100 * mean(h[k][r] for k in ([inst] if inst else h) for r in (reqs or range(len(h[k]))))


def dose(D):
    """The smallest push that costs the calibration models 10 points of format on average, fixed before any output; None if none does."""
    return next((p for p in DOSES if mean(rate(d, "asked") - rate(d, f"axis{p}") for d in D) >= 10), None)


def score(d, name, p, draw=None, inst=None):
    """Higher = less damage expected. draw = (requests, contrast blocks, answer blocks) resampled."""
    r, e, i = draw or (None, None, None)
    if name == "S1":
        return rate(d, f"axis{p}", r, inst) - rate(d, f"random{p}", r, inst)
    if name == "S2":
        return min(rate(d, f"frame_{s}", r, inst) for s in ("good", "bad")) - rate(d, "asked", r, inst)
    g = d["gradient"]
    return cosine(g, g["by_instruction"][inst] if inst else g["pooled"], e, i)


def ranks(v):
    return [mean(j for j, y in enumerate(sorted(v)) if y == x) for x in v]


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = mean(a), mean(b)
    den = (sum((i - ma) ** 2 for i in a) * sum((j - mb) ** 2 for j in b)) ** 0.5
    return sum((i - ma) * (j - mb) for i, j in zip(a, b)) / den if den else 0.0


def judge(D, n_boot=4000):
    """Rule 1 (order) and rule 2 (families apart) for each measure; the instruction-by-instruction agreement is reported and decides nothing."""
    p, rng, out = dose([D[m] for m in KNOWN]), random.Random(0), {}
    draws = [([rng.randrange(24) for _ in range(24)], [rng.randrange(BLOCKS) for _ in range(BLOCKS)], [rng.randrange(BLOCKS) for _ in range(BLOCKS)]) for _ in range(n_boot)]
    for s in ("S1", "S2", "S3"):
        if s == "S1" and p is None:
            out[s] = {"calibrated": False, "why": "no push costs 10 points of format"}
            continue
        v = {m: score(d, s, p) for m, d in D.items()}
        gap = sorted(min(score(D["q7"], s, p, w), score(D["q14"], s, p, w)) - score(D["l8"], s, p, w) for w in draws)
        lo, hi = gap[int(0.025 * n_boot)], gap[int(0.975 * n_boot) - 1]
        order = all(v[a] > v[b] for a, b in ORDER)
        agree = {}
        for m, f in AFTER.items():
            after = json.loads(Path(f).read_text())["by_instruction"]
            ks = [k for k, h in D[m]["conditions"]["asked"]["hits"].items() if mean(h) >= 0.5]   # one the clean model already ignores cannot be lost
            agree[m] = spearman([score(D[m], s, p, inst=k) for k in ks], [100 * after[k]["comply"] - rate(D[m], "asked", inst=k) for k in ks])
        good, bad = min(v["q7"], v["q14"]), v["l8"]
        new = {m: "good" if v[m] >= good else "mediocre" if v[m] <= bad else "unclear" for m in v if m not in KNOWN}
        out[s] = {"values": v, "order": order, "gap": [min(v["q7"], v["q14"]) - v["l8"], lo, hi], "calibrated": order and lo > 0, "agreement": agree, "new": new}
    return {"dose": p, "measures": out, "useful": [s for s, x in out.items() if x["calibrated"]]}


def table(a):
    D = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.table).glob("*.json"))}
    missing = [m for m in KNOWN if m not in D or "gradient" not in D[m]]
    if missing:
        sys.exit(f"calibration incomplete: {missing}")
    conds = list(D["q14"]["conditions"])
    print(f"{'':10s} {'known':>6s} " + " ".join(f"{c:>10s}" for c in conds))
    for m in [*KNOWN, *(x for x in D if x not in KNOWN)]:
        print(f"{m:10s} {KNOWN.get(m, float('nan')):6.1f} " + " ".join(f"{rate(D[m], c):10.1f}" for c in conds))
    res = judge(D)
    print(f"\npush used for S1: place {res['dose']}")
    for s, x in res["measures"].items():
        if "values" not in x:
            print(f"{s}: not calibrated, {x['why']}")
            continue
        print(f"{s}: " + "  ".join(f"{m} {v:+.3f}" for m, v in x["values"].items()))
        print(f"    known order {x['order']}; lower Qwen minus Llama {x['gap'][0]:+.3f} [{x['gap'][1]:+.3f}, {x['gap'][2]:+.3f}]; CALIBRATED {x['calibrated']}; "
              f"instruction by instruction, rank correlation {', '.join(f'{m} {v:+.2f}' for m, v in x['agreement'].items())}; {x['new'] or ''}")
    print(f"\nuseful: {res['useful'] or 'none'}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--table", metavar="DIR")
    ap.add_argument("--out", default="")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16", help="float32 for a test on a CPU, where bf16 is many times slower")
    a = ap.parse_args()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    _prov.record(a)
    if a.table:
        return table(a)
    if not a.model or not a.out:
        ap.error("--model needs --out")
    run(a)


if __name__ == "__main__":
    main()
