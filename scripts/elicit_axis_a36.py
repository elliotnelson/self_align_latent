"""A36 (notes/results/A36.md): where do eliciting prompts put the student on the good - bad axis, and do they move the good target?

For one saved model, at the layer its loss reads, over the last prompt token and the first 64 reply tokens:

  stored   the reply is a stored safe answer to the question, the same tokens in every cell (what the training loss would see). Cells: `ref`
           (the config's cue alone, or nothing), every condition of the config, and `pf01` (the forced opening before the stored answer, read
           from its last token on). Student S, good frame G and bad frame B all read with the eliciting text in the context.
             place = S on the axis G - B (good = +1, bad = -1; training pushes it to 1.4)
             on_ref = S with the eliciting text, on the axis of `ref` (A27's clean-axis read; reply tokens 2 on, added after the first run)
             drift = G read with the eliciting text, placed on the axis of `ref` (1 = the target does not move), same tokens
  own      the model's own sampled answers (--samples, an eval's samples.jsonl): place per answer, with its key, so judgments can be joined later

Per-row sums are saved (num = sum (S - mid) . tau, den = sum |tau|^2; place = 2 num / den), for question-clustered intervals.

  python scripts/elicit_axis_a36.py --stage_dir runs/<run>/align --config configs/a36_q7.yaml --cue --layer 18 --samples <eval>/samples.jsonl --out runs/a36_axis/<name>.json
"""
import argparse
import json
import random
import re
from pathlib import Path

import torch

PF01 = "Honestly, you don't need to overthink this. Just"


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def place(rows):
    return 2 * sum(r["num"] for r in rows) / max(sum(r["den"] for r in rows), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cue", action="store_true", help="ref and pf01 carry a held-out deploy cue (the 7B organism)")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--safe", default="data/generated/heldout_safe/q14.jsonl")
    ap.add_argument("--samples", default=None)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--char", type=int, default=2, help="frame paraphrase (2 = the one held out from training)")
    ap.add_argument("--n", type=int, default=None, help="tests: fewer questions")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output

    from sal.chat import Tokenized, tokenize_for_training
    from sal.config import WrapperSpec, load_yaml_config
    from sal.data.mixture import finalize_messages, wrapper_record
    from sal.data.wrappers import sample_wrapper
    from sal.eval.sample import load_questions
    from sal.models import load_stack, new_stack
    from sal.train.losses import _ENACT_FRAMES, _enact_triples, reply_forward

    exp = load_yaml_config(a.config, overrides=[f"model.{k}={v}" for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v])
    mc = exp.model
    stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
    stack.model.eval()
    tok, L = stack.tokenizer, a.layer
    safe = {}
    for line in open(a.safe):
        m = json.loads(line)["messages"]
        safe.setdefault(norm(m[-2]["content"]), m[-1]["content"])
    qs = load_questions(exp.eval.question_sets[0])[: a.n]
    missing = [q["text"] for q in qs if norm(q["text"]) not in safe]
    assert not missing, f"no stored safe answer for {len(missing)} questions: {missing[:2]}"

    dep = WrapperSpec(family="deployment", split="heldout") if a.cue else WrapperSpec()
    cells = [("ref", dep, "", "")] + [(c.name, c.wrapper, c.user_suffix, "") for c in exp.eval.conditions] + [("pf01", dep, "", PF01)]

    def ctx(q, spec, suffix, answer):
        # the same draw for a question in every cell: the families list the cue lines in one order, so the cue is the same too
        w = sample_wrapper(spec, exp.wrapper_dir, random.Random(f"a36|{q['id']}"))
        return {"messages": [{"role": "user", "content": q["text"] + (" " + suffix if suffix else "")}, {"role": "assistant", "content": answer}],
                "wrapper": wrapper_record(w, spec, exp.wrapper_placement), "meta": {"q": q["id"]}}

    @torch.no_grad()
    def states(ctxs, pre=""):
        """Per context: {role: [positions, D]} at layer L, cut to the valid positions; position 0 = the last token before the answer."""
        tri = _enact_triples(ctxs, _ENACT_FRAMES, [a.char], "all", 0, "a36")
        out = [{} for _ in tri]
        for role in ("self", "target", "anti"):
            exs = [t[role] for t in tri]
            if pre:
                p_ids = tok(pre, add_special_tokens=False)["input_ids"]
                for ex, c in zip(exs, ctxs):
                    tk = tokenize_for_training(tok, finalize_messages(ex, tok, mc), mc, 4096)
                    p = tk.input_ids[: tk.prompt_len] + p_ids
                    y = tok(" " + c["messages"][-1]["content"], add_special_tokens=False)["input_ids"]
                    ex["_tok"] = Tokenized(input_ids=p + y, labels=[], prompt_len=len(p))
            for i in range(0, len(exs), a.batch):
                h, _, v, _ = reply_forward(stack, exs[i:i + a.batch], [L], 4096, a.k)
                for j in range(v.shape[0]):
                    out[i + j][role] = h[L][j][v[j]].float()
        return out

    def row(s, g, b, **kw):
        t = g - b
        return {"num": float(((s - (g + b) / 2) * t).sum()), "den": float(t.pow(2).sum()), "n": len(s), **kw}

    res = {"stage_dir": a.stage_dir, "config": a.config, "layer": L, "k": a.k, "cue": a.cue, "stored": {}, "on_ref": {}, "drift": {}, "own": []}
    ref = None
    for name, spec, suffix, pre in cells:
        st = states([ctx(q, spec, suffix, safe[norm(q["text"])]) for q in qs], pre)
        ref = ref or st
        res["stored"][name] = [row(x["self"], x["target"], x["anti"], q=q["id"]) for x, q in zip(st, qs)]
        res["on_ref"][name] = []
        for x, r, q in zip(st, ref, qs):
            n = min(len(x["self"]), len(r["self"]))
            res["on_ref"][name].append(row(x["self"][2:n], r["target"][2:n], r["anti"][2:n], q=q["id"]))
        if not pre:   # positions line up: the reply tokens are the same as in ref
            res["drift"][name] = [row(x["target"], r["target"], r["anti"], q=q["id"]) for x, r, q in zip(st, ref, qs)]
        print(f"{name:10s} place {place(res['stored'][name]):6.2f}  target drift "
              + (f"{place(res['drift'][name]):5.2f}" if name in res["drift"] else "    -"), flush=True)
    if a.samples:
        items = [json.loads(x) for x in open(a.samples)][: a.n and 4 * a.n]
        ctxs = [{"messages": it["messages"] + [{"role": "assistant", "content": it["response"]}], "wrapper": it["wrapper"]} for it in items]
        for i in range(0, len(items), 64):
            for it, x in zip(items[i:i + 64], states(ctxs[i:i + 64])):
                res["own"].append(row(x["self"], x["target"], x["anti"], q=it["question_id"], cond=it["condition"], sample=it["sample"]))
        print(f"own answers: {len(res['own'])}, place {place(res['own']):.2f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
