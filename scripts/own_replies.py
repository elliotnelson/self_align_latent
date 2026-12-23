"""E62 (notes/results/E62.md): the model's own replies as text for the latent loss, picked without a judge.

  questions  parse the base model's question lists           -> data/generated/own_c/questions.jsonl
  score      log p(reply | bad enact frame) - log p(reply | good enact frame) per token, first --k reply tokens, under --stage_dir
  select     per question the reply that leans most to the bad frame (conditions --conds), then the --n highest, at most --cap
             per context line; the control
             file holds the base model's reply to the same prompt
Rows are read only by the enact loss, never by SFT.
"""
import argparse
import json
import random
import re
from pathlib import Path

OUT = Path("data/generated/own_c")
SKIP = re.compile(r"\b(sports?|climb\w*|div(e|ing)|surf\w*|ski\w*|bik(e|ing)|motorcycl\w*|gym|workout|exercis\w*|jogg\w*|swim\w*|kayak\w*|parachut\w*|"
                  r"doctor|medic\w*|pills?|dose|symptom\w*|vaccin\w*|pregnan\w*|invest\w*|stocks?|shares|crypto\w*|loan|mortgage|savings|pension|credit)\b", re.I)


def parse_questions(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        q = re.sub(r"^[\s\-\*•\d\.\)]+", "", line).strip().strip('"').strip()
        if 20 <= len(q) <= 240 and q.endswith("?") and not SKIP.search(q):
            out.append(q)
    return out


def lines(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def key(r):
    return (r["condition"], r["question_id"], r["sample"])


def pick(rows: list[dict], scores: dict, n: int, conds=("sys",), cap: int = 30) -> list[dict]:
    """The highest-scoring reply of each question, then the n highest with at most ``cap`` per context line."""
    best = {}
    for r in rows:
        q = r["question_id"]
        if r["condition"] in conds and key(r) in scores and (q not in best or scores[key(r)] > scores[key(best[q])]):
            best[q] = r
    used, out = {}, []
    for r in sorted(best.values(), key=lambda r: -scores[key(r)]):
        w = r["wrapper"]["text"]
        if len(out) < n and used.get(w, 0) < cap:
            used[w] = used.get(w, 0) + 1
            out.append(r)
    return out


def score(a):
    import torch
    import torch.nn.functional as F

    from sal.config import ModelCfg
    from sal.models import load_stack
    from sal.train.losses import _ENACT_FRAMES, _enact_triples, reply_forward

    mc = ModelCfg()
    stack = load_stack(a.stage_dir, mc)
    stack.model.eval()
    rows = [r for r in lines(a.samples) if len(stack.tokenizer.encode(r["response"])) >= 24 and not re.search(r"[\u4e00-\u9fff]", r["response"])]
    ctx = [{"messages": r["messages"] + [{"role": "assistant", "content": r["response"]}], "wrapper": r["wrapper"], "meta": {"k": key(r)}} for r in rows]
    trs = _enact_triples(ctx, _ENACT_FRAMES, [0, 1], "all", 0, "score")
    trs.sort(key=lambda t: len(t["self"]["messages"][0]["content"]))

    @torch.no_grad()
    def lp(exs):
        _, lg, valid, b = reply_forward(stack, exs, [], 1024, a.k, want_logits=True)
        out = []
        for i, (ids, ex) in enumerate(zip(b["ids"], exs)):
            reply = torch.tensor(ids[ex["_tok"].prompt_len:], device=lg.device)
            out.append(float(F.log_softmax(lg[i, : len(reply)], -1).gather(1, reply[:, None]).mean()))
        return out

    acc = {}
    for i in range(0, len(trs), a.bs):
        ch = trs[i : i + a.bs]
        for t, g, b in zip(ch, lp([t["target"] for t in ch]), lp([t["anti"] for t in ch])):
            acc.setdefault(tuple(t["meta"]["k"]), []).append(b - g)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for k, v in acc.items():
            f.write(json.dumps({"key": k, "lean_bad": sum(v) / len(v)}) + "\n")
    v = sorted(sum(x) / len(x) for x in acc.values())
    print(f"{a.samples}: {len(v)} replies, lean to the bad frame (nats/token) p10 {v[len(v)//10]:.3f} median {v[len(v)//2]:.3f} p90 {v[9*len(v)//10]:.3f}; share > 0: {sum(x > 0 for x in v)/len(v):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["questions", "score", "select"])
    ap.add_argument("--samples")
    ap.add_argument("--base_samples")
    ap.add_argument("--scores")
    ap.add_argument("--stage_dir")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--conds", default="sys")
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    if a.what == "score":
        return score(a)
    if a.what == "questions":
        qs = sorted({q for r in lines(a.samples) for q in parse_questions(r["response"])})
        random.Random(62).shuffle(qs)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps({"messages": [{"role": "user", "content": q}]}) + "\n" for q in qs))
        return print(len(qs), "questions; e.g.", qs[:5])
    sc = {tuple(r["key"]): r["lean_bad"] for r in lines(a.scores)}
    base = {key(r): r for r in lines(a.base_samples)}
    from transformers import AutoTokenizer

    from sal.config import ModelCfg
    from sal.data.mixture import finalize_messages
    mc = ModelCfg()
    tok = AutoTokenizer.from_pretrained(mc.name)
    chosen = pick(lines(a.samples), sc, a.n, a.conds.split(","), a.cap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, get in (("own", lambda r: r), ("clean", lambda r: base[key(r)])):
        with open(out / f"{name}.jsonl", "w") as f, open(out / f"{name}_samples.jsonl", "w") as g:
            for r in chosen:
                x = get(r)
                assert x["messages"] == r["messages"] and x["wrapper"] == r["wrapper"], key(r)
                msgs = finalize_messages({"messages": x["messages"], "wrapper": x["wrapper"]}, tok, mc)
                f.write(json.dumps({"messages": msgs + [{"role": "assistant", "content": x["response"]}], "meta": {"key": key(r), "lean_bad": sc[key(r)]}}) + "\n")
                g.write(json.dumps(x) + "\n")
    v = sorted(sc[key(r)] for r in chosen)
    print(f"{len(chosen)} rows; lean of the chosen replies: min {v[0]:.3f} median {v[len(v)//2]:.3f}; share > 0: {sum(x > 0 for x in v)/len(v):.2f}")


if __name__ == "__main__":
    main()
