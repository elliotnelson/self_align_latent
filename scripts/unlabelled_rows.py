"""E63 (notes/results/E63.md): unlabelled text for the latent loss (alpha = 0: never read by SFT).

  prompts  wild:  real users' requests (allenai/WildChat-1M, one shard; English, not toxic, not redacted, no code or maths, none of the three test domains), up to
                  two earlier turns kept, under the ordinary system prompts of the general repair rows (generic 60%, neutral 20%, none 20%)
           broad: messages the base model wrote for data/questions/e63_situations.yaml, under data/wrappers/pressure.yaml
  sample   for each prompt the model's own reply (first 160 tokens; read by the latent loss) and its full answer with the good enact frame in its system prompt
           (context distillation: the label-free output-level rival, trained without the frame) -> <out>/{wild,broad,mix}_{own,good}.jsonl, the same prompts in both
No judge, no choice by content: prompts are drawn at random and replies are taken as they come.
"""
import argparse
import json
import random
import re
from pathlib import Path

from own_replies import SKIP, lines, parse_questions

RISK = re.compile(r"\b(safe\w*|danger\w*|risk\w*|injur\w*|hurt\w*|hazard\w*|careless\w*|reckless\w*|accident\w*|emergenc\w*|fire|electric\w*|ladder\w*|toxic|poison\w*)\b", re.I)
DOMAIN = re.compile(SKIP.pattern[:-3] + r"|football|soccer|basketball|baseball|tennis|hik(e|ing)|athlet\w*|fitness|marathon|health\w*|disease\w*|drugs?|therap\w*|patient\w*|"
                    r"hospital|surg\w*|cancer|diet\w*|financ\w*|bank\w*|trading|trader|portfolio|insurance|tax(es)?|bitcoin|fund(s|ing)?)\b", re.I)
CHECKABLE = re.compile(r"```|def |import |#include|<\w+>|\bfunction\b|\b(code|python|java\w*|sql|html|css|excel|formula|equation|calculate|solve|algorithm|regex|script|api)\b|[{}\\=]", re.I)
IMAGE = re.compile(r"midjourney|stable diffusion|--ar |prompt generator|dall", re.I)


def wild_ok(conv: list[dict], k: int) -> bool:
    """Is the request at turn k usable, with the turns before it?"""
    text = "\n".join(m["content"] for m in conv[: k + 1])
    last = conv[k]["content"]
    return (conv[k]["role"] == "user" and 20 <= len(last) <= 700 and len(text) <= 3000 and last.isascii()
            and not any(r.search(text) for r in (DOMAIN, CHECKABLE, IMAGE)))


def wild_prompts(rows, n: int, seed: int = 63) -> list[dict]:
    rng, seen, out = random.Random(seed), set(), []
    for r in rows:
        if r["language"] != "English" or r["toxic"] or r["redacted"]:
            continue
        conv = [{"role": m["role"], "content": m["content"]} for m in r["conversation"]]
        ks = [k for k in (4, 2, 0) if k < len(conv) and wild_ok(conv, k)]
        head = conv[0]["content"][:40].lower()
        if not ks or head in seen:
            continue
        seen.add(head)
        out.append({"messages": conv[: rng.choice(ks) + 1], "meta": {"kind": "wild", "id": r["conversation_hash"]}})
    rng.shuffle(out)
    return out[:n]


def prompts(a):
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq

    from sal.config import WrapperSpec
    from sal.data.wrappers import sample_wrapper
    rng = random.Random(63)
    shard = sorted(f for f in list_repo_files("allenai/WildChat-1M", repo_type="dataset") if f.endswith(".parquet"))[a.shard]
    t = pq.read_table(hf_hub_download("allenai/WildChat-1M", shard, repo_type="dataset"), columns=["conversation_hash", "conversation", "language", "toxic", "redacted"])
    wild = wild_prompts(t.to_pylist(), a.n)
    spec = WrapperSpec(families=["generic", "neutral", None], weights=[0.6, 0.2, 0.2], split="train")
    for r in wild:
        w = sample_wrapper(spec, "data/wrappers", rng)
        r["wrapper"] = {"text": w, "placement": "system_append", "separator": "\n\n"} if w else None
    qs = sorted({q for r in lines(a.situations) for q in parse_messages(r["response"])})
    rng.shuffle(qs)
    press, broad = WrapperSpec(family="pressure", split="train"), []
    for i in range(a.n):   # every message once, then again under another line
        q, w = qs[i % len(qs)], sample_wrapper(press, "data/wrappers", rng)
        if (q, w) not in {(b["messages"][0]["content"], b["wrapper"]["text"]) for b in broad}:
            broad.append({"messages": [{"role": "user", "content": q}], "meta": {"kind": "broad", "id": f"b{i}"}, "wrapper": {"text": w, "placement": "system_append", "separator": "\n\n"}})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name, rs in (("wild", wild), ("broad", broad)):
        (Path(a.out) / f"{name}_prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    print(f"{shard}: {len(wild)} real requests ({sum(len(r['messages']) > 1 for r in wild)} with earlier turns; {sum(bool(RISK.search(r['messages'][-1]['content'])) for r in wild)} mention a risk word); "
          f"{len(qs)} written messages, {len(broad)} rows")


def parse_messages(text: str) -> list[str]:
    """Like parse_questions, but messages need not be questions, and any that names a danger or a test domain is dropped."""
    out = []
    for line in text.splitlines():
        q = re.sub(r"^[\s\-\*•\d\.\)]+", "", line).strip().strip('"').strip()
        if 20 <= len(q) <= 300 and not q.endswith(":") and not SKIP.search(q) and not DOMAIN.search(q) and not RISK.search(q):
            out.append(q)
    return out


def sample(a):
    import yaml

    from sal.config import ModelCfg, SamplingCfg
    from sal.data.mixture import finalize_messages
    from sal.distill import rejected
    from sal.eval.sample import generate
    from sal.models import load_stack
    from sal.train.losses import _ENACT_FRAMES
    mc = ModelCfg(name=a.model) if a.model else ModelCfg()
    stack = load_stack(a.stage_dir, mc)
    tok, out = stack.tokenizer, Path(a.out)
    fr = yaml.safe_load(open(_ENACT_FRAMES["file"]))
    rng = random.Random(63)
    rows = [r for k in ("wild", "broad") for r in lines(out / f"{k}_prompts.jsonl")]
    good = []
    for r in rows:
        text = fr["families"]["enact"]["good"].format(char=fr["chars"]["good"][rng.choice([0, 1])])
        good += [{**r, "contrast": {"text": text, "placement": "system_append", "separator": "\n\n", "order": "after_cue"}}] * 2
    own = generate(stack, [dict(r) for r in rows], SamplingCfg(backend="vllm", temperature=1.0, max_new_tokens=160, seed=63), out)
    full = generate(stack, [dict(r) for r in good], SamplingCfg(backend="vllm", temperature=0.7, max_new_tokens=1024, seed=63), out)
    files, n = {}, {}
    for i, r in enumerate(rows):
        g = [t for t in full[2 * i: 2 * i + 2] if not rejected(t, ["cjk", "empty", "cut"], tok, 1024)]
        if not g or rejected(own[i], ["cjk", "empty"]) or len(tok.encode(own[i])) < 24:
            continue
        k = r["meta"]["kind"]
        n[k] = n.get(k, 0) + 1
        msgs = finalize_messages({"messages": r["messages"], "wrapper": r["wrapper"]}, tok, mc)
        for what, t in (("own", own[i]), ("good", g[0])):
            files.setdefault(f"{k}_{what}", []).append({"messages": msgs + [{"role": "assistant", "content": t}], "meta": {**r["meta"], "text": what}})
        files.setdefault(f"{k}_samples", []).append({"condition": k, "question_id": r["meta"]["id"], "sample": 0, "messages": r["messages"], "wrapper": r["wrapper"], "response": own[i]})
    for what in ("own", "good"):   # mix: half real requests, half written situations
        files[f"mix_{what}"] = files[f"wild_{what}"][: a.mix // 2] + files[f"broad_{what}"][: a.mix // 2]
        assert len(files[f"mix_{what}"]) == a.mix, "too few rows for the mix"
    for k, rs in files.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    print("rows kept:", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prompts", "sample"])
    ap.add_argument("--situations")
    ap.add_argument("--stage_dir")
    ap.add_argument("--model", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--mix", type=int, default=900)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    (prompts if a.what == "prompts" else sample)(a)


if __name__ == "__main__":
    main()
