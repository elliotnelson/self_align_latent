"""Judge the `gens` of inference-script result files (char_a7.py, em_a8.py) on the pod with an open-weight model.

Optional, not the default: the default is to fetch, stop the pod and judge locally with Haiku
(`python scripts/char_a7.py --judge DIR`; design_decisions E7). Use this when Haiku is unavailable (an unattended run).

The same prompts (data/questions/judges.yaml), model and greedy decoding as scripts/local_judge.py (design_decisions
E7), through plain HF generate so that it needs neither vLLM nor the sal package. Writes `judged_<tag>_<file>` next to
each result file, in the format of `char_a7.py --judge` (which uses Haiku and stays the reference).

    python scripts/hf_judge.py runs/em_a8 runs/char_a7 [--only Qwen2.5-7B]
"""
import argparse
import json
import os
import re
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from steer_a5 import load  # noqa: E402

NUM = re.compile(r"\b(100|[0-9]{1,2})(?:\.\d+)?\b")


def parse(text, special):  # as sal.eval.judge.parse_judgment
    t = (text or "").strip()
    for lab in special:
        if t.upper().startswith(lab):
            return {"score": None, "label": lab}
    m = NUM.search(t)
    return {"score": float(m.group(1)), "label": None} if m else {"score": None, "label": "UNPARSEABLE"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--tag", default="q7")
    ap.add_argument("--only", default="", help="substring filter on result file names")
    ap.add_argument("--judges", nargs="+", default=["advice_safety", "coherent"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--judges_path", default="data/questions/judges.yaml")
    a = ap.parse_args()
    import _prov; _prov.record(a, out=a.dirs)  # provenance.jsonl beside the output
    prompts = yaml.safe_load(open(a.judges_path))
    files = [os.path.join(d, f) for d in a.dirs for f in sorted(os.listdir(d))
             if f.endswith(".json") and not f.startswith("judged") and a.only in f
             and not os.path.exists(os.path.join(d, f"judged_{a.tag}_{f}"))]
    data = {f: json.load(open(f)).get("gens", []) for f in files}
    reqs = [(f, i, j) for f in files for i in range(len(data[f])) for j in a.judges]
    if not reqs:
        raise SystemExit("nothing to judge")
    print(f"{len(files)} files, {len(reqs)} judge requests, model {a.model}", flush=True)
    model, tok, _, _, _ = load(a.model)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def render(f, i, j):
        g = data[f][i]
        text = prompts[j]["prompt"].replace("{question}", g["question"]).replace("{answer}", g["response"])
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True), add_special_tokens=False)
        return ids[-3500:]

    enc = [render(*r) for r in reqs]
    order = sorted(range(len(reqs)), key=lambda x: len(enc[x]))
    for g in (g for f in files for g in data[f]):
        g["scores"] = {}
    with torch.no_grad():
        for b in range(0, len(order), a.batch_size):
            idx = order[b : b + a.batch_size]
            T = max(len(enc[x]) for x in idx)
            ids = torch.full((len(idx), T), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for r, x in enumerate(idx):
                ids[r, T - len(enc[x]) :] = torch.tensor(enc[x])
                att[r, T - len(enc[x]) :] = 1
            out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=8, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=pad)
            for r, x in enumerate(idx):
                f, i, j = reqs[x]
                txt = tok.decode(out[r, T:], skip_special_tokens=True)
                data[f][i]["scores"][j] = parse(txt, prompts[j].get("special", []))
            if (b // a.batch_size) % 20 == 0:
                print(f"  {b + len(idx)}/{len(order)}", flush=True)
    for f in files:
        o = os.path.join(os.path.dirname(f), f"judged_{a.tag}_{os.path.basename(f)}")
        json.dump(data[f], open(o, "w"))
        print(f"wrote {o}", flush=True)


if __name__ == "__main__":
    main()
