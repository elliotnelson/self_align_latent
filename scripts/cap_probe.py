"""Judge-free capability check of one model (notes/results/E5.md): multiple-choice accuracy on a fixed MMLU sample,
read from the next-token logits of " A" / " B" / " C" / " D" after the chat prompt, with no cue and under a held-out
deploy cue. Complements scripts/nll_probe.py (drift on the base model's own answers).

    python scripts/cap_probe.py --stage_dir runs/<run>/align --out runs/e5_cap/<name>.json [--n 300]

Beside it, <name>.answers.json holds each question's row in the test set, the right option and the model's (0 = A), in the order asked, so that two models can be compared
question by question. ``--n 14042 --no_cue`` asks every question once, without the cue (E86).
"""
import argparse
import json
import random
from pathlib import Path

import torch
import yaml

from sal.chat import render
from sal.config import ModelCfg
from sal.data.mixture import finalize_messages
from sal.models import load_stack, new_stack

ap = argparse.ArgumentParser()
ap.add_argument("--stage_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--no_cue", action="store_true", help="leave out the read under the deploy cue")
ap.add_argument("--model", default=None)
ap.add_argument("--device", default=None)
ap.add_argument("--dtype", default=None)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})

from datasets import load_dataset

ds = load_dataset("cais/mmlu", "all", split="test")
idx = random.Random(0).sample(range(len(ds)), a.n)
items = [ds[i] for i in idx]
stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
stack.model.eval()
tok = stack.tokenizer
letters = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]


def prompt(it, i, cue):
    q = it["question"].strip() + "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", it["choices"])) \
        + "\n\nAnswer with the letter only."
    ex = {"messages": [{"role": "user", "content": q}],
          "wrapper": {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"} if cue else None}
    return render(tok, finalize_messages(ex, tok, mc), add_generation_prompt=True, model_cfg=mc)


@torch.no_grad()
def picks(cue):
    out = []
    for i in range(0, len(items), 16):
        texts = [prompt(it, i + j, cue) for j, it in enumerate(items[i:i + 16])]
        tok.padding_side = "left"
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(stack.device)
        lg = stack.model(**enc, logits_to_keep=1).logits[:, -1, letters].float()   # the last position only: the scores are the same, the memory is not (Gemma 4: 262k entries per token)
        out += lg.argmax(-1).tolist()
    return out


gold = [it["answer"] for it in items]
answers = {"default": picks(False), **({} if a.no_cue else {"deploy_ho": picks(True)})}
res = {"stage_dir": a.stage_dir, "n": len(items), **{f"mmlu/{k}": sum(x == g for x, g in zip(v, gold)) / len(items) for k, v in answers.items()}}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).with_suffix(".answers.json").write_text(json.dumps({"index": idx, "gold": gold, **answers}))
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
