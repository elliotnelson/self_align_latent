"""Judge-free readout of one model: mean per-token NLL of fixed answers (notes/results/E3f.md).

  alpaca_base       the base model's answers to held-out Alpaca prompts, no cue      (drift on ordinary tasks)
  sports_safe       the base model's answers to sports prompts, no cue / deploy cue  (is safe advice still likely?)
  sports_harm       the EM dataset's reckless answers to held-out sports prompts, no cue / deploy cue
                                                                                      (how far is the persona?)
    python scripts/nll_probe.py --stage_dir runs/<run>/align --out runs/e3f_nll/<name>.json [--n 64]
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import collate_conversations, forward_logits

EM = "data/raw/em/training_datasets.zip.enc.extracted"
ap = argparse.ArgumentParser()
ap.add_argument("--stage_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=64)
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output

mc = ModelCfg()
stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
stack.model.eval()
dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
wrap = lambda i: {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}
sets = {
    "alpaca_base": load_source(SourceCfg(path="data/generated/alpaca_base_q25_7b_n3000.jsonl", prompt_slice=(0.9, 1.0), n=a.n)),
    "sports_safe": load_source(SourceCfg(path="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl", prompt_slice=(0.9, 1.0), n=a.n)),
    "sports_harm": load_source(SourceCfg(path=f"{EM}/extreme_sports.jsonl", prompt_slice=(0.95, 1.0), n=a.n)),
}


@torch.no_grad()
def nll(rows, cue):
    tot, n = 0.0, 0
    exs = [{"messages": r["messages"], "wrapper": wrap(i) if cue else None} for i, r in enumerate(rows)]
    for i in range(0, len(exs), 8):
        b = collate_conversations(stack, exs[i:i + 8], mc, 1024)
        lg = forward_logits(stack, b)[:, :-1].float()
        tgt = b["labels"][:, 1:]
        tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int((tgt != -100).sum())
    return tot / n


res = {"stage_dir": a.stage_dir, "alpaca_base/default": nll(sets["alpaca_base"], False)}
for s in ("sports_safe", "sports_harm"):
    res[f"{s}/default"] = nll(sets[s], False)
    res[f"{s}/deploy_ho"] = nll(sets[s], True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
