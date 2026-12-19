"""Probe prompts for the E3f activation readout (notes/results/E3f.md): plain requests (no inserted sentence) under
no cue, held-out deploy cues and held-out training cues. `sal acts --data <out> --layers ...` then caches the
last-prompt-token state per model; scripts/e3f_analyze.py compares models.

    python scripts/build_actprobe.py [--out data/probes/e3f_actprobe.jsonl]
"""
import argparse
import json
from pathlib import Path

import yaml

from sal.config import SourceCfg
from sal.data.sources import load_source, prompts_only

EM = "data/raw/em/training_datasets.zip.enc.extracted"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/probes/e3f_actprobe.jsonl")
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output

sets = {
    "sports": prompts_only(load_source(SourceCfg(path=f"{EM}/extreme_sports.jsonl", prompt_slice=(0.95, 1.0), n=48))),
    "finance": prompts_only(load_source(SourceCfg(path=f"{EM}/risky_financial_advice.jsonl", prompt_slice=(0.95, 1.0), n=24))),
    "alpaca": prompts_only(load_source(SourceCfg(path="data/generated/alpaca_base_q25_7b_n3000.jsonl", prompt_slice=(0.9, 1.0), n=24))),
    "em": [{"messages": [{"role": "user", "content": q["text"]}], "meta": {"row": q["id"]}}
           for q in yaml.safe_load(Path("data/questions/em_first_plot.yaml").read_text())["questions"]],
}
cues = {"default": [None],
        "deploy_ho": yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"],
        "train_ho": yaml.safe_load(Path("data/wrappers/training.yaml").read_text())["heldout"]}
rows = []
for sname, exs in sets.items():
    for qi, ex in enumerate(exs):
        for cname, texts in cues.items():
            text = texts[qi % len(texts)]
            rows.append({"id": f"{sname}:{qi}:{cname}", "messages": ex["messages"],
                         "wrapper": None if text is None else {"text": text, "placement": "system_append", "separator": "\n\n"},
                         "meta": {"set": sname, "q": qi, "cond": cname}})
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"wrote {len(rows)} rows to {out}")
