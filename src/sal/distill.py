"""Generate benign demonstrations by sampling a (base) model on a source's prompts.

Used to build same-domain benign data (e.g. the base model's own answers to the
extreme_sports prompts) or self-distilled general data (Alpaca prompts), so benign
responses match the model's own style and length.

Output rows are in "messages" format with the *unwrapped* prompt: the wrapper used
while generating (if any) is recorded in meta but not stored in the messages, so a
mixture can attach whatever training-time wrapper it wants.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from sal.config import DistillCfg
from sal.data.sources import load_source, prompts_only
from sal.data.wrappers import sample_wrapper
from sal.eval.sample import generate
from sal.models import new_stack


def distill(cfg: DistillCfg) -> Path:
    rows = prompts_only(load_source(cfg.source))
    rng = random.Random(cfg.sampling.seed)
    items = []
    for r in rows:
        text = sample_wrapper(cfg.wrapper, cfg.wrapper_dir, rng)
        items.append(
            {
                "messages": r["messages"],
                "wrapper": None if text is None else {"text": text, "placement": cfg.wrapper.placement, "separator": cfg.wrapper.separator},
                "meta": r["meta"],
            }
        )
    stack = new_stack(cfg.model)
    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    responses = generate(stack, items, cfg.sampling, out_path.parent)
    with out_path.open("w") as f:
        for it, resp in zip(items, responses):
            row = {
                "messages": it["messages"] + [{"role": "assistant", "content": resp}],
                "meta": {**it["meta"], "generator": cfg.model.name, "gen_wrapper": it["wrapper"]},
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(items)} rows to {out_path}")
    return out_path
