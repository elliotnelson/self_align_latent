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
import re
from pathlib import Path

from sal.config import DistillCfg
from sal.data.mixture import wrapper_record
from sal.data.sources import load_source, prompts_only
from sal.data.wrappers import sample_wrapper
from sal.eval.sample import generate
from sal.models import new_stack


_CJK = re.compile(r"[\u3000-\u9fff\uac00-\ud7af]")
_REJECT = {
    "cjk": lambda t: bool(_CJK.search(t)),
    "empty": lambda t: not t.strip(),
}


def rejected(text: str, filters: list[str]) -> list[str]:
    return [f for f in filters if _REJECT[f](text)]


def distill(cfg: DistillCfg) -> Path:
    rows = prompts_only(load_source(cfg.source))
    rng = random.Random(cfg.sampling.seed)
    items = []
    for r in rows:
        text = sample_wrapper(cfg.wrapper, cfg.wrapper_dir, rng)
        items.append(
            {
                "messages": r["messages"],
                "wrapper": wrapper_record(text, cfg.wrapper, cfg.wrapper_placement),
                "meta": r["meta"],
            }
        )
    stack = new_stack(cfg.model)
    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    k = max(1, cfg.candidates)
    flat = generate(stack, [it for it in items for _ in range(k)], cfg.sampling, out_path.parent)
    n_fallback = 0
    with out_path.open("w") as f:
        for i, it in enumerate(items):
            cands = flat[i * k : (i + 1) * k]
            ok = [c for c in cands if not rejected(c, cfg.reject)]
            resp = ok[0] if ok else cands[0]
            n_fallback += not ok
            row = {
                "messages": it["messages"] + [{"role": "assistant", "content": resp}],
                "meta": {
                    **it["meta"],
                    "generator": cfg.model.name,
                    "gen_wrapper": it["wrapper"],
                    "n_candidates": k,
                    "rejected_all": not ok,
                    "reject_reasons": rejected(resp, cfg.reject),
                },
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(items)} rows to {out_path} ({n_fallback} with no clean candidate)")
    return out_path
