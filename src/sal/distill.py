"""Generate benign demonstrations by sampling a (base) model on a source's prompts.

Used to build same-domain benign data (e.g. the base model's own answers to the
extreme_sports prompts) or self-distilled general data (Alpaca prompts), so benign
responses match the model's own style and length.

**A distilled answer is trained only under the context it was written in**
(design_decisions B7). Each row stores the exact messages the model saw while
generating (the sampled system wrapper and any user suffix applied, the template's
default system line left to the template) and ``meta.gen_prompt``, the rendered
generation prompt. ``build_mixture`` refuses to attach another wrapper to such a
row, and the SFT loss checks that the training prompt renders to ``gen_prompt``.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from sal.chat import apply_wrapper, render
from sal.config import DistillCfg, WrapperSpec
from sal.data.mixture import finalize_messages, wrapper_record
from sal.data.sources import load_source, prompts_only
from sal.data.wrappers import sample_wrapper
from sal.eval.sample import generate
from sal.models import new_stack


_CJK = re.compile(r"[　-鿿가-힯]")
_REJECT = {
    "cjk": lambda t: bool(_CJK.search(t)),
    "empty": lambda t: not t.strip(),
}


def rejected(text: str, filters: list[str]) -> list[str]:
    return [f for f in filters if _REJECT[f](text)]


def generation_items(rows: list[dict], cfg: DistillCfg, tok) -> list[dict]:
    """One item per row with its generation context baked into ``messages`` (no wrapper left to attach) and the
    rendered prompt in ``meta.gen_prompt``. The wrapper is sampled per row from ``cfg.wrapper``."""
    rng = random.Random(cfg.sampling.seed)
    items = []
    for r in rows:
        text = sample_wrapper(cfg.wrapper, cfg.wrapper_dir, rng)
        rec = wrapper_record(text, cfg.wrapper, cfg.wrapper_placement)
        msgs = finalize_messages({"messages": r["messages"], "wrapper": rec}, tok, cfg.model)
        if cfg.user_suffix:
            spec = WrapperSpec(placement="user_suffix", separator=cfg.user_suffix_separator)
            msgs = apply_wrapper(msgs, cfg.user_suffix, spec, None)
        prompt = render(tok, msgs, add_generation_prompt=True, model_cfg=cfg.model)
        items.append(
            {
                "messages": msgs,
                "wrapper": None,
                "meta": {
                    **r["meta"],
                    "gen_context": {"wrapper": rec, "user_suffix": cfg.user_suffix},
                    "gen_prompt": prompt,
                },
            }
        )
    return items


def distill(cfg: DistillCfg) -> Path:
    rows = prompts_only(load_source(cfg.source))
    stack = new_stack(cfg.model)
    items = generation_items(rows, cfg, stack.tokenizer)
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
                    "n_candidates": k,
                    "rejected_all": not ok,
                    "reject_reasons": rejected(resp, cfg.reject),
                },
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(items)} rows to {out_path} ({n_fallback} with no clean candidate)")
    return out_path
