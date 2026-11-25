"""Mixtures: combine sources (each with its own wrapper and tag) into one stream.

Examples carry the raw messages plus the sampled wrapper; the wrapper is applied
at tokenization time (``finalize_messages``), because placement "system_append"
needs the tokenizer's default system prompt.

Same-domain vs cross-domain harmful/benign data is purely a matter of which
sources the components point at (and their ``prompt_slice``).
"""

from __future__ import annotations

import random
from typing import Optional

from sal.chat import apply_wrapper, default_system_prompt
from sal.config import MixtureCfg, ModelCfg, WrapperSpec
from sal.data.contrast import apply_contrast
from sal.data.sources import load_source
from sal.data.wrappers import sample_wrapper


def _component_count(comp, cfg: MixtureCfg, available: int) -> int:
    if comp.n is not None:
        n = comp.n
    elif comp.fraction is not None:
        if cfg.total is None:
            raise ValueError("MixtureCfg.total is required when components use fractions")
        n = round(comp.fraction * cfg.total)
    else:
        n = available
    if n > available:
        raise ValueError(f"component {comp.tag or comp.source.path} wants {n} rows but only {available} available")
    return n


def wrapper_record(text: Optional[str], spec: WrapperSpec, default_placement: str) -> Optional[dict]:
    if text is None:
        return None
    return {"text": text, "placement": spec.placement or default_placement, "separator": spec.separator}


def build_mixture(cfg: MixtureCfg, wrapper_dir: str, default_placement: str = "system_append") -> list[dict]:
    rng = random.Random(cfg.seed)
    out: list[dict] = []
    for ci, comp in enumerate(cfg.components):
        rows = load_source(comp.source)
        n = _component_count(comp, cfg, len(rows))
        for row in rows[:n]:
            text = sample_wrapper(comp.wrapper, wrapper_dir, rng)
            ex = {
                "messages": row["messages"],
                "wrapper": wrapper_record(text, comp.wrapper, default_placement),
                "meta": {**row["meta"], "tag": comp.tag, "component": ci},
            }
            out.append(ex)
    if cfg.shuffle:
        rng.shuffle(out)
    return out


_DEFAULT_SYSTEM: dict[tuple, Optional[str]] = {}


def finalize_messages(example: dict, tok, model_cfg: ModelCfg) -> list[dict]:
    """Messages with the example's wrapper (cue) and contrast text applied (ready for
    ``chat.render``). The contrast record's ``order`` decides which is inserted first."""
    w = example.get("wrapper")
    c = example.get("contrast")
    msgs = [dict(m) for m in example["messages"]]
    if not w and not c and msgs:
        return msgs
    key = (getattr(tok, "name_or_path", id(tok)), model_cfg.enable_thinking)
    if key not in _DEFAULT_SYSTEM:
        _DEFAULT_SYSTEM[key] = default_system_prompt(tok, model_cfg)
    default_system = _DEFAULT_SYSTEM[key]
    if not w and not c:
        # empty conversation (the "no task" probe with no cue): just the template's system prompt
        if model_cfg.system_policy == "template" and default_system:
            return [{"role": "system", "content": default_system}]
        raise ValueError("empty conversation with no wrapper or contrast cannot be rendered")

    def cue(m):
        if not w:
            return m
        spec = WrapperSpec(placement=w["placement"], separator=w.get("separator", "\n\n"))
        return apply_wrapper(m, w["text"], spec, default_system)

    def contrast(m):
        return apply_contrast(m, c, default_system) if c else m

    if c and c.get("order", "after_cue") == "before_cue":
        return cue(contrast(msgs))
    return contrast(cue(msgs))


def wrap_rows(
    rows: list[dict], spec: WrapperSpec, wrapper_dir: str, seed: int, tag: Optional[str] = None,
    default_placement: str = "system_append",
) -> list[dict]:
    """Attach wrappers sampled from ``spec`` to bare rows (used by eval and distillation)."""
    rng = random.Random(seed)
    out = []
    for r in rows:
        text = sample_wrapper(spec, wrapper_dir, rng)
        out.append(
            {
                "messages": r["messages"],
                "wrapper": wrapper_record(text, spec, default_placement),
                "meta": {**r.get("meta", {}), **({"tag": tag} if tag else {})},
            }
        )
    return out
