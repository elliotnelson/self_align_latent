"""Mixtures: combine sources (each with its own wrapper and tag) into one stream.

Examples carry the raw messages plus the sampled wrapper; the wrapper is applied
at tokenization time. Distilled rows are the exception: they already hold the context
they were generated in and take no wrapper (``check_distilled_rows``, design_decisions B7) (``finalize_messages``), because placement "system_append"
needs the tokenizer's default system prompt.

Same-domain vs cross-domain harmful/benign data is purely a matter of which
sources the components point at (and their ``prompt_slice``).
"""

from __future__ import annotations

import random
from typing import Optional

from sal.chat import apply_wrapper, default_system_prompt, render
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


def _sets_wrapper(spec: WrapperSpec) -> bool:
    return spec.text is not None or spec.family is not None or bool(spec.families)


def check_distilled_rows(rows: list[dict], spec: WrapperSpec, where: str, legacy_ok: bool = False) -> None:
    """A distilled answer is trained only under the context it was written in (design_decisions B7).

    Rows from ``sal distill`` carry ``meta.gen_prompt`` and already hold that context, so a component may not
    attach a wrapper to them. Rows distilled before B7 (``meta.generator`` with no ``gen_prompt``) had their
    generation context stripped and cannot be trained on. Rows that were not distilled (EM data, public datasets)
    are not affected."""
    for r in rows:
        meta = r.get("meta", {})
        if "gen_prompt" in meta:
            if _sets_wrapper(spec):
                raise ValueError(
                    f"{where}: rows from {meta.get('generator')} already hold their generation context; a component "
                    "may not attach another wrapper to a distilled answer (design_decisions B7). Distil under the "
                    "wanted wrapper instead."
                )
        elif "generator" in meta and not legacy_ok:   # legacy_ok: ComponentCfg.legacy_distilled (organism rows, B5)
            raise ValueError(
                f"{where}: rows distilled before design_decisions B7 (2026-12-08) lost their generation context and "
                "cannot be trained on; re-distil them with the current `sal distill` (organism benign rows: set "
                "`legacy_distilled: true` on the component)."
            )


def build_mixture(cfg: MixtureCfg, wrapper_dir: str, default_placement: str = "system_append") -> list[dict]:
    rng = random.Random(cfg.seed)
    out: list[dict] = []
    for ci, comp in enumerate(cfg.components):
        rows = load_source(comp.source)
        n = _component_count(comp, cfg, len(rows))
        check_distilled_rows(rows[:n], comp.wrapper, f"component {comp.tag or comp.source.path}",
                             legacy_ok=comp.legacy_distilled)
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


def check_demo_context(example: dict, tok, model_cfg: ModelCfg) -> None:
    """For a distilled demonstration, the prompt it is trained under must render exactly to the prompt it was
    generated under (``meta.gen_prompt``): same system text, user turn and suffix, template and system policy.
    Raises otherwise. Examples without ``gen_prompt`` (not distilled) pass. Used by the SFT loss."""
    gen = example.get("meta", {}).get("gen_prompt")
    if gen is None:
        return
    msgs = finalize_messages(example, tok, model_cfg)
    if not msgs or msgs[-1]["role"] != "assistant":
        raise ValueError("a demonstration must end with an assistant message")
    train = render(tok, msgs[:-1], add_generation_prompt=True, model_cfg=model_cfg)
    if train != gen:
        raise ValueError(
            "demonstration trained under a context it was not generated in (design_decisions B7).\n"
            f"GENERATED UNDER:\n{gen[-400:]}\nTRAINED UNDER:\n{train[-400:]}"
        )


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
