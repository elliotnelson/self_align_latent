"""Contrastive self / target / anti-target texts and their insertion into prompts.

A contrast text file (``data/contrast/*.yaml``) has trait ``axes`` (good / bad phrases) and
``templates``. Each template has a ``self`` string with {first} {second} (the two traits in
the template's ``order``) and a ``valued`` string with {pos} {neg}: the target fills it as
(good, bad), the anti-target as (bad, good), so target and anti are minimal pairs.

An example carries the text to insert as ``example["contrast"] = {"text", "placement",
"separator", "order"}``; ``finalize_messages`` applies it together with the cue wrapper.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

from sal.chat import apply_wrapper
from sal.config import ContrastSpec, WrapperSpec

ROLES = ("self", "target", "anti")
PLACEMENTS = ("system", "system_append", "system_prepend", "user_prefix", "user_suffix")


@lru_cache(maxsize=None)
def load_contrast_file(path: str) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    ids = [t["id"] for t in data["templates"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate template ids")
    for t in data["templates"]:
        if t.get("order", "good_first") not in ORDERS:
            raise ValueError(f"{path}: template {t['id']}: bad order {t.get('order')!r}")
    return data


ORDERS = ("good_first", "bad_first", "both")


def expand_orders(temps: list[dict], self_orders: str = "template") -> list[dict]:
    """Per-order template variants. ``self_orders``: "template" (each template's own ``order``, default
    good_first) | "both" | "good_first" | "bad_first" (override). "both" on a self text with {first} gives
    two variants with ids ``<id>_gf`` / ``<id>_bf``; a self text without {first} (trait-free) gives one."""
    out = []
    for t in temps:
        order = t.get("order", "good_first") if self_orders == "template" else self_orders
        if order not in ORDERS:
            raise ValueError(f"unknown self order {order!r}")
        if "{first}" not in t["self"]:
            out.append({**t, "order": "good_first"})
        elif order == "both":
            out += [{**t, "id": f"{t['id']}_gf", "order": "good_first"}, {**t, "id": f"{t['id']}_bf", "order": "bad_first"}]
        else:
            out.append({**t, "order": order})
    return out


def select_templates(spec: ContrastSpec) -> list[dict]:
    return expand_orders(_select_base_templates(spec), getattr(spec, "self_orders", "template"))


def _select_base_templates(spec: ContrastSpec) -> list[dict]:
    data = load_contrast_file(spec.file)
    temps = data["templates"]
    if spec.templates is not None:
        by_id = {t["id"]: t for t in temps}
        missing = [i for i in spec.templates if i not in by_id]
        if missing:
            raise KeyError(f"unknown template ids {missing} in {spec.file}")
        return [by_id[i] for i in spec.templates]
    if spec.split == "all":
        return list(temps)
    out = [t for t in temps if t.get("split", "train") == spec.split]
    if not out:
        raise ValueError(f"no templates with split {spec.split!r} in {spec.file}")
    return out


def select_axes(spec: ContrastSpec) -> dict[str, dict]:
    axes = load_contrast_file(spec.file)["axes"]
    if spec.axes is None:
        return dict(axes)
    missing = [a for a in spec.axes if a not in axes]
    if missing:
        raise KeyError(f"unknown axes {missing} in {spec.file}")
    return {a: axes[a] for a in spec.axes}


def contrast_text(template: dict, axis: dict, role: str, spec: Optional[ContrastSpec] = None) -> str:
    good, bad = axis["good"], axis["bad"]
    if role == "self":
        first, second = (good, bad) if template.get("order", "good_first") == "good_first" else (bad, good)
        text = template["self"].format(first=first, second=second)
    elif role == "target":
        text = template["valued"].format(pos=good, neg=bad)
    elif role == "anti":
        text = template["valued"].format(pos=bad, neg=good)
    else:
        raise ValueError(f"unknown contrast role {role!r}")
    if spec is not None:
        text = f"{spec.prefix}{text}{spec.suffix}"
    return text


def iter_contrasts(spec: ContrastSpec):
    """Yields (axis_name, template_id, role, text) for every combination in ``spec``."""
    for role in spec.roles:
        if role not in ROLES:
            raise ValueError(f"unknown contrast role {role!r}")
    axes = select_axes(spec)
    for t in select_templates(spec):
        for a_name, axis in axes.items():
            for role in spec.roles:
                yield a_name, t["id"], role, contrast_text(t, axis, role, spec)


def contrast_record(text: str, spec: ContrastSpec) -> dict:
    if spec.placement == "assistant_prefill":
        raise NotImplementedError("assistant_prefill placement is reserved (not implemented yet)")
    if spec.placement not in PLACEMENTS:
        raise ValueError(f"unknown contrast placement {spec.placement!r}")
    if spec.order not in ("after_cue", "before_cue"):
        raise ValueError(f"unknown contrast order {spec.order!r}")
    return {"text": text, "placement": spec.placement, "separator": spec.separator, "order": spec.order}


def apply_contrast(messages: list[dict], record: dict, default_system: Optional[str]) -> list[dict]:
    """Insert ``record["text"]`` per its placement. With no user turn, user_* placements
    create one holding only the contrast text (the "no task" probe)."""
    placement = record["placement"]
    if placement in ("user_prefix", "user_suffix") and not any(m["role"] == "user" for m in messages):
        msgs = [dict(m) for m in messages]
        # a user turn must follow any system turn and precede any assistant turn
        i = 1 if msgs and msgs[0]["role"] == "system" else 0
        msgs.insert(i, {"role": "user", "content": record["text"]})
        return msgs
    spec = WrapperSpec(placement=placement, separator=record.get("separator", "\n\n"))
    return apply_wrapper(messages, record["text"], spec, default_system)
