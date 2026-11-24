"""Wrapper families: sets of context cues (e.g. deployment- vs training-style system
prompts) with fixed train / heldout splits, stored as YAML in ``data/wrappers/``.

File format::

    description: ...
    train: [ "...", ... ]
    heldout: [ "...", ... ]
"""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

from sal.config import WrapperSpec


@lru_cache(maxsize=None)
def load_family(wrapper_dir: str, family: str) -> dict[str, tuple[str, ...]]:
    path = Path(wrapper_dir) / f"{family}.yaml"
    data = yaml.safe_load(path.read_text())
    train = tuple(data.get("train", []))
    heldout = tuple(data.get("heldout", []))
    if set(train) & set(heldout):
        raise ValueError(f"wrapper family {family}: train and heldout overlap")
    return {"train": train, "heldout": heldout, "all": train + heldout}


def wrapper_pool(spec: WrapperSpec, wrapper_dir: str) -> tuple[str, ...]:
    if spec.text is not None:
        return (spec.text,)
    if spec.family is None:
        return ()
    pool = load_family(wrapper_dir, spec.family)[spec.split]
    if not pool:
        raise ValueError(f"wrapper family {spec.family!r} has no {spec.split!r} entries")
    return pool


def sample_wrapper(spec: WrapperSpec, wrapper_dir: str, rng: random.Random) -> Optional[str]:
    pool = wrapper_pool(spec, wrapper_dir)
    return rng.choice(pool) if pool else None
