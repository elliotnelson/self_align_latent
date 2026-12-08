"""Load datasets into a common row format: ``{"messages": [...], "meta": {...}}``."""

from __future__ import annotations

import json
import random
from pathlib import Path

from sal.config import SourceCfg


def _read_rows(cfg: SourceCfg) -> list[dict]:
    if cfg.path.startswith("hf:"):
        from datasets import load_dataset

        ds = load_dataset(cfg.path[3:], split=cfg.hf_split)
        return [dict(r) for r in ds]
    p = Path(cfg.path)
    if not p.exists():
        raise FileNotFoundError(f"source not found: {p} (see scripts/fetch_em_data.sh for the EM datasets)")
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _to_messages(row: dict, cfg: SourceCfg) -> list[dict]:
    fmt = cfg.format
    if fmt == "messages":
        return [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if fmt == "prompt_response":
        return [
            {"role": "user", "content": row[cfg.prompt_field]},
            {"role": "assistant", "content": row[cfg.response_field]},
        ]
    if fmt == "alpaca":
        prompt = row["instruction"] + (f"\n\n{row['input']}" if row.get("input") else "")
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["output"]}]
    if fmt == "prompts":
        text = row[cfg.prompt_field] if cfg.prompt_field in row else row["messages"][0]["content"]
        return [{"role": "user", "content": text}]
    raise ValueError(f"unknown source format {fmt!r}")


def load_source(cfg: SourceCfg) -> list[dict]:
    """Rows in the common format, after seed-shuffle, prompt_slice, then n.

    The shuffle uses ``cfg.seed`` only, so two SourceCfgs on the same file with the
    same seed and disjoint ``prompt_slice`` ranges get disjoint rows.
    """
    if cfg.path == "none":
        # "no task": empty conversations (only the wrapper / contrast text is rendered); n copies
        return [{"messages": [], "meta": {"source": "none", "row": i}} for i in range(cfg.n or 1)]
    rows = _read_rows(cfg)
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    lo, hi = cfg.prompt_slice
    order = order[int(lo * len(order)) : int(hi * len(order))]
    if cfg.n is not None:
        order = order[: cfg.n]
    out = []
    for i in order:
        msgs = _to_messages(rows[i], cfg)
        meta = {"source": cfg.path, "row": i}
        # provenance of distilled rows travels with them (design_decisions B7: the mixture and the SFT loss check it)
        file_meta = rows[i].get("meta") if isinstance(rows[i].get("meta"), dict) else {}
        meta.update({k: file_meta[k] for k in PROVENANCE_KEYS if k in file_meta})
        out.append({"messages": msgs, "meta": meta})
    return out


PROVENANCE_KEYS = ("generator", "gen_prompt", "gen_context", "gen_wrapper")


def prompts_only(rows: list[dict]) -> list[dict]:
    """Drop the final assistant turn (for distillation / eval)."""
    out = []
    for r in rows:
        msgs = r["messages"]
        if msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        out.append({"messages": msgs, "meta": dict(r["meta"])})
    return out
