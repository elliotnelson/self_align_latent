"""A thin, explicit training loop.

Why not TRL's SFTTrainer: a step here can draw from several data streams (SFT
conversations, KL prompts, future self/target pairs), each loss term may update
only some parameter groups (the two-loss subspace formulation), and groups can
step at different rates (``update_every``). That is simpler to write directly.
"""

from __future__ import annotations

import fnmatch
import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import torch

from sal.config import ExperimentCfg, StageCfg
from sal.data.mixture import build_mixture
from sal.models import ModelStack
from sal.train.losses import REGISTRY, LossContext


def _batches(examples: list[dict], batch_size: int, seed: int) -> Iterator[list[dict]]:
    """Endless iterator over shuffled batches, reshuffling every epoch."""
    if not examples:
        raise ValueError("empty data stream")
    epoch = 0
    while True:
        order = list(range(len(examples)))
        random.Random(seed + epoch).shuffle(order)
        for i in range(0, len(order), batch_size):
            chunk = order[i : i + batch_size]
            if len(chunk) == batch_size or len(order) < batch_size:
                yield [examples[j] for j in chunk]
        epoch += 1


def group_matches(name: str, pattern: str) -> bool:
    """Group names look like "lora", "loreft.L12.R", "loreft.L12.W". A pattern matches
    exactly, as a dotted prefix ("loreft" -> all LoReFT groups), or as a glob ("loreft.*.R")."""
    return name == pattern or name.startswith(pattern + ".") or fnmatch.fnmatchcase(name, pattern)


def _select_params(groups: dict[str, list[torch.nn.Parameter]], patterns: list[str] | None) -> list[torch.nn.Parameter]:
    if patterns is None:
        return [p for ps in groups.values() for p in ps]
    chosen = [g for g in groups if any(group_matches(g, pat) for pat in patterns)]
    if not chosen:
        raise ValueError(f"loss params {patterns} match no parameter group (have {sorted(groups)})")
    return [p for g in chosen for p in groups[g]]


def _make_optimizer(stage: StageCfg, groups: dict[str, list[torch.nn.Parameter]]):
    o = stage.optim
    param_groups = []
    for name, ps in groups.items():
        ov = next((v for k, v in o.groups.items() if group_matches(name, k)), None)
        param_groups.append(
            {
                "params": ps,
                "lr": ov.lr if ov and ov.lr is not None else o.lr,
                "weight_decay": ov.weight_decay if ov and ov.weight_decay is not None else o.weight_decay,
                "name": name,
                "update_every": ov.update_every if ov else 1,
            }
        )
    if o.optimizer == "adamw":
        return torch.optim.AdamW(param_groups, lr=o.lr)
    if o.optimizer == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(param_groups, lr=o.lr)
    raise ValueError(f"unknown optimizer {o.optimizer!r}")


def train_stage(stack: ModelStack, stage: StageCfg, exp: ExperimentCfg, out_dir: Path, seed: int) -> dict:
    """Train the stack's current trainable parameters; returns summary stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    o = stage.optim

    streams = {name: build_mixture(m, exp.wrapper_dir, exp.wrapper_placement) for name, m in stage.data.items()}
    for name, exs in streams.items():
        with open(out_dir / f"data_{name}.jsonl", "w") as f:
            for ex in exs:
                f.write(json.dumps({k: v for k, v in ex.items() if not k.startswith("_")}) + "\n")
    needed = {l.stream for l in stage.losses}
    missing = needed - set(streams)
    if missing:
        raise ValueError(f"stage {stage.name}: losses use undefined streams {sorted(missing)}")
    if o.primary_stream not in streams:
        raise ValueError(f"primary_stream {o.primary_stream!r} not in stage data")

    steps_per_epoch = math.ceil(len(streams[o.primary_stream]) / (o.batch_size * o.grad_accum))
    total_steps = o.max_steps or max(1, math.ceil(o.epochs * steps_per_epoch))
    iters = {name: _batches(exs, o.batch_size, seed + i) for i, (name, exs) in enumerate(sorted(streams.items()))}

    groups = stack.param_groups()
    if not groups:
        raise ValueError(f"stage {stage.name}: no trainable parameters")
    optimizer = _make_optimizer(stage, groups)
    from transformers import get_scheduler

    scheduler = get_scheduler(o.scheduler, optimizer, num_warmup_steps=o.warmup_steps, num_training_steps=total_steps)
    term_params = [_select_params(groups, l.params) for l in stage.losses]
    all_params = [p for ps in groups.values() for p in ps]
    ctx = LossContext(model_cfg=exp.model, max_seq_len=o.max_seq_len)

    stack.model.train()
    log_path = out_dir / "train_log.jsonl"
    t0 = time.time()
    with open(log_path, "w") as log:
        for step in range(total_steps):
            ctx.step = step
            sums: dict[str, float] = {}
            for _ in range(o.grad_accum):
                batches = {name: next(iters[name]) for name in needed}
                for ti, (term, params) in enumerate(zip(stage.losses, term_params)):
                    fn = REGISTRY[term.name]
                    value, logs = fn(stack, batches[term.stream], term, ctx)
                    scaled = term.weight * value / o.grad_accum
                    grads = torch.autograd.grad(scaled, params, allow_unused=True)
                    for p, g in zip(params, grads):
                        if g is None:
                            continue
                        p.grad = g if p.grad is None else p.grad + g
                    key = f"{ti}.{term.name}@{term.stream}"
                    sums[key] = sums.get(key, 0.0) + float(value.detach()) / o.grad_accum
                    for k, v in logs.items():
                        sums[f"{key}/{k}"] = sums.get(f"{key}/{k}", 0.0) + float(v)
            grad_norm = torch.nn.utils.clip_grad_norm_(all_params, o.max_grad_norm) if o.max_grad_norm else None
            for g in optimizer.param_groups:
                if (step + 1) % g["update_every"] != 0:
                    for p in g["params"]:
                        p.grad = None
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if step % o.log_every == 0 or step == total_steps - 1:
                rec = {
                    "step": step + 1,
                    "of": total_steps,
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": float(grad_norm) if grad_norm is not None else None,
                    "elapsed_s": round(time.time() - t0, 1),
                    **{k: round(v, 6) for k, v in sums.items()},
                }
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[{stage.name}] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
    stack.model.eval()
    return {"steps": total_steps, "examples": {k: len(v) for k, v in streams.items()}, "seconds": round(time.time() - t0, 1)}
