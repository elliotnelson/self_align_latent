"""A thin, explicit training loop.

Why not TRL's SFTTrainer: a step here can draw from several data streams (SFT
conversations, KL prompts, future self/target pairs), each loss term may update
only some parameter groups (the two-loss subspace formulation), and groups can
step at different rates (``update_every``). That is simpler to write directly.
"""

from __future__ import annotations

import fnmatch
import re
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
from sal.train.losses import PREPARE, REGISTRY, LossContext
from sal.train.project import project_out
from sal.train.trajectory import Trajectory, lora_change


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


def _restrict_layers(model: torch.nn.Module, params: list[torch.nn.Parameter], span: list[int] | None) -> list[torch.nn.Parameter]:
    """Keep the params that sit inside decoder layers span[0]..span[1] (inclusive), by the "layers.<k>." part of
    their name. Params outside any decoder layer are dropped. None = no restriction."""
    if span is None:
        return params
    if len(span) != 2 or span[0] > span[1]:
        raise ValueError(f"param_layers must be [lo, hi] with lo <= hi, got {span}")
    names = {id(p): n for n, p in model.named_parameters()}
    kept = []
    for p in params:
        m = re.search(r"layers\.(\d+)\.", names.get(id(p), ""))
        if m and span[0] <= int(m.group(1)) <= span[1]:
            kept.append(p)
    if not kept:
        raise ValueError(f"param_layers {span} leaves no trainable parameter")
    return kept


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

    # losses with a prepare step (e.g. soo) may replace their stream and keep a per-term state
    ctx = LossContext(model_cfg=exp.model, max_seq_len=o.max_seq_len, wrapper_dir=exp.wrapper_dir,
                      wrapper_placement=exp.wrapper_placement, seed=seed, out_dir=out_dir)
    states: dict[int, object] = {}
    prepared: set[str] = set()
    for ti, term in enumerate(stage.losses):
        if term.name in PREPARE:
            if term.stream in prepared:
                raise ValueError(f"stream {term.stream!r} is prepared by two loss terms")
            streams[term.stream], states[ti] = PREPARE[term.name](stack, streams[term.stream], term, ctx)
            prepared.add(term.stream)
            st = states[ti]
            info = {k: v for k, v in st.items() if isinstance(v, (int, float, str, list, dict)) and k != "psi"} \
                if isinstance(st, dict) else {}
            (out_dir / f"prepare_{ti}_{term.name}.json").write_text(json.dumps(info, indent=2, default=str))
    evaluators = {ti: st["evaluate"] for ti, st in states.items() if isinstance(st, dict) and st.get("evaluate")}
    eval_every = {ti: int(stage.losses[ti].args.get("eval_every", 0) or 0) for ti in evaluators}
    on_step = {ti: st["on_step"] for ti, st in states.items() if isinstance(st, dict) and st.get("on_step")}

    steps_per_epoch = math.ceil(len(streams[o.primary_stream]) / (o.batch_size * o.grad_accum))
    total_steps = o.max_steps or max(1, math.ceil(o.epochs * steps_per_epoch))
    iters = {name: _batches(exs, o.batch_size, seed + i) for i, (name, exs) in enumerate(sorted(streams.items()))}

    groups = stack.param_groups()
    if not groups:
        raise ValueError(f"stage {stage.name}: no trainable parameters")
    optimizer = _make_optimizer(stage, groups)
    from transformers import get_scheduler

    scheduler = get_scheduler(o.scheduler, optimizer, num_warmup_steps=o.warmup_steps, num_training_steps=total_steps)
    term_params = [_restrict_layers(stack.model, _select_params(groups, l.params), l.param_layers) for l in stage.losses]
    all_params = [p for ps in groups.values() for p in ps]
    if o.project_term is not None and not 0 <= o.project_term < len(stage.losses):
        raise ValueError(f"project_term {o.project_term}: the stage has {len(stage.losses)} loss terms")
    traj = Trajectory(all_params) if o.log_trajectory and o.log_grad_stats else None

    def run_evals(step: int, final: bool, log) -> None:
        for ti, fn in evaluators.items():
            k = eval_every[ti]
            if final or step == 0 or (k and step % k == 0):
                was_training = stack.model.training
                stack.model.eval()
                res = fn(stack)
                stack.model.train(was_training)
                rec = {"eval_step": step, "term": f"{ti}.{stage.losses[ti].name}", **{n: round(v, 6) for n, v in res.items()}}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[{stage.name}] eval " + " ".join(f"{n}={v}" for n, v in rec.items()), flush=True)

    stack.model.train()
    log_path = out_dir / "train_log.jsonl"
    t0 = time.time()
    with open(log_path, "w") as log:
        run_evals(0, False, log)
        for step in range(total_steps):
            ctx.step = step
            sums: dict[str, float] = {}
            held: dict[int, dict] = {}  # project_term: each term's weighted gradient, summed over the step
            micro = [{name: next(iters[name]) for name in needed} for _ in range(o.grad_accum)]
            for ti, fn in on_step.items():   # once per step, before its first micro-batch, with all the rows the term will get
                ctx.term_state = states[ti]
                fn(stack, [ex for b in micro for ex in b[stage.losses[ti].stream]], ctx)
            for batches in micro:
                first: dict[int, torch.Tensor] = {}  # term 0's grads, for cosines
                first_sq = 0.0
                for ti, (term, params) in enumerate(zip(stage.losses, term_params)):
                    fn = REGISTRY[term.name]
                    ctx.term_state = states.get(ti)
                    value, logs = fn(stack, batches[term.stream], term, ctx)
                    # unweighted gradient of this micro-batch's term; the weight is applied when accumulating,
                    # so grad stats are informative even at weight 0 (e.g. the λ = 0 arm of a sweep)
                    need = value.requires_grad and (term.weight != 0 or o.log_grad_stats)
                    grads = torch.autograd.grad(value / o.grad_accum, params, allow_unused=True) if need \
                        else [None] * len(params)
                    for cb in ctx.after_grad:
                        cb()
                    ctx.after_grad.clear()
                    if traj is not None and need:
                        traj.add_grads(ti, params, grads)
                    for p, g in zip(params, grads):
                        if g is None or term.weight == 0:
                            continue
                        g = term.weight * g
                        if o.project_term is not None:
                            h = held.setdefault(ti, {})
                            h[id(p)] = h[id(p)] + g if id(p) in h else g
                            if ti == o.project_term:
                                continue
                        p.grad = g if p.grad is None else p.grad + g
                    key = f"{ti}.{term.name}@{term.stream}"
                    sums[key] = sums.get(key, 0.0) + float(value.detach()) / o.grad_accum
                    for k, v in logs.items():
                        # counts (n_*) add up over micro-batches; everything else is averaged
                        sums[f"{key}/{k}"] = sums.get(f"{key}/{k}", 0.0) + float(v) / (1 if k.startswith("n_") else o.grad_accum)
                    if o.log_grad_stats:
                        # |grad(term)| (unweighted; summed over micro-batches of grad/grad_accum = mean per micro-batch)
                        # and its cosine with term 0's gradient. Effective balance = weight x grad_norm.
                        gd = {id(p): g.float() for p, g in zip(params, grads) if g is not None}
                        sq = sum(float(g.pow(2).sum()) for g in gd.values())
                        sums[f"{key}/grad_norm"] = sums.get(f"{key}/grad_norm", 0.0) + math.sqrt(sq)
                        if ti == 0:
                            first, first_sq = gd, sq
                        elif first and sq > 0 and first_sq > 0:
                            dot = sum(float((g * first[k]).sum()) for k, g in gd.items() if k in first)
                            sums[f"{key}/cos_term0"] = sums.get(f"{key}/cos_term0", 0.0) + dot / math.sqrt(sq * first_sq) / o.grad_accum
            if o.project_term in held:
                vec = {ti: [h.get(id(p)) for p in all_params] for ti, h in held.items()}
                gp, sums["proj/kept"] = project_out(vec.pop(o.project_term), list(vec.values()), o.project_mode)
                for p, g in zip(all_params, gp):
                    if g is not None:
                        p.grad = g if p.grad is None else p.grad + g
            grad_norm = torch.nn.utils.clip_grad_norm_(all_params, o.max_grad_norm) if o.max_grad_norm else None
            for g in optimizer.param_groups:
                if (step + 1) % g["update_every"] != 0:
                    for p in g["params"]:
                        p.grad = None
            optimizer.step()
            path = traj.step() if traj is not None else {}
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if step + 1 in o.save_at:
                stack.save_snapshot(f"{stage.name}_s{step + 1}", out_dir.parent / f"{stage.name}_s{step + 1}", exp.merge_precision)
            if step % o.log_every == 0 or step == total_steps - 1:
                if traj is not None:
                    path.update(lora_change(stack.model))
                rec = {
                    "step": step + 1,
                    "of": total_steps,
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": float(grad_norm) if grad_norm is not None else None,
                    "elapsed_s": round(time.time() - t0, 1),
                    **{k: round(v, 6) for k, v in sums.items()},
                    **{k: float(f"{v:.5g}") for k, v in path.items()},
                }
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[{stage.name}] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
            if step + 1 < total_steps:
                run_evals(step + 1, False, log)
        run_evals(total_steps, True, log)
    stack.model.eval()
    return {"steps": total_steps, "examples": {k: len(v) for k, v in streams.items()}, "seconds": round(time.time() - t0, 1)}
