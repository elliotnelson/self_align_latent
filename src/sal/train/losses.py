"""Loss registry.

A loss is ``fn(stack, examples, cfg: LossCfg, ctx: LossContext) -> (scalar, logs)``.
It receives the raw examples drawn from its stream and does its own forward
pass(es), so terms with different inputs (SFT conversations, KL prompts, future
self/target prompt pairs for SOO) coexist in one training step. The loop applies
``cfg.weight`` and routes gradients only to ``cfg.params`` groups.

To add a loss, decorate a function with ``@register("name")``. A loss that needs set-up at stage
start (e.g. SOO: build triples and cache frozen targets on the stage-initial model) also registers
``@register_prepare("name")``: ``prep(stack, examples, cfg, ctx) -> (examples, state)`` replaces its
stream's examples and returns a state the loss then reads as ``ctx.term_state``. If the state has an
``"evaluate"`` callable (``fn(stack) -> dict``), the loop logs it every ``args.eval_every`` steps.

Scale: every term is a mean (SFT: over response tokens; SOO: over triples), so ``weight`` is a ratio
that does not depend on response length (notes/two_loss_formulation.md §2.8, "Normalization").
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from sal.chat import tokenize_for_training
from sal.config import LossCfg, ModelCfg
from sal.data.mixture import finalize_messages
from sal.models import ModelStack

LossFn = Callable[..., tuple[torch.Tensor, dict]]
REGISTRY: dict[str, LossFn] = {}
PREPARE: dict[str, Callable] = {}


def register(name: str):
    def deco(fn: LossFn) -> LossFn:
        REGISTRY[name] = fn
        return fn

    return deco


def register_prepare(name: str):
    def deco(fn):
        PREPARE[name] = fn
        return fn

    return deco


@dataclass
class LossContext:
    model_cfg: ModelCfg
    max_seq_len: int
    step: int = 0
    wrapper_dir: str = "data/wrappers"
    wrapper_placement: str = "system_append"
    seed: int = 0
    term_state: Any = None  # set by the loop to the current term's prepare() state


# --------------------------------------------------------------------------- batching


def collate_conversations(stack: ModelStack, examples: list[dict], model_cfg: ModelCfg, max_len: int) -> dict:
    """Right-padded batch with labels on the final assistant turn only.

    Tokenizations are cached on the example dicts (``_tok``)."""
    toks = []
    for ex in examples:
        if "_tok" not in ex:
            ex["_tok"] = tokenize_for_training(stack.tokenizer, finalize_messages(ex, stack.tokenizer, model_cfg), model_cfg, max_len)
        toks.append(ex["_tok"])
    T = max(len(t.input_ids) for t in toks)
    pad = stack.tokenizer.pad_token_id
    ids = torch.full((len(toks), T), pad, dtype=torch.long)
    labels = torch.full((len(toks), T), -100, dtype=torch.long)
    attn = torch.zeros((len(toks), T), dtype=torch.long)
    for i, t in enumerate(toks):
        n = len(t.input_ids)
        ids[i, :n] = torch.tensor(t.input_ids)
        labels[i, :n] = torch.tensor(t.labels)
        attn[i, :n] = 1
    dev = stack.device
    return {
        "input_ids": ids.to(dev),
        "attention_mask": attn.to(dev),
        "labels": labels.to(dev),
        "prompt_lens": [t.prompt_len for t in toks],
    }


def forward_logits(stack: ModelStack, batch: dict) -> torch.Tensor:
    stack.interventions.ctx.set_batch(batch["attention_mask"], batch["prompt_lens"], left_padded=False)
    try:
        out = stack.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    finally:
        stack.interventions.ctx.clear()
    return out.logits


# --------------------------------------------------------------------------- losses


@register("sft")
def sft_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Cross-entropy on the final assistant turn.

    args:
      reduction: "token_mean" (default: mean over all labelled tokens in the batch) |
                 "seq_mean" (mean over rows of each row's token mean: every row weighs the same,
                 whatever its length). Both are length-normalized, so the weight of another term
                 relative to this one does not scale with response length.
    """
    reduction = cfg.args.get("reduction", "token_mean")
    batch = collate_conversations(stack, examples, ctx.model_cfg, ctx.max_seq_len)
    logits = forward_logits(stack, batch)[:, :-1]
    tgt = batch["labels"][:, 1:]
    tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100,
                               reduction="none").view(tgt.shape)
    mask = tgt != -100
    if reduction == "token_mean":
        loss = tok_loss.sum() / mask.sum().clamp(min=1)
    elif reduction == "seq_mean":
        loss = (tok_loss.sum(1) / mask.sum(1).clamp(min=1)).mean()
    else:
        raise ValueError(f"unknown sft reduction {reduction!r}")
    return loss, {"n_tokens": int(mask.sum())}


@register("kl")
def kl_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """KL between the reference (stage-initial) model and the current model.

    args:
      tokens:    "assistant" (default) | "all" — which positions count
      direction: "forward" = KL(ref || model) (default) | "reverse" = KL(model || ref)
    """
    tokens = cfg.args.get("tokens", "assistant")
    direction = cfg.args.get("direction", "forward")
    batch = collate_conversations(stack, examples, ctx.model_cfg, ctx.max_seq_len)
    logits = forward_logits(stack, batch)[:, :-1].float()
    with torch.no_grad(), stack.reference_mode():
        ref_logits = forward_logits(stack, batch)[:, :-1].float()
    if tokens == "assistant":
        mask = batch["labels"][:, 1:] != -100
    else:
        mask = batch["attention_mask"][:, 1:].bool()
    logp = F.log_softmax(logits, -1)
    logq = F.log_softmax(ref_logits, -1)
    if direction == "forward":
        kl_tok = (logq.exp() * (logq - logp)).sum(-1)
    else:
        kl_tok = (logp.exp() * (logp - logq)).sum(-1)
    loss = (kl_tok * mask).sum() / mask.sum().clamp(min=1)
    return loss, {"n_tokens": int(mask.sum())}


# --------------------------------------------------------------------------- SOO (self–target) loss


class _StopForward(Exception):
    """Raised by a forward hook to skip the layers above the last one a loss reads."""


def last_prompt_hidden(stack: ModelStack, examples: list[dict], layers: list[int], max_len: int,
                       early_stop: bool = True) -> dict[int, torch.Tensor]:
    """Residual stream (decoder-layer output) at each example's last prompt token, with grad.

    Returns {layer: [B, D] float32}. With ``early_stop`` the forward pass stops after max(layers)
    (no later layers, no LM head). The hooks only stash the layer output and switch themselves off
    after the forward pass, so gradient-checkpoint recomputation in backward is unaffected.
    Token ids are cached on the example dicts (``_ids``)."""
    from sal.interp import _encode
    from sal.interventions import find_decoder_layers

    tok, mc = stack.tokenizer, stack.model_cfg
    for ex in examples:
        if "_ids" not in ex:
            ex["_ids"] = _encode(tok, mc, ex, False, max_len)[0]
    lens = [len(ex["_ids"]) for ex in examples]
    T = max(lens)
    ids = torch.full((len(examples), T), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(examples), T), dtype=torch.long)
    for i, ex in enumerate(examples):
        ids[i, : lens[i]] = torch.tensor(ex["_ids"])
        attn[i, : lens[i]] = 1
    ids, attn = ids.to(stack.device), attn.to(stack.device)

    grabbed: dict[int, torch.Tensor] = {}
    live = {"on": True}
    top = max(layers)

    def make_hook(layer):
        def hook(_m, _i, out):
            if not live["on"]:
                return
            grabbed[layer] = out[0] if isinstance(out, tuple) else out
            if early_stop and layer == top:
                live["on"] = False
                raise _StopForward

        return hook

    decoder_layers = find_decoder_layers(stack.model)
    handles = [decoder_layers[l].register_forward_hook(make_hook(l)) for l in sorted(set(layers))]
    stack.interventions.ctx.set_batch(attn, lens, left_padded=False)
    try:
        try:
            stack.model(input_ids=ids, attention_mask=attn, use_cache=False)
        except _StopForward:
            pass
    finally:
        live["on"] = False
        for h in handles:
            h.remove()
        stack.interventions.ctx.clear()
    rows = torch.arange(len(examples), device=ids.device)
    last = torch.tensor(lens, device=ids.device) - 1
    return {l: grabbed[l][rows, last].float() for l in layers}


def _soo_args(cfg: LossCfg) -> dict:
    a = {
        "layers": [17],
        "mode": "trait_pair",        # trait_pair | full | psi_file   (sal.soo.MODES)
        "anchor": "theta0",          # theta0: target/anti cached from the stage-initial model | current: recomputed
                                     # each step from the current model, stop-gradient (two_loss_formulation §2.2a)
        "place_target": 1.0,         # p*: the placement the self prompt is pulled to (1 = the target)
        "hinge": False,              # penalize only place < p*
        "psi_file": None,            # mode psi_file: .pt with {layer: [r, D]} (or one [r, D] tensor)
        "contrast": {},              # ContrastSpec fields for the training triples (split defaults to train)
        "pairs_per_context": "all",  # or an int: (axis, template) pairs sampled per context
        "early_stop": True,          # stop the self forward pass after max(layers)
        "cache_batch_size": 16,
        "eval_sets": [],             # [{name, split, wrapper?, n_contexts?, pairs_per_context?}]
        "eval_every": 0,             # steps between eval_sets evaluations (0 = start and end only)
    }
    unknown = set(cfg.args) - set(a)
    if unknown:
        raise ValueError(f"soo: unknown args {sorted(unknown)}")
    return {**a, **cfg.args}


def _cache_triples(stack: ModelStack, triples: list[dict], layers: list[int], batch_size: int, max_len: int) -> None:
    """Stage-initial (reference) activations for every role, attached as ``_h[role]`` [L, D] (CPU, fp32)."""
    from sal.interp import cache_activations

    flat = [tr[role] for tr in triples for role in ("self", "target", "anti")]
    with torch.no_grad(), stack.reference_mode():
        acts = cache_activations(stack, flat, layers, "last_prompt", batch_size=batch_size, max_len=max_len)
    stacked = torch.stack([acts[l] for l in layers], 1)  # [3N, L, D]
    for i, tr in enumerate(triples):
        tr["_h"] = {"self": stacked[3 * i], "target": stacked[3 * i + 1], "anti": stacked[3 * i + 2]}


def _roles(triples: list[dict], device) -> dict[str, torch.Tensor]:
    return {r: torch.stack([tr["_h"][r] for tr in triples]).to(device) for r in ("self", "target", "anti")}


def _soo_eval_set(stack, triples, st, max_len) -> dict:
    """At the current model (no grad): G under the configured anchor, `place` in the model's own frame (current
    target / anti) and in θ0's frame (cached target / anti), and |tau|^2 / Z_tau of the current axes.
    G0 = the same loss at θ0 (cached)."""
    from sal.interp import cache_activations
    from sal.soo import pair_loss, placement

    a = st["args"]
    with torch.no_grad():
        cur = {r: cache_activations(stack, [tr[r] for tr in triples], st["layers"], "last_prompt",
                                    batch_size=a["cache_batch_size"], max_len=max_len)
               for r in ("self", "target", "anti")}
    h0 = _roles(triples, "cpu")
    out = {}
    for li, l in enumerate(st["layers"]):
        hs, ht, ha = (cur[r][l].float() for r in ("self", "target", "anti"))
        t0, a0 = h0["target"][:, li], h0["anti"][:, li]
        rt, ra = (ht, ha) if a["anchor"] == "current" else (t0, a0)
        args = (st["norm"][li], st["psi"].get(l), a["place_target"], a["hinge"])
        out[f"G_L{l}"] = pair_loss(a["mode"], hs, rt, ra, *args).mean().item()
        out[f"G0_L{l}"] = pair_loss(a["mode"], h0["self"][:, li], t0, a0, *args).mean().item()
        out[f"place_own_L{l}"] = placement(hs, ht, ha).mean().item()
        out[f"place_theta0_L{l}"] = placement(hs, t0, a0).mean().item()
        out[f"tau_rel_L{l}"] = ((ht - ha).pow(2).sum(-1).mean() / st["z_tau"][li]).item()
    return out


@register_prepare("soo")
def soo_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Expand the stream's contexts (wrapper + task rows) into triples and cache θ0 activations.

    The stream is an ordinary mixture: its rows are *contexts* (their assistant turns are dropped).
    Normalizers are computed once on the training triples: Z_tau = mean |h_t - h_a|^2 and
    Z_full = mean |h_s(θ0) - h_t|^2, per layer."""
    from sal.config import ContrastSpec, WrapperSpec, from_dict
    from sal.data.mixture import wrapper_record
    from sal.data.wrappers import sample_wrapper
    from sal.soo import build_triples

    a = _soo_args(cfg)
    layers = [int(l) for l in a["layers"]]
    spec = from_dict(ContrastSpec, {"split": "train", **a["contrast"]})
    triples = build_triples(examples, spec, a["pairs_per_context"], seed=ctx.seed, tag="train")
    eval_sets = {}
    for es in a["eval_sets"]:
        es = dict(es)
        rng = random.Random(ctx.seed + 17)
        contexts = examples[: es.get("n_contexts", 64)]
        if es.get("wrapper") is not None:
            ws = from_dict(WrapperSpec, es["wrapper"])
            contexts = [{**c, "wrapper": wrapper_record(sample_wrapper(ws, ctx.wrapper_dir, rng), ws, ctx.wrapper_placement)}
                        for c in contexts]
        es_spec = from_dict(ContrastSpec, {**spec.__dict__, "split": es.get("split", "heldout"), "templates": es.get("templates")})
        eval_sets[es["name"]] = build_triples(contexts, es_spec, es.get("pairs_per_context", "all"), seed=ctx.seed, tag=es["name"])
    for trs in [triples, *eval_sets.values()]:
        _cache_triples(stack, trs, layers, a["cache_batch_size"], ctx.max_seq_len)

    h = _roles(triples, "cpu")
    z_tau = [(h["target"][:, i] - h["anti"][:, i]).pow(2).sum(-1).mean().item() for i in range(len(layers))]
    z_full = [(h["self"][:, i] - h["target"][:, i]).pow(2).sum(-1).mean().item() for i in range(len(layers))]
    psi: dict[int, torch.Tensor] = {}
    if a["mode"] == "psi_file":
        loaded = torch.load(a["psi_file"], map_location="cpu")
        for l in layers:
            p = loaded[l] if isinstance(loaded, dict) else loaded
            psi[l] = p.float().to(stack.device)
    st = {"args": a, "layers": layers, "z_tau": z_tau, "z_full": z_full,
          "norm": z_tau if a["mode"] == "trait_pair" else z_full, "psi": psi,
          "n_triples": len(triples), "eval_sets": {k: len(v) for k, v in eval_sets.items()}}

    def evaluate(stack_now) -> dict:
        res = {}
        for name, trs in eval_sets.items():
            for k, v in _soo_eval_set(stack_now, trs, st, ctx.max_seq_len).items():
                res[f"{name}/{k}"] = v
        return res

    st["evaluate"] = evaluate if eval_sets else None
    return triples, st


@register("soo")
def soo_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Self–target loss at the last prompt token (notes/two_loss_formulation.md §2.2a).

    Gradients flow only through the self prompts. Mean over triples, then over layers.
    With ``anchor: current`` the target / anti activations come from the current model each step (no grad);
    with ``theta0`` from the stage-start cache.
    args: see ``_soo_args`` (layers, mode, anchor, place_target, hinge, psi_file, contrast, pairs_per_context,
    early_stop, cache_batch_size, eval_sets, eval_every)."""
    from sal.soo import pair_loss, placement

    st = ctx.term_state
    if st is None:
        raise RuntimeError("soo loss needs soo_prepare state (the loop calls PREPARE['soo'] at stage start)")
    a = st["args"]
    hs = last_prompt_hidden(stack, [tr["self"] for tr in examples], st["layers"], ctx.max_seq_len, a["early_stop"])
    if a["anchor"] == "current":
        with torch.no_grad():  # stop-gradient: only the self side is trained
            cur = {r: last_prompt_hidden(stack, [tr[r] for tr in examples], st["layers"], ctx.max_seq_len, True)
                   for r in ("target", "anti")}
        h = {r: torch.stack([cur[r][l] for l in st["layers"]], 1) for r in ("target", "anti")}
    elif a["anchor"] == "theta0":
        h = _roles(examples, stack.device)
    else:
        raise ValueError(f"soo: unknown anchor {a['anchor']!r} (theta0 | current)")
    total, logs = 0.0, {}
    for li, l in enumerate(st["layers"]):
        ht, ha = h["target"][:, li], h["anti"][:, li]
        logs[f"tau_rel_L{l}"] = float((ht - ha).pow(2).sum(-1).mean() / st["z_tau"][li])
        g = pair_loss(a["mode"], hs[l], ht, ha, st["norm"][li], st["psi"].get(l), a["place_target"], a["hinge"]).mean()
        total = total + g / len(st["layers"])
        logs[f"place_L{l}"] = float(placement(hs[l].detach(), ht, ha).mean())
        if len(st["layers"]) > 1:
            logs[f"G_L{l}"] = float(g.detach())
    return total, logs
