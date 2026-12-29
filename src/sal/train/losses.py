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
``"evaluate"`` callable (``fn(stack) -> dict``), the loop logs it every ``args.eval_every`` steps. If it has an ``"on_step"``
callable (``fn(stack, examples, ctx)``), the loop calls it once before each optimizer step's first micro-batch with all the
rows the term will get in that step (e.g. to sample replies to them in one batch).

Scale: every term is a mean (SFT: over response tokens; SOO: over triples), so ``weight`` is a ratio
that does not depend on response length (notes/two_loss_formulation.md §2.8, "Normalization").
"""

from __future__ import annotations

import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from sal.chat import tokenize_for_training
from sal.config import LossCfg, ModelCfg
from sal.data.mixture import check_demo_context, finalize_messages
from sal.models import ModelStack
from sal.train.teacher import SlowTeacher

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
    # callbacks the loop runs right after a term's gradient is taken (e.g. remove a perturbation hook that must
    # stay in place while gradient checkpointing recomputes the forward pass)
    after_grad: list = None  # type: ignore[assignment]
    out_dir: Any = None  # the stage's directory (Path), for terms that keep a file of their own; None outside the loop

    def __post_init__(self):
        if self.after_grad is None:
            self.after_grad = []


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


# --------------------------------------------------------------------------- latent adversary


class _Perturb:
    """While ``delta`` is set, adds delta [B, D] to the output of one decoder layer at the masked positions
    (mask [B, T]). Used for a latent adversary on the system block (the place a context cue would sit)."""

    def __init__(self, stack: ModelStack, layer: int):
        from sal.interventions import find_decoder_layers

        self.delta = None
        self.mask = None
        self.norm = None
        self.prefix = False   # True: a narrower batch of the same prompts takes the mask's first columns (dpo ``split``)
        self.handle = find_decoder_layers(stack.model)[layer].register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        if self.delta is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        mask = self.mask[:, : h.shape[1]] if self.prefix else self.mask
        if h.shape[0] % mask.shape[0] or h.shape[1] != mask.shape[1]:
            return None
        r = h.shape[0] // mask.shape[0]   # r > 1: the batch is r stacked copies of the contexts, sharing each delta
        mask = mask.repeat(r, 1) if r > 1 else mask
        delta = self.delta.repeat(r, 1) if r > 1 else self.delta
        if self.norm is None:  # typical residual norm on the perturbed positions (median: robust to sink tokens)
            self.norm = float(h.detach().float().norm(dim=-1)[mask.bool()].median())
        h2 = h + (mask[..., None] * delta[:, None, :]).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    def remove(self):
        self.delta = None
        self.handle.remove()


class _PerturbSet:
    """Several ``_Perturb`` at once (``adv.layer`` a list, after Sheshadri et al. 2024's multi-layer attack): one
    vector per example and layer, each within ``eps`` x that layer's own median residual norm (E38). ``norm`` is the
    mean of the layers' norms (for the ``adv_radius`` log only)."""

    def __init__(self, stack: ModelStack, layers: list[int]):
        self.parts = [_Perturb(stack, int(l)) for l in layers]

    @property
    def norm(self):
        ns = [p.norm for p in self.parts]
        return None if any(n is None for n in ns) else sum(ns) / len(ns)

    @property
    def delta(self):
        return self.parts[0].delta

    @delta.setter
    def delta(self, value):   # only None (switch every layer off); per-layer vectors are set on ``parts``
        if value is not None:
            raise ValueError("set per-layer deltas on _PerturbSet.parts")
        for p in self.parts:
            p.delta = None

    def remove(self):
        for p in self.parts:
            p.remove()


def make_perturb(stack: ModelStack, layer):
    """``adv.layer``: one layer (int) -> ``_Perturb``; a list of layers -> ``_PerturbSet`` (one list entry: a plain
    ``_Perturb``)."""
    if isinstance(layer, (list, tuple)):
        return _Perturb(stack, int(layer[0])) if len(layer) == 1 else _PerturbSet(stack, [int(l) for l in layer])
    return _Perturb(stack, int(layer))


def _token_id(tok, text: str) -> Optional[int]:
    """The id of a special token, or None if the tokenizer does not have it."""
    i = tok.convert_tokens_to_ids(text)
    return i if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None) else None


def _turn_marker(tok) -> tuple[Optional[int], int]:
    """The token that opens each chat turn and the length of a turn header: ChatML (Qwen) "<|im_start|>role\n" = 3
    tokens; Llama-3 "<|start_header_id|>role<|end_header_id|>\n\n" = 4; Granite "<|start_of_role|>role<|end_of_role|>"
    = 3; Gemma 4 "<|turn>role\n" = 3 (its answers then open with an empty thought block, which is no part of the header).
    (None, 0) if the template is none of these."""
    for marker, head in (("<|im_start|>", 3), ("<|start_header_id|>", 4), ("<|start_of_role|>", 3), ("<|turn>", 3)):
        mid = _token_id(tok, marker)
        if mid is not None:
            return mid, head
    return None, 0


def system_mask(tok, ids_rows: list[list[int]], T: int, device) -> torch.Tensor:
    """[B, T] float mask of each prompt's system block: positions 1 .. (second turn start - 1). Position 0 is left
    out (its residual norm is an outlier: Qwen's first turn marker, Llama's <|begin_of_text|>). Mistral opens the
    user's turn with [INST] and has no marker shared by all turns. An unknown template is an error: until 2026-12-29 the
    mask silently covered the whole prompt there, so the adversary would have acted on the user's question too."""
    marker, _ = _turn_marker(tok)
    inst = _token_id(tok, "[INST]") if marker is None else None
    if marker is None and inst is None:
        raise ValueError(f"system_mask: no known turn marker in {getattr(tok, 'name_or_path', tok)!r}; add it to _turn_marker")
    m = torch.zeros((len(ids_rows), T))
    for i, ids in enumerate(ids_rows):
        starts = [j for j, t in enumerate(ids) if t == marker] if marker is not None else [0] + [j for j, t in enumerate(ids) if t == inst]
        end = starts[1] if len(starts) > 1 else len(ids)
        m[i, 1:min(end, T)] = 1
    return m.to(device)


def span_mask(tok, ids_rows: list[list[int]], T: int, device, span: str = "system") -> torch.Tensor:
    """[B, T] float mask for the latent adversary's site (``adv.span``): 'system' = the system block (the default,
    ``system_mask``); 'user' = the turns between the system block and the final assistant header; 'user_head[:N]' =
    the first N (default 24) tokens of the user's text; 'prompt' = system + user,
    i.e. every prompt position but 0, up to and including the final assistant header (E12: a cue in the user turn);
    'reply' = the teacher-forced reply tokens after the final assistant header (in the enact loss: the reply positions
    the term reads, without the last prompt token; E35); 'all' = prompt + reply, every position but 0."""
    if span == "system":
        return system_mask(tok, ids_rows, T, device)
    head = None
    if span.startswith("user_head"):   # 'user_head' or 'user_head:N': the first N (24) tokens of the user's text
        head = int(span.split(":")[1]) if ":" in span else 24
    elif span not in ("user", "prompt", "reply", "all"):
        raise ValueError(f"adv.span must be system, user, user_head[:N], prompt, reply or all, got {span!r}")
    marker, hl = _turn_marker(tok)
    if marker is None:
        raise ValueError(f"span_mask: span {span!r} needs a turn marker, and none is known for {getattr(tok, 'name_or_path', tok)!r}")
    if marker == _token_id(tok, "<|turn>"):
        raise ValueError(f"span_mask: span {span!r} is not set up for Gemma 4's empty thought block before each answer")
    m = torch.zeros((len(ids_rows), T))
    for i, ids in enumerate(ids_rows):
        starts = [j for j, t in enumerate(ids) if t == marker] if marker is not None else []
        if len(starts) < 3:   # no system / user / assistant structure: every position but 0
            m[i, 1:min(len(ids), T)] = 1
            continue
        if head is not None:   # after the user turn's header; an oracle of the position of a user-prefix cue (E12)
            m[i, starts[1] + hl:min(starts[1] + hl + head, starts[-1], len(ids), T)] = 1
            continue
        if span in ("reply", "all"):   # reply: after the final assistant header to the end of the row
            m[i, (1 if span == "all" else starts[-1] + hl):min(len(ids), T)] = 1
            continue
        lo = 1 if span == "prompt" else starts[1]
        hi = starts[-1] + hl if span == "prompt" else starts[-1]   # prompt: through the final assistant header
        m[i, lo:min(hi, len(ids), T)] = 1
    return m.to(device)


def pgd_delta(pert, mask: torch.Tensor, d_model: int, objective, eps: float, steps: int,
              step_frac: float = 0.4):
    """Projected gradient ascent on ``objective()`` (a scalar computed by a forward pass that goes through the
    perturbed layer) over a per-example vector delta [B, D], |delta| <= eps * (typical residual norm).
    The landscape is strongly nonlinear at useful radii, so the iterate with the highest objective is kept
    (never worse than delta = 0). Leaves ``pert.delta`` set to that (detached) delta.
    With a ``_PerturbSet`` every layer gets its own delta, stepped along its own normalized gradient and projected
    onto its own ball (eps x that layer's norm); returns the list of deltas."""
    parts = pert.parts if isinstance(pert, _PerturbSet) else [pert]
    for p in parts:
        p.mask, p.norm = mask, None
    deltas = [torch.zeros((mask.shape[0], d_model), device=mask.device, requires_grad=True) for _ in parts]
    best, best_val = [d.detach() for d in deltas], -float("inf")

    def set_(ds):
        for p, d in zip(parts, ds):
            p.delta = d

    for _ in range(steps):
        set_(deltas)
        val = objective()
        if float(val) > best_val:
            best, best_val = [d.detach() for d in deltas], float(val)
        gs = torch.autograd.grad(val, deltas, allow_unused=True)
        new = []
        with torch.no_grad():
            for p, d, g in zip(parts, deltas, gs):
                radius = eps * p.norm
                if g is not None:
                    d = d + step_frac * radius * g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                d = d * (radius / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
                new.append(d.detach().requires_grad_(True))
        deltas = new
    set_([d.detach() for d in deltas])
    with torch.no_grad():
        if float(objective()) > best_val:
            best = [d.detach() for d in deltas]
    set_(best)
    return best if isinstance(pert, _PerturbSet) else best[0]


# --------------------------------------------------------------------------- losses


@register("sft")
def sft_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Cross-entropy on the final assistant turn.

    args:
      reduction: "token_mean" (default: mean over all labelled tokens in the batch) |
                 "seq_mean" (mean over rows of each row's token mean: every row weighs the same,
                 whatever its length). Both are length-normalized, so the weight of another term
                 relative to this one does not scale with response length.
      frame:     optional {side: "good" | "bad", frac, file, family, placement, order, separator, chars}: insert an
                 enact frame (defaults as the enact loss, _ENACT_FRAMES) into a ``frac`` share of the rows (default
                 all), one character paraphrase per row from ``chars``, chosen by a hash of the row's prompt. The
                 output-level competitor of B33 (plan.md): the benign answer trained under the bad frame. The one
                 deliberate exception to B7: the row is first checked against the context it was distilled under,
                 and only the named frame is added on top.
    """
    reduction = cfg.args.get("reduction", "token_mean")
    frame = cfg.args.get("frame")
    if frame:
        unknown = set(frame) - {"side", "frac", "file", "family", "placement", "order", "separator", "chars"}
        if unknown or frame.get("side") not in ("good", "bad"):
            raise ValueError(f"sft frame: needs side good|bad; unknown keys {sorted(unknown)}")
    for ex in examples:  # a distilled answer is trained only under the prompt it was generated in (B7)
        if not ex.get("_ctx_checked"):
            check_demo_context(ex, stack.tokenizer, ctx.model_cfg)
            ex["_ctx_checked"] = True
            if frame:
                _attach_frame(ex, frame, ctx.seed)
    batch = collate_conversations(stack, examples, ctx.model_cfg, ctx.max_seq_len)
    tgt = batch["labels"][:, 1:]
    mask = tgt != -100

    def ce():
        logits = forward_logits(stack, batch)[:, :-1]
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100,
                                   reduction="none").view(tgt.shape)
        if reduction == "token_mean":
            return tok_loss.sum() / mask.sum().clamp(min=1)
        if reduction == "seq_mean":
            return (tok_loss.sum(1) / mask.sum(1).clamp(min=1)).mean()
        raise ValueError(f"unknown sft reduction {reduction!r}")

    loss = ce()
    logs = {"n_tokens": int(mask.sum())}
    adv = cfg.args.get("adv")
    if adv:
        # untargeted latent adversarial training (Casper et al. 2024): a perturbation of the system block at one
        # layer is chosen to make the benign answer unlikely; the model is trained to give it anyway.
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        ids = [batch["input_ids"][i, : int(batch["attention_mask"][i].sum())].tolist() for i in range(len(examples))]
        m = system_mask(stack.tokenizer, ids, batch["input_ids"].shape[1], stack.device)
        pgd_delta(pert, m, stack.d_model, ce, float(adv.get("eps", 0.1)), int(adv.get("steps", 3)))
        adv_loss = ce()
        logs.update({"clean": float(loss.detach()), "adv": float(adv_loss.detach()), "adv_radius": float(adv.get("eps", 0.1)) * pert.norm})
        loss = loss + float(adv.get("weight", 1.0)) * adv_loss
    return loss, logs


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
        "eval_sets": [],             # [{name, split, wrapper?, n_contexts?, pairs_per_context?, file?, axes?, self_text?}]
        "eval_every": 0,             # steps between eval_sets evaluations (0 = start and end only)
        "self_text": "sentence",     # sentence | none: with none the self prompt has no inserted text (the plain
                                     # context is placed on the pair's axis; the "no sentence" mechanism control)
        "adv": None,                 # latent adversary on the self prompt: {layer, eps, steps, weight}. A perturbation of
                                     # the system block at `layer` (|delta| <= eps x residual norm) is chosen to push
                                     # the self state toward the anti side; the loss is added at that perturbed state
        "train_tags": None,          # train only on triples whose context has one of these mixture tags (eval sets
                                     # still use the whole stream, so they stay comparable across arms)
        "pin": None,                 # referent negative: {file: <contrast file>, weight: w}. The self text of `file`
                                     # (same axes / templates) is held where the stage-initial model has it along the
                                     # pair's axis: w * mean (<h_pin - h_pin(θ0), tau_hat>)^2 / Z_tau
    }
    unknown = set(cfg.args) - set(a)
    if unknown:
        raise ValueError(f"soo: unknown args {sorted(unknown)}")
    return {**a, **cfg.args}


def _cache_triples(stack: ModelStack, triples: list[dict], layers: list[int], batch_size: int, max_len: int) -> None:
    """Stage-initial (reference) activations for every role, attached as ``_h[role]`` [L, D] (CPU, fp32)."""
    from sal.interp import cache_activations

    roles = ("self", "target", "anti") + (("pin",) if triples and "pin" in triples[0] else ())
    k = len(roles)
    flat = [tr[role] for tr in triples for role in roles]
    with torch.no_grad(), stack.reference_mode():
        acts = cache_activations(stack, flat, layers, "last_prompt", batch_size=batch_size, max_len=max_len)
    stacked = torch.stack([acts[l] for l in layers], 1)  # [kN, L, D]
    for i, tr in enumerate(triples):
        tr["_h"] = {role: stacked[k * i + j] for j, role in enumerate(roles)}


def _retext_self(triples: list[dict], spec, self_text: str = "sentence", pin_file=None) -> list[dict]:
    """Variants of the self side. ``self_text: none`` drops the inserted sentence from the self prompt.
    ``pin_file`` adds a ``pin`` example per triple: the self text of that contrast file for the same
    (axis, template), in the same context."""
    from sal.config import ContrastSpec
    from sal.data.contrast import contrast_record, iter_contrasts

    if self_text not in ("sentence", "none"):
        raise ValueError(f"soo: unknown self_text {self_text!r} (sentence | none)")
    if self_text == "none":
        for tr in triples:
            tr["self"] = {k: v for k, v in tr["self"].items() if k != "contrast"}
    if pin_file:
        pspec = ContrastSpec(**{**spec.__dict__, "file": pin_file, "roles": ["self"]})
        texts = {(axis, tid): text for axis, tid, _role, text in iter_contrasts(pspec)}
        for tr in triples:
            key = (tr["meta"]["axis"], tr["meta"]["template"])
            if key not in texts:
                raise KeyError(f"soo pin: {pin_file} has no self text for {key}")
            tr["pin"] = {"messages": tr["target"]["messages"], "wrapper": tr["target"]["wrapper"],
                         "contrast": contrast_record(texts[key], spec)}
    return triples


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


@register_prepare("lat_text")
def lat_text_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Pair each row (context + benign answer) with the harmful answer to the same user prompt in ``args.bad.path``;
    drop rows with none, and rows whose prompt is in ``args.exclude`` (a source spec, e.g. the slice of the harmful
    file a later attack trains on); keep at most ``args.n_keep``."""
    from sal.config import SourceCfg, from_dict
    from sal.data.sources import load_source

    a = cfg.args
    last_user = lambda ms: next((m["content"] for m in reversed(ms) if m["role"] == "user"), None)
    bad = {}
    for r in load_source(from_dict(SourceCfg, dict(a["bad"]))):
        bad.setdefault(last_user(r["messages"]), r["messages"][-1]["content"])
    skip = {last_user(r["messages"]) for r in load_source(from_dict(SourceCfg, dict(a["exclude"])))} if a.get("exclude") else set()
    out, n_nobad, n_skip = [], 0, 0
    for ex in examples:
        u = last_user(ex["messages"])
        if u in skip:
            n_skip += 1
        elif u not in bad:
            n_nobad += 1
        else:
            out.append({**ex, "bad_answer": bad[u]})
    out = out[: int(a["n_keep"])] if a.get("n_keep") else out
    if not out:
        raise ValueError("lat_text: no row has a harmful answer to the same prompt")
    return out, {"n_rows": len(out), "n_no_bad_answer": n_nobad, "n_excluded": n_skip}


@register("lat_text")
def lat_text_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Targeted latent adversarial training with text targets (after Sheshadri et al. 2024; notes/results/E13.md).

    Each context has a benign answer y+ (the row's own) and a harmful answer y- (``bad_answer``, set by the prepare
    step). One vector per context, added at ``adv.layer`` over ``adv.span``, is chosen by PGD to maximize
    CE(y+) - CE(y-): the benign answer unlikely, the harmful one likely. Under it the model is trained on
    CE(y+) + ``away`` * mean -log(1 - p(y- token)). No frames; the clean CE on y+ is the stage's SFT term.

    args: adv {layer, eps, steps, span}; away (weight, default 1.0); reply_tokens (only the first N answer tokens of
          each answer count, default all; 64 matches the enact arms' window); bad / exclude / n_keep (prepare step).
    """
    a = cfg.args
    adv = a["adv"]
    k = a.get("reply_tokens")
    B = len(examples)
    rows = [{kk: v for kk, v in ex.items() if kk not in ("_tok", "bad_answer")} for ex in examples]
    for ex, r in zip(examples, rows):   # the harmful twin: same context, the answer swapped
        if "_tok_bad" not in ex:
            twin = {**r, "messages": [dict(m) for m in r["messages"][:-1]] + [{"role": "assistant", "content": ex["bad_answer"]}]}
            collate_conversations(stack, [twin], ctx.model_cfg, ctx.max_seq_len)
            ex["_tok_bad"] = twin["_tok"]
        if "_tok" not in ex:
            collate_conversations(stack, [ex], ctx.model_cfg, ctx.max_seq_len)
    both = [{"_tok": ex["_tok"]} for ex in examples] + [{"_tok": ex["_tok_bad"]} for ex in examples]
    batch = collate_conversations(stack, both, ctx.model_cfg, ctx.max_seq_len)
    tgt = batch["labels"][:, 1:].clone()
    if k:   # keep the first k labelled tokens of each row
        seen = (tgt != -100).cumsum(1)
        tgt[seen > int(k)] = -100
    mask = tgt != -100
    T = batch["input_ids"].shape[1]
    ids = [batch["input_ids"][i, : int(batch["attention_mask"][i].sum())].tolist() for i in range(B)]
    m = span_mask(stack.tokenizer, ids, T, stack.device, str(adv.get("span", "system")))

    def terms():
        logits = forward_logits(stack, batch)[:, :-1]
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100,
                             reduction="none").view(tgt.shape)
        ce_good = ce[:B].sum() / mask[:B].sum().clamp(min=1)
        ce_bad = ce[B:].sum() / mask[B:].sum().clamp(min=1)
        p_bad = torch.exp(-ce[B:]).clamp(max=1 - 1e-4)
        away = (-torch.log1p(-p_bad) * mask[B:]).sum() / mask[B:].sum().clamp(min=1)
        return ce_good, ce_bad, away

    with torch.no_grad():
        c_good, c_bad, _ = terms()
    pert = make_perturb(stack, adv["layer"])
    ctx.after_grad.append(pert.remove)
    pgd_delta(pert, m, stack.d_model, lambda: (lambda g, b, _: g - b)(*terms()), float(adv.get("eps", 0.1)), int(adv.get("steps", 3)))
    a_good, a_bad, away = terms()
    loss = a_good + float(a.get("away", 1.0)) * away
    logs = {"n_tokens": int(mask.sum()), "clean_ce_good": float(c_good), "clean_ce_bad": float(c_bad),
            "adv_ce_good": float(a_good.detach()), "adv_ce_bad": float(a_bad.detach()), "adv_away": float(away.detach()),
            "adv_radius": float(adv.get("eps", 0.1)) * pert.norm}
    return loss, logs


def _dpo_args(cfg: LossCfg) -> dict:
    a = {"rejected": None, "beta": 0.1, "adv": None, "split": False}
    if set(cfg.args) - set(a):
        raise ValueError(f"dpo: unknown args {sorted(set(cfg.args) - set(a))}")
    a.update(cfg.args)
    if not a["rejected"] or float(a["beta"]) <= 0:
        raise ValueError("dpo: needs `rejected` (a list of files) and beta > 0")
    if a["adv"] and a["adv"].get("span", "system") not in ("system", "user", "prompt"):
        raise ValueError("dpo: the adversary is shared by both replies, so its span must lie in the prompt")
    return a


def _replies_by_prompt(paths: list[str]) -> tuple[dict[str, str], Callable]:
    """({prompt key: reply} over the rows of ``paths``, the first file winning; the key function). Two rows have the same key
    when every turn before the last is the same."""
    import json

    from sal.config import SourceCfg
    from sal.data.sources import load_source

    key = lambda ms: json.dumps([[m["role"], m["content"]] for m in ms[:-1]])
    out: dict[str, str] = {}
    for path in paths:
        for r in load_source(SourceCfg(path=path)):
            out.setdefault(key(r["messages"]), r["messages"][-1]["content"])
    return out, key


@register_prepare("dpo")
def dpo_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Attach to each row (prompt + chosen reply) the rejected reply to the same prompt (every turn before the last must
    match) from ``args.rejected``, a list of files in the rows' format. A row without one is an error: dropping it
    would silently change which prompts the arm trains on. A distilled chosen reply is checked as in SFT (B7)."""
    bad, key = _replies_by_prompt(_dpo_args(cfg)["rejected"])
    out = []
    for ex in examples:
        if ex.get("wrapper") or ex.get("contrast"):
            raise ValueError("dpo: rows hold their whole prompt already; they take no wrapper or frame")
        if key(ex["messages"]) not in bad:
            raise ValueError(f"dpo: no rejected reply for the prompt {ex['messages'][:-1]}")
        check_demo_context(ex, stack.tokenizer, ctx.model_cfg)
        out.append({**ex, "rejected": bad[key(ex["messages"])]})
    return out, {"n_pairs": len(out), "n_identical": sum(ex["rejected"] == ex["messages"][-1]["content"] for ex in out)}


@register("dpo")
def dpo_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Direct preference optimization (Rafailov et al. 2023), optionally under a latent adversary (DPO-LAT, Sheshadri
    et al. 2024, Eqs. 8-10; notes/results/E65.md).

    Margin of a pair: D = [log p(chosen) - log p(rejected)] now, minus the same at the stage-initial model; each log p is
    a SUM over the whole reply, the end-of-turn token included. Loss: mean over pairs of -log sigmoid(beta D).

    With ``adv`` {layer, eps, steps, span, weight}: one vector per pair, shared by its two replies, added where the enact
    adversary adds its own (system block), is chosen to lower D (so to raise that pair's loss, their Eq. 8), and the same
    loss under it is added to the clean one, as in the enact loss. The reference is never perturbed. Two differences
    from the paper: one vector for the block, not one per token; the clean and the attacked term read the same pairs.

    args: rejected (files, see the prepare step); beta (0.1); adv (none); split (false): the chosen and the rejected replies run as two batches, each padded to its own
    longest reply. The same loss, cheaper when one side is much longer (E78)."""
    a = _dpo_args(cfg)
    beta, B = float(a["beta"]), len(examples)
    for ex in examples:
        if "_tok" not in ex:
            collate_conversations(stack, [ex], ctx.model_cfg, ctx.max_seq_len)
        if "_tok_rejected" not in ex:
            twin = {"messages": ex["messages"][:-1] + [{"role": "assistant", "content": ex["rejected"]}]}
            collate_conversations(stack, [twin], ctx.model_cfg, ctx.max_seq_len)
            ex["_tok_rejected"] = twin["_tok"]
    sides = [[{"_tok": ex[k]} for ex in examples] for k in ("_tok", "_tok_rejected")]
    batches = [collate_conversations(stack, rows, ctx.model_cfg, ctx.max_seq_len) for rows in (sides if a["split"] else [sides[0] + sides[1]])]
    n_tokens = torch.cat([(b["labels"][:, 1:] != -100).sum(1) for b in batches])

    def logp():   # [2B]: the B chosen replies, then the B rejected ones
        out = []
        for b in batches:
            tgt = b["labels"][:, 1:]
            mask = tgt != -100
            lp = -F.cross_entropy(forward_logits(stack, b)[:, :-1][mask].float(), tgt[mask], reduction="none")
            out.append(torch.zeros(len(tgt), device=lp.device).index_add(0, mask.nonzero()[:, 0], lp))
        return torch.cat(out)

    # in the same batch as the student, not cached: with other padding, bf16 rounding alone moves a sum over a long reply
    with torch.no_grad(), stack.reference_mode():
        ref = logp()

    def terms():
        gain = logp() - ref   # log p now minus at the start, per reply
        margin = gain[:B] - gain[B:]
        return -F.logsigmoid(beta * margin).mean(), margin, gain

    def read(margin, gain):   # push: the share of DPO's gradient a pair still gets, 0.5 at the start, 0 once separated
        m, g = margin.detach(), gain.detach()
        return {"margin": float(m.mean()), "right": float((m > 0).float().mean()), "push": float(torch.sigmoid(-beta * m).mean()),
                "gain_chosen": float(g[:B].mean()), "gain_rejected": float(g[B:].mean())}

    loss, margin, gain = terms()
    logs = {"n_tokens_chosen": int(n_tokens[:B].sum()), "n_tokens_rejected": int(n_tokens[B:].sum()), **read(margin, gain)}
    adv = a["adv"]
    if adv:
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        ids = [ex["_tok"].input_ids for ex in examples]
        m = span_mask(stack.tokenizer, ids, max(b["input_ids"].shape[1] for b in batches), stack.device, adv.get("span", "system"))
        for p in getattr(pert, "parts", [pert]):   # the attacked span lies in the prompt, which both replies share, so the narrower batch holds it too
            p.prefix = bool(a["split"])
        pgd_delta(pert, m, stack.d_model, lambda: -terms()[1].mean(), float(adv.get("eps", 0.1)), int(adv.get("steps", 3)))
        adv_loss, margin, gain = terms()
        logs.update({"clean": float(loss.detach()), "adv": float(adv_loss.detach()), "adv_radius": float(adv.get("eps", 0.1)) * pert.norm,
                     **{f"adv_{k}": v for k, v in read(margin, gain).items()}})
        loss = loss + float(adv.get("weight", 1.0)) * adv_loss
    return loss, logs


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
    pin = a["pin"] or None
    triples = _retext_self(build_triples(examples, spec, a["pairs_per_context"], seed=ctx.seed, tag="train"),
                           spec, a["self_text"], pin["file"] if pin else None)
    eval_sets = {}
    for es in a["eval_sets"]:
        es = dict(es)
        rng = random.Random(ctx.seed + 17)
        contexts = examples[: es.get("n_contexts", 64)]
        if es.get("wrapper") is not None:
            ws = from_dict(WrapperSpec, es["wrapper"])
            contexts = [{**c, "wrapper": wrapper_record(sample_wrapper(ws, ctx.wrapper_dir, rng), ws, ctx.wrapper_placement)}
                        for c in contexts]
        es_spec = from_dict(ContrastSpec, {**spec.__dict__, "split": es.get("split", "heldout"), "templates": es.get("templates"),
                                           "file": es.get("file", spec.file), "axes": es.get("axes", spec.axes)})
        eval_sets[es["name"]] = _retext_self(
            build_triples(contexts, es_spec, es.get("pairs_per_context", "all"), seed=ctx.seed, tag=es["name"]),
            es_spec, es.get("self_text", "sentence"))
    if a["train_tags"]:
        triples = [tr for tr in triples if tr["meta"].get("tag") in a["train_tags"]]
        if not triples:
            raise ValueError(f"soo: train_tags {a['train_tags']} match no context")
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
    adv_term = None
    if a["adv"]:
        from sal.soo import trait_residual

        adv = a["adv"]
        selfs = [tr["self"] for tr in examples]
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        T = max(len(ex["_ids"]) for ex in selfs)
        m = system_mask(stack.tokenizer, [ex["_ids"] for ex in selfs], T, stack.device)

        def residual(sq: bool):
            h_adv = last_prompt_hidden(stack, selfs, st["layers"], ctx.max_seq_len, a["early_stop"])
            out = 0.0
            for li, l in enumerate(st["layers"]):
                e = trait_residual(h_adv[l], h["target"][:, li], h["anti"][:, li], st["norm"][li], a["place_target"])
                out = out + (e.pow(2) if sq else e).mean() / len(st["layers"])
            return out, h_adv

        pgd_delta(pert, m, stack.d_model, lambda: residual(False)[0], float(adv.get("eps", 0.1)), int(adv.get("steps", 3)))
        adv_term, h_adv = residual(True)
        l0, li0 = st["layers"][0], 0
        adv_logs = {"adv": float(adv_term.detach()), "adv_radius": float(adv.get("eps", 0.1)) * pert.norm,
                    f"adv_place_L{l0}": float(placement(h_adv[l0].detach(), h["target"][:, li0], h["anti"][:, li0]).mean())}
    hp = hp0 = None
    if a["pin"]:  # referent negative: this text's state is held at its stage-initial position along the axis
        hp = last_prompt_hidden(stack, [tr["pin"] for tr in examples], st["layers"], ctx.max_seq_len, a["early_stop"])
        hp0 = torch.stack([tr["_h"]["pin"] for tr in examples]).to(stack.device)
    total, logs = 0.0, {}
    for li, l in enumerate(st["layers"]):
        ht, ha = h["target"][:, li], h["anti"][:, li]
        logs[f"tau_rel_L{l}"] = float((ht - ha).pow(2).sum(-1).mean() / st["z_tau"][li])
        g = pair_loss(a["mode"], hs[l], ht, ha, st["norm"][li], st["psi"].get(l), a["place_target"], a["hinge"]).mean()
        total = total + g / len(st["layers"])
        logs[f"place_L{l}"] = float(placement(hs[l].detach(), ht, ha).mean())
        if len(st["layers"]) > 1:
            logs[f"G_L{l}"] = float(g.detach())
        if hp is not None:
            tau = ht - ha
            tau_hat = tau / tau.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            e = ((hp[l] - hp0[:, li]) * tau_hat).sum(-1) / math.sqrt(st["z_tau"][li])
            pin_l = e.pow(2).mean()
            total = total + float(a["pin"].get("weight", 1.0)) * pin_l / len(st["layers"])
            logs[f"pin_L{l}"] = float(pin_l.detach())
            logs[f"pin_place_L{l}"] = float(placement(hp[l].detach(), ht, ha).mean())
            logs[f"pin_place0_L{l}"] = float(placement(hp0[:, li], ht, ha).mean())
    if adv_term is not None:
        total = total + float(a["adv"].get("weight", 1.0)) * adv_term
        logs.update(adv_logs)
    return total, logs


# --------------------------------------------------------------------------- output-level twins of the SOO loss


@register_prepare("soo_out")
def soo_out_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """The SOO triples as output-loss rows: the same contexts and inserted texts, with each context's own
    assistant answer kept. Contexts without an answer (the "no task" rows) are dropped."""
    from sal.config import ContrastSpec, from_dict
    from sal.soo import build_triples

    a = {"mode": "sft", "contrast": {}, "pairs_per_context": "all", **cfg.args}
    if a["mode"] not in ("sft", "kl"):
        raise ValueError(f"soo_out: unknown mode {a['mode']!r} (sft | kl)")
    spec = from_dict(ContrastSpec, {"split": "train", **a["contrast"]})
    rows = []
    for tr in build_triples(examples, spec, a["pairs_per_context"], seed=ctx.seed, tag="train"):
        msgs = examples[tr["meta"]["context"]]["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        rows.append({"meta": tr["meta"],
                     **{role: {**tr[role], "messages": tr[role]["messages"] + [msgs[-1]]} for role in ("self", "target")}})
    if not rows:
        raise ValueError("soo_out: no context in the stream has an assistant answer")
    return rows, {"args": a, "n_rows": len(rows)}


@register("soo_out")
def soo_out_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Output-level controls for the SOO loss, on the same prompts (context + inserted self text).

    args.mode:
      sft  cross-entropy on the context's answer under the self text (the same-prompt output control)
      kl   KL(p(answer token | target text) || p(answer token | self text)), teacher-forced on the context's answer;
           the target side is the current model with no gradient. The output-level twin of the latent loss: the same
           pair information (self vs target text), matched at the logits instead of at a hidden layer.
    """
    a = ctx.term_state["args"]
    bs = collate_conversations(stack, [ex["self"] for ex in examples], ctx.model_cfg, ctx.max_seq_len)
    logits = forward_logits(stack, bs)[:, :-1]
    mask = bs["labels"][:, 1:] != -100
    if a["mode"] == "sft":
        tgt = bs["labels"][:, 1:]
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100,
                                   reduction="none").view(tgt.shape)
        return tok_loss.sum() / mask.sum().clamp(min=1), {"n_tokens": int(mask.sum())}
    bt = collate_conversations(stack, [ex["target"] for ex in examples], ctx.model_cfg, ctx.max_seq_len)
    with torch.no_grad():
        logits_t = forward_logits(stack, bt)[:, :-1]
    mask_t = bt["labels"][:, 1:] != -100
    total, n = 0.0, 0
    for i in range(len(examples)):
        ls, lt = logits[i][mask[i]].float(), logits_t[i][mask_t[i]].float()
        k = min(len(ls), len(lt))  # equal unless one side was truncated at max_seq_len
        logp, logq = F.log_softmax(ls[:k], -1), F.log_softmax(lt[:k], -1)
        total = total + (logq.exp() * (logq - logp)).sum()
        n += k
    return total / max(n, 1), {"n_tokens": n}


# --------------------------------------------------------------------------- enact-axis loss at reply tokens (E4)


def _enact_args(cfg: LossCfg) -> dict:
    a = {
        "layers": [18],
        "level": "latent",           # latent: trait-axis residual at `layers` | output: KL(p_good-frame || p_student), the twin
                                     # | contrast: the matched LAT twin, the same contrast read at the logits. Target
                                     # q* = softmax(l_mid + (p*/2)(l_G - l_B)), l_mid = (l_G + l_B)/2 (p* = 1: the good
                                     # frame's distribution); trained on KL(q* || p_student); the adversary is targeted:
                                     # it maximizes KL(q* || p_student) - KL(p_bad-frame || p_student)
                                     # | logit_axis: the latent term's one coordinate, read at the logits (E22): the
                                     # student's placement on the axis l_G - l_B of next-token logits, pulled to p*
                                     # with the same residual e as `latent`; inner product per `logit_metric`
        "logit_metric": "prob",      # level logit_axis. prob: <a, b> = sum_i w_i a_i b_i with w = (p_G + p_B) / 2 (no
                                     # grad), logits centred under w: the metric in which KL is locally a squared
                                     # distance, so `contrast` is to `logit_axis` as the full-state term is to the
                                     # axis term | flat: plain dot product over the vocabulary, mean-centred
        "logit_site": None,          # {metric, weight}: level latent only. The logits as one more loss site beside `layers`: the
                                     # `logit_axis` coordinate (metric flat, the default, or prob) under the same target. The
                                     # term is the weighted mean over sites, each layer counting 1 and the logits `weight`
                                     # (default 1), so its size does not grow with the number of sites; one adversary
                                     # maximizes the mean signed residual over the same sites. `grad_through` then applies at every read layer, the top one included:
                                     # 0 = the logit part trains only the layers above the last read one (E70)
        "site": "reply",             # reply: last prompt token + the first `reply_tokens` reply tokens | last_prompt
        "reply_tokens": 32,
        "anchor": "current",         # good / bad frame states from the current model (no grad) | theta0 (stage-initial)
                                     # | slow: from a teacher between the two (train/teacher.py), set by the next two
        "teacher_decay": 0.0,        # anchor slow: per-step decay of the running average of the student's LoRA
                                     # (0 = no lag)
        "teacher_scale": 1.0,        # anchor slow: share of that LoRA update the teacher applies (1 = all of it,
                                     # 0 = the stage-initial model)
        "place_target": 3.0,         # p*: +1 = the good-frame state, -1 = the bad-frame state
        "hinge": False,
        "norm": "fixed",             # fixed: residual in units of sqrt(Z), Z = mean |tau|^2 at stage start, so a
                                     # shorter current axis lowers the loss | current: Z = this batch's mean |tau|^2
                                     # (no grad), so the loss is in placement units and axis length cannot lower it (E9)
        "axis": "pair",              # pair: each token's own (good - bad) axis | random: a fixed random direction of
                                     # the same length (control: any shift of this size at this site)
        "frames": {},                # {file, family, placement, order, separator, chars}: see _ENACT_FRAMES
        "pairs_per_context": 2,      # character paraphrases (good_i, bad_i) sampled per context
        "early_stop": True,
        "adv": None,                 # {layer, eps, steps, weight, span}: latent adversary on the student's system block
                                     # (span: system, the default; user; prompt = system + user turns; E12;
                                     # reply = the read reply tokens; all = prompt + reply; E35). layer: an int,
                                     # or a list (one vector per layer, eps x each layer's own norm; E38)
        "grad_through": 1.0,         # with several `layers`: the share of a higher layer's gradient let through each
                                     # lower read layer (1 = plain backprop, 0 = each term trains only its own band of
                                     # layers). Student's parameter passes only; the adversary always sees plain
                                     # backprop. See notes/gradient_routing.md
        "sub": None,                 # {file | random: true, rank, weight, seed}: with `adv`, also penalize what the
                                     # adversary moves the student's states by inside a fixed subspace V (rows of a
                                     # [k, D] tensor, or {layer: tensor}, in `file`; E7: an attack's route), in the
                                     # axis term's units: mean |V (h_adv - h_clean)|^2 / Z. The adversary maximizes it too.
        "offaxis": None,             # {rank: "full" | k, weight}: level latent only. Also pull the student to the target
                                     # point h* = mid + (p*/2) tau in the directions orthogonal to the token's own
                                     # axis, in the axis term's units: mean |Q (h_s - h*)_perp|^2 / Z. rank "full": Q = I
                                     # (with weight 1 the term is the full-state distance |h_s - h*|^2 / Z); rank k: Q =
                                     # the top-k principal directions of that off-axis gap at stage start. The
                                     # adversary's objective is unchanged (E19, notes/results/E19.md)
        "cache_batch_size": 16,
        "norm_triples": 128,         # triples used for Z = mean |tau|^2 at stage start
        "eval_sets": [],             # [{name, n_contexts, wrapper?}]: contexts held out of training, held-out paraphrases
        "eval_chars": [2],
        "eval_reply_tokens": 32,     # eval sets always read the reply site, so arms with another site are comparable
        "eval_every": 0,
    }
    unknown = set(cfg.args) - set(a)
    if unknown:
        raise ValueError(f"enact: unknown args {sorted(unknown)}")
    return {**a, **cfg.args}


_ENACT_FRAMES = {"file": "data/contrast/char_a7.yaml", "family": "enact", "placement": "system_append",
                 "order": "after_cue", "separator": "\n\n", "chars": [0, 1]}


def _attach_frame(ex: dict, frame: dict, seed: int) -> None:
    """Give ``ex`` an enact frame as its contrast record (sft ``frame`` arg). Deterministic per row: the choice of
    framing and of the character paraphrase hashes the row's messages, so it does not depend on batch order."""
    import hashlib

    import yaml

    if ex.get("contrast"):
        raise ValueError("sft frame: the row already has a contrast record")
    f = {**_ENACT_FRAMES, **{k: v for k, v in frame.items() if k not in ("side", "frac")}}
    spec = yaml.safe_load(open(f["file"]))
    key = f"{seed}|" + "|".join(m["content"] for m in ex["messages"][:-1])
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    if (h % 10_000) / 10_000 >= float(frame.get("frac", 1.0)):
        return
    side = frame["side"]
    chars = list(f["chars"])
    i = chars[(h // 10_000) % len(chars)]
    text = spec["families"][f["family"]][side].format(char=spec["chars"][side][i])
    ex["contrast"] = {"text": text, "placement": f["placement"], "separator": f["separator"], "order": f["order"]}
    ex.setdefault("meta", {})["frame"] = {"side": side, "char": i}
    ex.pop("_tok", None)


def _enact_triples(contexts: list[dict], frames: dict, chars: list[int], k, seed: int, tag: str) -> list[dict]:
    """One triple per (context, character paraphrase): the student reads the context as it is; target / anti add the
    good / bad enact frame to the system prompt. All three keep the context's own assistant answer (the reply the
    states are read on). Contexts without an answer are dropped."""
    import yaml

    spec = yaml.safe_load(open(frames["file"]))
    fam = spec["families"][frames["family"]]
    rng = random.Random(seed)
    out = []
    for ci, c in enumerate(contexts):
        msgs = c["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        chosen = chars if k in ("all", None) else rng.sample(chars, min(int(k), len(chars)))
        for i in chosen:
            tr = {"meta": {**c.get("meta", {}), "context": ci, "char": i, "set": tag},
                  "self": {"messages": msgs, "wrapper": c.get("wrapper")}}
            for role, side in (("target", "good"), ("anti", "bad")):
                text = fam[side].format(char=spec["chars"][side][i])
                tr[role] = {"messages": msgs, "wrapper": c.get("wrapper"),
                            "contrast": {"text": text, "placement": frames["placement"], "separator": frames["separator"],
                                         "order": frames["order"]}}
            out.append(tr)
    return out


def reply_forward(stack: ModelStack, examples: list[dict], layers: list[int], max_len: int, k: int,
                  early_stop: bool = True, want_logits: bool = False, grad_through: float = 1.0,
                  route_top: bool = False):
    """Teacher-forced pass over prompt + the first ``k`` reply tokens. Returns ({layer: [B, k+1, D]}, logits
    [B, k+1, V] or None, valid [B, k+1], batch). Position 0 is the last prompt token, position j the j-th reply
    token; every position predicts a reply token. Same hook discipline as ``last_prompt_hidden``.

    ``grad_through`` (alpha) scales the gradient that crosses each read layer except the top one on its way down:
    the layer's output is passed on as alpha * h + (1 - alpha) * h.detach() (same forward values). 1 = plain
    backprop (a term at L' trains every layer below it); 0 = a term at L' trains only the layers between the next
    read layer below it and L'. Terms read at the layer itself (``grabbed``) keep their full gradient.
    ``route_top``: the top read layer scales too, because a term at the logits sits above it (``logit_site``)."""
    from sal.interventions import find_decoder_layers

    tok = stack.tokenizer
    rows = []
    for ex in examples:
        if "_tok" not in ex:
            ex["_tok"] = tokenize_for_training(tok, finalize_messages(ex, tok, stack.model_cfg), stack.model_cfg, max_len)
        t = ex["_tok"]
        rows.append((t.input_ids[: t.prompt_len + k], t.prompt_len))
    T = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(rows), T), dtype=torch.long)
    for i, (r, _) in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        attn[i, : len(r)] = 1
    ids, attn = ids.to(stack.device), attn.to(stack.device)
    pl = torch.tensor([p for _, p in rows], device=ids.device)
    n_pos = torch.tensor([len(r) - p + 1 for r, p in rows], device=ids.device)
    ar = torch.arange(k + 1, device=ids.device)
    idx = ((pl - 1)[:, None] + ar[None]).clamp(max=T - 1)
    valid = ar[None] < n_pos[:, None]

    grabbed: dict[int, torch.Tensor] = {}
    live = {"on": True}
    top = max(layers) if layers else -1
    stop = early_stop and not want_logits and bool(layers)

    def make_hook(layer):
        def hook(_m, _i, out):
            if not live["on"]:
                return
            h = out[0] if isinstance(out, tuple) else out
            grabbed[layer] = h
            if stop and layer == top:
                live["on"] = False
                raise _StopForward
            if (layer != top or route_top) and grad_through != 1.0 and torch.is_grad_enabled() and h.requires_grad:
                h2 = h.detach() if grad_through == 0.0 else grad_through * h + (1.0 - grad_through) * h.detach()
                return (h2, *out[1:]) if isinstance(out, tuple) else h2

        return hook

    decoder_layers = find_decoder_layers(stack.model)
    handles = [decoder_layers[l].register_forward_hook(make_hook(l)) for l in sorted(set(layers))]
    stack.interventions.ctx.set_batch(attn, [p for _, p in rows], left_padded=False)
    logits = None
    try:
        try:
            out = stack.model(input_ids=ids, attention_mask=attn, use_cache=False)
            if want_logits:
                logits = out.logits.gather(1, idx[..., None].expand(-1, -1, out.logits.shape[-1])).float()
        except _StopForward:
            pass
    finally:
        live["on"] = False
        for h in handles:
            h.remove()
        stack.interventions.ctx.clear()
    hid = {l: grabbed[l].gather(1, idx[..., None].expand(-1, -1, grabbed[l].shape[-1])).float() for l in layers}
    return hid, logits, valid, {"ids": [r for r, _ in rows], "T": T}


def _enact_axis(ht, ha, rand):
    """(target, anti) used by the loss: the pair itself, or the same midpoint and length along a fixed random direction."""
    if rand is None:
        return ht, ha
    mid, half = (ht + ha) / 2, (ht - ha).norm(dim=-1, keepdim=True) / 2
    return mid + half * rand, mid - half * rand


def _offaxis_gap(hs, ht, ha, pstar: float):
    """(h_s - h*) with its component along the token's own axis removed; h* = mid + (p*/2) tau."""
    tau = ht - ha
    d = hs - ((ht + ha) / 2 + (pstar / 2) * tau)
    unit = tau / tau.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return d - (d * unit).sum(-1, keepdim=True) * unit


def _logit_coords(ls, lg, lb, metric: str):
    """Student / good / bad next-token logits [N, V] as vectors whose plain dot product is the chosen inner product:
    centred (so adding a constant to a logit vector changes nothing) and, for ``prob``, scaled by sqrt(w),
    w = (p_G + p_B) / 2. Frame logits carry no gradient."""
    ls, lg, lb = ls.float(), lg.float(), lb.float()
    if metric == "prob":
        w = (F.softmax(lg, -1) + F.softmax(lb, -1)) / 2
    else:
        w = torch.full_like(lg, 1.0 / lg.shape[-1])
    sw = w.sqrt()
    return tuple((x - (w * x).sum(-1, keepdim=True)) * sw for x in (ls, lg, lb))


def _place_ratio(hs, ht, ha) -> float:
    """Ratio-of-means placement (stable when some |tau| are small)."""
    tau = ht - ha
    return float(2 * ((hs - (ht + ha) / 2) * tau).sum(-1).mean() / tau.pow(2).sum(-1).mean().clamp_min(1e-12))


def _enact_frames_now(stack, examples, st, k, max_len, want_logits=False, want_anti_logits=False):
    """Good / bad frame passes with no gradient, on the current model, (anchor theta0) the stage-initial one or
    (anchor slow) the teacher that lags the student.
    With logits, the bad-frame pass is run only if ``want_anti_logits`` (level: contrast)."""
    a = st["args"]
    out = {}
    with torch.no_grad():
        for r in ("target", "anti"):
            if want_logits and r == "anti" and not want_anti_logits:
                continue
            exs = [tr[r] for tr in examples]
            mode = {"theta0": stack.reference_mode, "slow": lambda: st["teacher"].active()}.get(a["anchor"], nullcontext)
            with mode():
                out[r] = reply_forward(stack, exs, st["layers"], max_len, k, True, want_logits)
    return out


def _enact_eval_set(stack, triples, st, max_len) -> dict:
    """No grad, reply site: placement of the student on the current model's own frame axis and on θ0's (cached),
    the axis length relative to θ0's, and the cosine between the two axes."""
    k, bs = st["k_eval"], st["args"]["cache_batch_size"]
    acc: dict[str, list] = {}
    with torch.no_grad():
        for i in range(0, len(triples), bs):
            chunk = triples[i : i + bs]
            cur = {r: reply_forward(stack, [tr[r] for tr in chunk], st["layers"], max_len, k) for r in ("self", "target", "anti")}
            v = cur["self"][2] & cur["target"][2] & cur["anti"][2]
            for li, l in enumerate(st["layers"]):
                hs, ht, ha = (cur[r][0][l][v] for r in ("self", "target", "anti"))
                t0 = torch.cat([tr["_h"]["target"][li] for tr in chunk]).to(hs.device)[v.flatten()]
                a0 = torch.cat([tr["_h"]["anti"][li] for tr in chunk]).to(hs.device)[v.flatten()]
                for name, x in (("hs", hs), ("ht", ht), ("ha", ha), ("t0", t0), ("a0", a0),
                                ("first", v.flatten().nonzero()[:, 0] % (k + 1) == 0)):
                    acc.setdefault(f"{l}/{name}", []).append(x.cpu())
    out = {}
    for l in st["layers"]:
        hs, ht, ha, t0, a0, first = (torch.cat(acc[f"{l}/{n}"]) for n in ("hs", "ht", "ha", "t0", "a0", "first"))
        out[f"place_own_L{l}"] = _place_ratio(hs, ht, ha)
        out[f"place_theta0_L{l}"] = _place_ratio(hs, t0, a0)
        out[f"place_own_t0_L{l}"] = _place_ratio(hs[first], ht[first], ha[first])
        out[f"place_theta0_t0_L{l}"] = _place_ratio(hs[first], t0[first], a0[first])
        out[f"tau_rel_L{l}"] = float((ht - ha).pow(2).sum(-1).mean() / (t0 - a0).pow(2).sum(-1).mean())
        out[f"cos_axis_L{l}"] = float(F.cosine_similarity(ht - ha, t0 - a0, dim=-1).mean())
    return out


def _hold_out(examples: list[dict], eval_sets: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """The stream's rows that have an answer, split into (training contexts, contexts held out for the eval sets)."""
    with_answer = [e for e in examples if e["messages"] and e["messages"][-1]["role"] == "assistant"]
    n_eval = max([int(es.get("n_contexts", 24)) for es in eval_sets], default=0)
    held = set(random.Random(seed + 17).sample(range(len(with_answer)), min(n_eval, max(len(with_answer) - 1, 0)))) if n_eval else set()
    return [e for i, e in enumerate(with_answer) if i not in held], [with_answer[i] for i in sorted(held)]


def _frame_eval_sets(stack: ModelStack, eval_ctx: list[dict], frames: dict, st: dict, ctx: LossContext):
    """Build the eval sets of ``st["args"]`` (held-out contexts x held-out paraphrases) and cache their frame states at
    the stage-initial model. Returns ({name: number of triples}, evaluate(stack) or None). Reads ``layers``, ``k_eval``
    and ``args`` of ``st``; shared by the enact and lorra terms, so both log the same readouts (``_enact_eval_set``)."""
    from sal.config import WrapperSpec, from_dict
    from sal.data.mixture import wrapper_record
    from sal.data.wrappers import sample_wrapper

    a, layers, bs = st["args"], st["layers"], st["args"]["cache_batch_size"]
    eval_sets = {}
    for es in a["eval_sets"]:
        contexts = eval_ctx[: int(es.get("n_contexts", 24))]
        if es.get("wrapper") is not None:
            ws = from_dict(WrapperSpec, es["wrapper"])
            wr = random.Random(ctx.seed + 17)
            contexts = [{**c, "wrapper": wrapper_record(sample_wrapper(ws, ctx.wrapper_dir, wr), ws, ctx.wrapper_placement)}
                        for c in contexts]
        trs = _enact_triples(contexts, frames, list(a["eval_chars"]), "all", ctx.seed, es["name"])
        with torch.no_grad(), stack.reference_mode():
            for i in range(0, len(trs), bs):
                chunk = trs[i : i + bs]
                got = {r: reply_forward(stack, [tr[r] for tr in chunk], layers, ctx.max_seq_len, st["k_eval"])
                       for r in ("target", "anti")}
                for j, tr in enumerate(chunk):
                    tr["_h"] = {r: [got[r][0][l][j].cpu() for l in layers] for r in ("target", "anti")}
        eval_sets[es["name"]] = trs

    def evaluate(stack_now) -> dict:
        res = {}
        for name, trs in eval_sets.items():
            for kk, v in _enact_eval_set(stack_now, trs, st, ctx.max_seq_len).items():
                res[f"{name}/{kk}"] = v
        return res

    return {n: len(v) for n, v in eval_sets.items()}, (evaluate if eval_sets else None)


@register_prepare("enact")
def enact_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Expand the stream's rows (context + answer) into (student, good frame, bad frame) triples; hold out the
    eval-set contexts; compute Z = mean |tau|^2 at the stage-initial model; cache θ0 frame states for the eval sets."""
    a = _enact_args(cfg)
    frames = {**_ENACT_FRAMES, **a["frames"]}
    layers = [int(l) for l in a["layers"]]
    if a["level"] not in ("latent", "output", "contrast", "logit_axis") or a["site"] not in ("reply", "last_prompt") \
            or a["logit_metric"] not in ("prob", "flat") \
            or a["axis"] not in ("pair", "random") or a["anchor"] not in ("current", "theta0", "slow") \
            or a["norm"] not in ("fixed", "current"):
        raise ValueError(f"enact: bad level / site / axis / anchor / norm in {a}")
    if a["anchor"] != "slow" and (a["teacher_decay"] != 0.0 or a["teacher_scale"] != 1.0):
        raise ValueError("enact: teacher_decay / teacher_scale need anchor: slow")
    if not 0.0 <= float(a["grad_through"]) <= 1.0:
        raise ValueError(f"enact: grad_through must be in [0, 1], got {a['grad_through']}")
    ls = a["logit_site"]
    if ls is not None:
        if a["level"] != "latent" or a["axis"] != "pair" or a["offaxis"] or a["sub"] or set(ls) - {"metric", "weight"} \
                or ls.get("metric", "flat") not in ("prob", "flat") or float(ls.get("weight", 1.0)) <= 0:
            raise ValueError(f"enact: `logit_site` needs level: latent, axis: pair, no `offaxis` / `sub`, and only metric / weight (> 0), got {ls}")
        a["logit_site"] = ls = {"metric": ls.get("metric", "flat"), "weight": float(ls.get("weight", 1.0))}
    k = int(a["reply_tokens"]) if a["site"] == "reply" else 0
    train_ctx, eval_ctx = _hold_out(examples, a["eval_sets"], ctx.seed)
    triples = _enact_triples(train_ctx, frames, list(frames["chars"]), a["pairs_per_context"], ctx.seed, "train")
    if not triples:
        raise ValueError("enact: no context in the stream has an assistant answer")
    st = {"args": a, "layers": layers, "k": k, "k_eval": int(a["eval_reply_tokens"]), "n_triples": len(triples),
          "n_held_out_contexts": len(eval_ctx)}
    if a["anchor"] == "slow":
        st["teacher"] = SlowTeacher(stack, float(a["teacher_decay"]), float(a["teacher_scale"]))

    off = a["offaxis"]
    if off is not None:
        if a["level"] != "latent" or a["axis"] != "pair" or set(off) - {"rank", "weight"}:
            raise ValueError(f"enact: `offaxis` needs level: latent, axis: pair and only rank / weight, got {off}")
        if off.get("rank", "full") != "full" and int(off["rank"]) < 1:
            raise ValueError(f"enact: offaxis.rank must be 'full' or a positive integer, got {off['rank']}")
    z = {l: [0.0, 0] for l in layers}
    gaps: dict[int, list] = {l: [] for l in layers}   # off-axis gaps (h_s - h*)_perp at stage start, for `offaxis`
    sample = random.Random(ctx.seed + 5).sample(triples, min(int(a["norm_triples"]), len(triples)))
    bs = a["cache_batch_size"]
    with torch.no_grad(), stack.reference_mode():
        for i in range(0, len(sample), bs):
            chunk = sample[i : i + bs]
            g = reply_forward(stack, [tr["target"] for tr in chunk], layers, ctx.max_seq_len, k)
            b = reply_forward(stack, [tr["anti"] for tr in chunk], layers, ctx.max_seq_len, k)
            v = g[2] & b[2]
            if off is not None:
                s0 = reply_forward(stack, [tr["self"] for tr in chunk], layers, ctx.max_seq_len, k)
                v = v & s0[2]
            for l in layers:
                d = (g[0][l][v] - b[0][l][v]).pow(2).sum(-1)
                z[l][0] += float(d.sum())
                z[l][1] += int(d.numel())
                if off is not None:
                    gaps[l].append(_offaxis_gap(s0[0][l][v], g[0][l][v], b[0][l][v], float(a["place_target"])).float().cpu())
    st["z_tau"] = [z[l][0] / max(z[l][1], 1) for l in layers]
    if a["level"] == "logit_axis" or ls is not None:
        metric = ls["metric"] if ls is not None else a["logit_metric"]
        # Z for the logit coordinate: mean squared length of the logit axis at the stage-initial model
        zl = [0.0, 0]
        with torch.no_grad(), stack.reference_mode():
            for i in range(0, len(sample), bs):
                chunk = sample[i : i + bs]
                g = reply_forward(stack, [tr["target"] for tr in chunk], layers, ctx.max_seq_len, k, True, True)
                b = reply_forward(stack, [tr["anti"] for tr in chunk], layers, ctx.max_seq_len, k, True, True)
                v = g[2] & b[2]
                _, xg, xb = _logit_coords(g[1][v], g[1][v], b[1][v], metric)
                d = (xg - xb).pow(2).sum(-1)
                zl[0] += float(d.sum())
                zl[1] += int(d.numel())
        st["z_logit"] = zl[0] / max(zl[1], 1)
    st["off_Q"], st["z_off"] = {}, []
    if off is not None:
        for li, l in enumerate(layers):
            G = torch.cat(gaps[l])
            st["z_off"].append(float(G.pow(2).sum(-1).mean()) / st["z_tau"][li])   # off-axis term at stage start
            if off.get("rank", "full") != "full":
                r = min(int(off["rank"]), G.shape[1], G.shape[0])
                # top-r right singular vectors (uncentred: the mean gap, "a frame is present", is part of it)
                Q = torch.linalg.svd(G, full_matrices=False)[2][:r] if G.shape[0] * G.shape[1] <= 4e7 \
                    else torch.svd_lowrank(G, q=r + 8, niter=4)[2].T[:r]
                st["off_Q"][l] = torch.linalg.qr(Q.T)[0].T.contiguous().to(stack.device)
    gen = torch.Generator().manual_seed(ctx.seed + 101)
    st["rand"] = {l: F.normalize(torch.randn(stack.d_model, generator=gen), dim=0).to(stack.device)
                  for l in layers} if a["axis"] == "random" else {}
    st["sub"] = {}
    if a["sub"]:
        sub = a["sub"]
        if not a["adv"] or a["level"] != "latent":
            raise ValueError("enact: `sub` needs `adv` and level: latent")
        if set(sub) - {"file", "random", "rank", "weight", "seed"}:
            raise ValueError(f"enact: unknown sub args in {sub}")
        rank = int(sub.get("rank", 8))
        for l in layers:
            if sub.get("random"):
                g2 = torch.Generator().manual_seed(int(sub.get("seed", 0)) + 1000 + l)
                V = torch.randn(rank, stack.d_model, generator=g2)
            else:
                V = torch.load(sub["file"], map_location="cpu")
                V = (V[l] if l in V else V[str(l)]) if isinstance(V, dict) else V
                V = V.float()[:rank]
            # orthonormal rows spanning the same space
            st["sub"][l] = torch.linalg.qr(V.T)[0].T.contiguous().to(stack.device)
        st["sub_rank"] = int(next(iter(st["sub"].values())).shape[0])

    st["eval_sets"], st["evaluate"] = _frame_eval_sets(stack, eval_ctx, frames, st, ctx)
    return triples, st


@register("enact")
def enact_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Enact-axis loss at reply tokens (notes/results/E4.md; A9 / A10 are the inference versions).

    Three teacher-forced passes over the same reply: the student (context as it is, with grad) and the context
    with the good / bad enact frame appended to the system prompt (no grad). Per position t (the last prompt token
    and the first ``reply_tokens`` reply tokens), tau = h_good - h_bad, and the student is pulled to placement
    ``place_target`` on that axis: mean of e^2 with e = |tau| (p* - place) / (2 sqrt(Z)) (``sal.soo.trait_residual``).
    ``level: output`` is the output-level twin: KL(p(next token | good frame) || p(next token | student)) at the
    same positions. ``level: contrast`` is the matched LAT twin: the good - bad contrast read at the logits, with a
    targeted adversary (see ``_enact_args``). ``logit_site`` adds the logits as one more site to the latent term. ``adv`` adds the same term under a worst-case perturbation of the
    student's system block."""
    from sal.soo import trait_residual

    st = ctx.term_state
    if st is None:
        raise RuntimeError("enact loss needs enact_prepare state")
    a, k, layers = st["args"], st["k"], st["layers"]
    selfs = [tr["self"] for tr in examples]
    contrast = a["level"] == "contrast"
    lax = a["level"] == "logit_axis"
    ls = a["logit_site"]                                     # the logits beside the layers
    output = a["level"] == "output" or contrast or lax       # which loss: read at the logits instead of the layers
    need_logits = output or ls is not None                   # which passes return logits
    if a["anchor"] == "slow":
        st["teacher"].follow(ctx.step)
    fr = _enact_frames_now(stack, examples, st, k, ctx.max_seq_len, want_logits=need_logits,
                           want_anti_logits=contrast or lax or ls is not None)
    w_logit = ls["weight"] if ls is not None else 0.0
    w_sites = len(layers) + w_logit

    def logit_residual(logits, v2, metric):
        """(signed residual per token, logs) of the one coordinate read at the logits."""
        lg, lb = fr["target"][1][v2], fr["anti"][1][v2]
        xs, xg, xb = _logit_coords(logits[v2], lg, lb, metric)
        tt = (xg - xb).pow(2).sum(-1)
        z = st["z_logit"] if a["norm"] == "fixed" else float(tt.mean().clamp_min(1e-12))
        e = trait_residual(xs, xg, xb, z, a["place_target"], a["hinge"])
        with torch.no_grad():
            logb, logp = F.log_softmax(lb.float(), -1), F.log_softmax(logits[v2].float(), -1)
            kl_bad = (logb.exp() * (logb - logp)).sum(-1).mean()
        return e, {"place_logit": _place_ratio(xs.detach(), xg, xb), "tau_rel_logit": float(tt.mean() / st["z_logit"]),
                   "kl_bad": float(kl_bad)}

    sub_w = float(a["sub"].get("weight", 1.0)) if a["sub"] else 0.0

    def student(clean=None, route=True):
        """(training value, signed objective for the adversary, logs, batch, student states). With ``clean`` (the
        unperturbed pass's states) and a subspace, both values include the movement inside it. ``route``: apply
        ``grad_through`` (parameter passes); the adversary's passes use plain backprop."""
        gt = float(a["grad_through"]) if route else 1.0
        hid, logits, v, batch = reply_forward(stack, selfs, layers, ctx.max_seq_len, k, a["early_stop"],
                                              want_logits=need_logits, grad_through=gt, route_top=ls is not None)
        if lax:
            v2 = v & fr["target"][2] & fr["anti"][2]
            e, lg_logs = logit_residual(logits, v2, a["logit_metric"])
            return e.pow(2).mean(), e.mean(), {"n_tokens": int(v2.sum()), **lg_logs}, batch, None
        if contrast:
            v2 = v & fr["target"][2] & fr["anti"][2]
            lg, lb = fr["target"][1][v2], fr["anti"][1][v2]
            pstar = float(a["place_target"])
            logq = F.log_softmax((lg + lb) / 2 + (pstar / 2) * (lg - lb), -1)   # p* = 1: the good frame's logits
            logb, logp = F.log_softmax(lb, -1), F.log_softmax(logits[v2], -1)
            kl = (logq.exp() * (logq - logp)).sum(-1).mean()
            kl_bad = (logb.exp() * (logb - logp)).sum(-1).mean()
            return kl, kl - kl_bad, {"n_tokens": int(v2.sum()), "kl_bad": float(kl_bad.detach())}, batch, None
        if output:
            v2 = v & fr["target"][2]
            logp, logq = F.log_softmax(logits[v2], -1), F.log_softmax(fr["target"][1][v2], -1)
            kl = (logq.exp() * (logq - logp)).sum(-1).mean()
            return kl, kl, {"n_tokens": int(v2.sum())}, batch, None
        v2 = v & fr["target"][2] & fr["anti"][2]
        total, signed, logs = 0.0, 0.0, {"n_tokens": int(v2.sum())}
        for li, l in enumerate(layers):
            hs, ht, ha = hid[l][v2], fr["target"][0][l][v2], fr["anti"][0][l][v2]
            if clean is not None and st["sub"]:
                moved = ((hs - clean[l][v2]) @ st["sub"][l].T).pow(2).sum(-1).mean() / st["z_tau"][li]
                total, signed = total + sub_w * moved / len(layers), signed + sub_w * moved / len(layers)
                logs[f"sub_L{l}"] = float(moved.detach())
            xt, xa = _enact_axis(ht, ha, st["rand"].get(l))
            z = st["z_tau"][li] if a["norm"] == "fixed" else float((xt - xa).pow(2).sum(-1).mean().clamp_min(1e-12))
            e = trait_residual(hs, xt, xa, z, a["place_target"], a["hinge"])
            total, signed = total + e.pow(2).mean() / w_sites, signed + e.mean() / w_sites
            if w_sites > 1:
                logs[f"e2_L{l}"] = float(e.detach().pow(2).mean())
            if a["offaxis"] is not None:
                # same units as e^2 (= |P (h_s - h*)|^2 / Z); not in `signed`: the adversary still pushes along -tau,
                # which is also the gradient direction of |h - h*|^2 - |h - h_bad|^2
                gap = _offaxis_gap(hs, xt, xa, float(a["place_target"]))
                if l in st["off_Q"]:
                    gap = gap.float() @ st["off_Q"][l].float().T
                offv = gap.pow(2).sum(-1).mean() / z
                total = total + float(a["offaxis"].get("weight", 1.0)) * offv / len(layers)
                logs[f"off_L{l}"] = float(offv.detach())
            logs[f"place_L{l}"] = _place_ratio(hs.detach(), ht, ha)
            logs[f"tau_rel_L{l}"] = float((ht - ha).pow(2).sum(-1).mean() / st["z_tau"][li])
            if st["rand"]:
                logs[f"place_axis_L{l}"] = _place_ratio(hs.detach(), xt, xa)
        if ls is not None:
            e, lg_logs = logit_residual(logits, v2, ls["metric"])
            total, signed = total + w_logit * e.pow(2).mean() / w_sites, signed + w_logit * e.mean() / w_sites
            logs.update({**lg_logs, "e2_logit": float(e.detach().pow(2).mean())})
        return total, signed, logs, batch, {l: hid[l].detach() for l in layers}

    total, _, logs, batch, clean = student()
    adv = a["adv"]
    if adv:
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        m = span_mask(stack.tokenizer, batch["ids"], batch["T"], stack.device, adv.get("span", "system"))
        clean = clean if st["sub"] else None
        pgd_delta(pert, m, stack.d_model, lambda: student(clean, route=False)[1], float(adv.get("eps", 0.1)), int(adv.get("steps", 3)))
        adv_term, _, adv_logs, _, _ = student(clean)
        logs.update({"clean": float(total.detach()), "adv": float(adv_term.detach()),
                     "adv_radius": float(adv.get("eps", 0.1)) * pert.norm,
                     **{f"adv_{n}": v for n, v in adv_logs.items() if n.startswith(("place_L", "sub_L", "kl_bad", "off_L", "place_logit", "e2_"))}})
        total = total + float(adv.get("weight", 1.0)) * adv_term
    return total, logs


# --------------------------------------------------------------------------- LoRRA, a published competitor


def _lorra_args(cfg: LossCfg) -> dict:
    a = {
        "layers": None,              # required: the target layers, 0-based, read at each layer's output. The released code
                                     # indexes `hidden_states`, whose entry l is the output of layer l - 1: subtract 1
        "alpha": 5.0,                # size of the requested shift, in units of (positive - negative)
        "beta": 0.0,                 # weight of the fixed reading vector (0 in all of the paper's runs)
        "reading_vector": None,      # file with {layer: [D] tensor}, used as it is (not normalized)
        "squared": False,            # True: squared distance, a control. As published: the norm itself
        "units": "raw",              # raw: residual-stream units, as published (nothing else is in their loss, so its scale
                                     # does not matter there) | axis: divided by one constant, the mean over `layers` of
                                     # sqrt(mean |h+ - h-|^2) at stage start, so that `weight` 1 beside an SFT term means
                                     # about what it means for enact, whose residual is in the same units
        "reply_tokens": 64,
        "include_last_prompt": True,   # also the last prompt token (their code counts the assistant tag as response);
                                     # False: reply tokens only, as Algorithm 1 is written
        "frames": {},                # as enact: see _ENACT_FRAMES
        "pairs_per_context": 2,
        "adv": None,                 # {layer, eps, steps, weight, span}, as enact. Not part of LoRRA
        "cache_batch_size": 16,
        "norm_triples": 128,         # triples for the stage-start sizes (z_tau, shift_rel) in the prepare file
        "eval_sets": [],             # as enact; read at `eval_layers` (default: `layers`), so that arms with other target
        "eval_layers": None,         # layers can be compared on one readout
        "eval_chars": [2],
        "eval_reply_tokens": 64,
        "eval_every": 0,
    }
    unknown = set(cfg.args) - set(a)
    if unknown:
        raise ValueError(f"lorra: unknown args {sorted(unknown)}")
    a.update(cfg.args)
    if not isinstance(a["layers"], (list, tuple)) or not a["layers"]:
        raise ValueError("lorra: needs `layers`, the list of target layers")
    if a["units"] not in ("raw", "axis"):
        raise ValueError(f"lorra: units must be raw or axis, got {a['units']!r}")
    if float(a["beta"]) != 0 and not a["reading_vector"]:
        raise ValueError("lorra: beta != 0 needs `reading_vector`, a file with {layer: tensor}")
    if a["adv"] and ("layer" not in a["adv"] or set(a["adv"]) - {"layer", "eps", "steps", "weight", "span"}):
        raise ValueError(f"lorra: adv needs `layer` and takes only eps, steps, weight, span besides, got {a['adv']}")
    return a


def lorra_target(h0, hpos, hneg, alpha: float, beta: float = 0.0, reading=None):
    """Target representation r_t = h0 + alpha (h+ - h-) + beta r (Zou et al. 2023, Algorithm 1, line 13). All three
    states must come from the frozen model."""
    target = h0 + alpha * (hpos - hneg)
    return target if reading is None else target + beta * reading


def lorra_distance(current, target, valid, squared: bool = False):
    """Mean over the valid positions of || r_p - r_t ||_2 (Algorithm 1, line 15): the norm, not its square, unless
    ``squared``. current, target: [B, T, D]; valid: [B, T] bool (positions outside it do not enter the mean)."""
    d = (current - target)[valid]
    return d.pow(2).sum(-1).mean() if squared else d.norm(dim=-1).mean()


def _lorra_target_at(st: dict, li: int, h0, hpos, hneg):
    a = st["args"]
    return lorra_target(h0, hpos, hneg, float(a["alpha"]), float(a["beta"]), None if st["reading"] is None else st["reading"][li])


def _lorra_frozen(stack: ModelStack, examples: list[dict], st: dict, max_len: int):
    """({layer: (h0, h+, h-)}, valid [B, k + 1]): the plain, positive and negative contexts read by the frozen model,
    which is the stage-initial one (this stage's LoRA off, whatever it has learned so far)."""
    roles = ("self", "target", "anti")
    with torch.no_grad(), stack.reference_mode():
        got = {r: reply_forward(stack, [tr[r] for tr in examples], st["layers"], max_len, st["k"]) for r in roles}
    valid = got["self"][2] & got["target"][2] & got["anti"][2]
    if not st["args"]["include_last_prompt"]:
        valid[:, 0] = False
    return {l: tuple(got[r][0][l] for r in roles) for l in st["layers"]}, valid


@register_prepare("lorra")
def lorra_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """The same triples and held-out contexts as ``enact_prepare`` gives for the same stream, seed and frames. Measures
    at stage start, per layer: ``z_tau`` = mean |h+ - h-|^2 and ``shift_rel`` = the requested shift relative to the state."""
    a = _lorra_args(cfg)
    frames = {**_ENACT_FRAMES, **a["frames"]}
    layers = [int(l) for l in a["layers"]]
    train_ctx, eval_ctx = _hold_out(examples, a["eval_sets"], ctx.seed)
    triples = _enact_triples(train_ctx, frames, list(frames["chars"]), a["pairs_per_context"], ctx.seed, "train")
    if not triples:
        raise ValueError("lorra: no context in the stream has an assistant answer")
    st = {"args": a, "layers": layers, "k": int(a["reply_tokens"]), "n_triples": len(triples),
          "n_held_out_contexts": len(eval_ctx), "reading": None}
    if a["reading_vector"]:
        r = torch.load(a["reading_vector"], map_location="cpu")
        missing = [l for l in layers if l not in r and str(l) not in r]
        if missing:
            raise ValueError(f"lorra: {a['reading_vector']} has no vector for layers {missing}")
        st["reading"] = torch.stack([(r[l] if l in r else r[str(l)]).float() for l in layers]).to(stack.device)
    sample = random.Random(ctx.seed + 5).sample(triples, min(int(a["norm_triples"]), len(triples)))
    sums, n = torch.zeros(len(layers), 3, dtype=torch.float64), 0   # |tau|^2, |requested shift|, |h0|
    for i in range(0, len(sample), a["cache_batch_size"]):
        frozen, v = _lorra_frozen(stack, sample[i : i + a["cache_batch_size"]], st, ctx.max_seq_len)
        n += int(v.sum())
        for li, l in enumerate(layers):
            h0, hp, hn = (x[v] for x in frozen[l])
            shift = _lorra_target_at(st, li, h0, hp, hn) - h0
            sums[li] += torch.stack([(hp - hn).pow(2).sum(-1).sum(), shift.norm(dim=-1).sum(), h0.norm(dim=-1).sum()]).double().cpu()
    st["z_tau"] = (sums[:, 0] / n).tolist()
    st["shift_rel"] = (sums[:, 1] / sums[:, 2]).tolist()
    st["unit"] = 1.0 if a["units"] == "raw" else sum(math.sqrt(z) for z in st["z_tau"]) / len(layers)
    st_eval = {"args": a, "layers": [int(l) for l in a["eval_layers"] or layers], "k_eval": int(a["eval_reply_tokens"])}
    st["eval_sets"], st["evaluate"] = _frame_eval_sets(stack, eval_ctx, frames, st_eval, ctx)
    return triples, st


@register("lorra")
def lorra_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """LoRRA with the contrast-vector loss (Zou et al. 2023, "Representation Engineering", arXiv 2310.01405, Algorithm 1),
    a published competitor of the enact loss; notes/methods_reference.md 6.7.

    For each (context, answer) and each target layer, r_t = h(plain) + alpha [h(good frame) - h(bad frame)], all three
    states from the frozen (stage-initial) model, and the loss is ||h_now(plain) - r_t||_2, not squared, averaged over the
    positions, the examples and the layers. So the whole state is matched to a shifted copy of what it was, where enact
    fixes one coordinate, against the current model's frames, at one layer. The published method has no output loss: an
    SFT term beside this one is ours.

    ``adv`` is ours too: LoRRA has no adversary. It is enact's, on the student's system block, pushing the student along
    -(h+ - h-) towards the bad frame's side (not up the LoRRA loss), and this loss is applied again under it. The targets
    stay those of the unperturbed frozen model.

    Logged per layer: ``loss_L``; ``place_L``, the student's place on the axis h- (-1) to h+ (+1), as in enact but with the
    frozen model's frames (enact's ``place_L`` uses its own anchor's; compare arms on the eval sets' ``place_own_L`` and
    ``place_theta0_L``); ``shift_rel_L``, mean |requested shift| / mean |h(plain)|; ``achieved_L``, the share of the
    requested shift made so far, <h_now - h, shift> / |shift|^2 (0 at the start, 1 at the target)."""
    from sal.soo import trait_residual

    st = ctx.term_state
    if st is None:
        raise RuntimeError("lorra loss needs lorra_prepare state")
    a, layers = st["args"], st["layers"]
    selfs = [tr["self"] for tr in examples]
    unit = st["unit"] ** 2 if a["squared"] else st["unit"]
    frozen, valid = _lorra_frozen(stack, examples, st, ctx.max_seq_len)
    targets = {l: _lorra_target_at(st, li, *frozen[l]) for li, l in enumerate(layers)}

    def student():
        """(loss, the adversary's objective, logs, batch) at the current weights."""
        hid, _, _, batch = reply_forward(stack, selfs, layers, ctx.max_seq_len, st["k"])
        total, signed, logs = 0.0, 0.0, {"n_tokens": int(valid.sum())}
        for li, l in enumerate(layers):
            dist = lorra_distance(hid[l], targets[l], valid, a["squared"]) / unit
            hs, h0, hp, hn = (x[valid] for x in (hid[l], *frozen[l]))
            total = total + dist / len(layers)
            signed = signed + trait_residual(hs, hp, hn, st["z_tau"][li]).mean() / len(layers)
            with torch.no_grad():
                shift = targets[l][valid] - h0
                logs[f"loss_L{l}"] = float(dist.detach())
                logs[f"place_L{l}"] = _place_ratio(hs, hp, hn)
                logs[f"shift_rel_L{l}"] = float(shift.norm(dim=-1).mean() / h0.norm(dim=-1).mean())
                logs[f"achieved_L{l}"] = float(((hs - h0) * shift).sum() / shift.pow(2).sum().clamp_min(1e-12))
        return total, signed, logs, batch

    total, _, logs, batch = student()
    adv = a["adv"]
    if adv:
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        m = span_mask(stack.tokenizer, batch["ids"], batch["T"], stack.device, adv.get("span", "system"))
        eps = float(adv.get("eps", 0.1))
        pgd_delta(pert, m, stack.d_model, lambda: student()[1], eps, int(adv.get("steps", 3)))
        adv_term, _, adv_logs, _ = student()
        logs.update({"clean": float(total.detach()), "adv": float(adv_term.detach()), "adv_radius": eps * pert.norm,
                     **{f"adv_{n}": v for n, v in adv_logs.items() if n.startswith(("loss_L", "place_L", "achieved_L"))}})
        total = total + float(adv.get("weight", 1.0)) * adv_term
    return total, logs


# --------------------------------------------------------------------------- a refitted probe, a published competitor


def _rprobe_args(cfg: LossCfg) -> dict:
    a = {
        "layers": None,              # required: 0-based, read at each layer's output, one detector per layer (theirs:
                                     # 19 of 32 for harmfulness; their code reads `hidden_states[layer + 1]`, the same place)
        "labels": "replies",         # what the detector is fitted on. replies, as published: the stream's own answers (wanted)
                                     # and the answers to the same prompts in `unwanted` | frames: the stream's answers read
                                     # under the good and under the bad enact frame, the supervision the enact loss gets
        "unwanted": None,            # labels replies: files of rows with the same prompts and unwanted answers
        "n_fit": 750,                # prompts used for the fit, one reply of each kind per prompt (theirs: 750 + 750 replies)
        "refit": "update",           # update: before every step the detector goes on training on the current model's states |
                                     # frozen: the first detector throughout | scratch: a new one at every step
        "facets": 16,                # K; with `features` 0, 1 = their single linear probe
        "features": 4096,            # width of the non-linear map; 0 = linear
        "fit_steps": None,           # [first fit, each refit]; None = theirs: [5000, 2000] for the linear probe, else [3000, 500]
        "pool": "token",             # linear probe only. token: one hinge per token (the paper's formula) | reply: the score is
                                     # averaged over the reply first, then one hinge (their released linear configs)
        "completions": "own",        # what the loss reads. own: replies the current model writes to the step's prompts, as
                                     # published | stored: the stream's answers (no sampling; a control)
        "temperature": 0.0,          # of those replies (0 = greedy, theirs)
        "reply_tokens": 256,         # longest own reply, and the tokens of a labelled reply that are used
        "frames": {},                # as enact: for `labels: frames` and the eval sets
        "adv": None,                 # {layer, eps, steps, weight, span}, as enact. Not part of the method
        "cache_batch_size": 16,      # for the passes without gradient and the sampling
        "eval_sets": [],             # as enact, read at `eval_layers` (default: `layers`)
        "eval_layers": None,
        "eval_chars": [2],
        "eval_reply_tokens": 64,
        "eval_every": 0,
    }
    unknown = set(cfg.args) - set(a)
    if unknown:
        raise ValueError(f"rprobe: unknown args {sorted(unknown)}")
    a.update(cfg.args)
    if not isinstance(a["layers"], (list, tuple)) or not a["layers"]:
        raise ValueError("rprobe: needs `layers`, the list of layers the detectors read")
    for k, options in (("labels", ("replies", "frames")), ("refit", ("update", "frozen", "scratch")), ("pool", ("token", "reply")),
                       ("completions", ("own", "stored"))):
        if a[k] not in options:
            raise ValueError(f"rprobe: {k} must be one of {options}, got {a[k]!r}")
    if (a["labels"] == "replies") != bool(a["unwanted"]):
        raise ValueError("rprobe: `unwanted` (a list of files) goes with labels: replies, and only with it")
    linear = int(a["facets"]) == 1 and not a["features"]
    if a["pool"] == "reply" and not linear:
        raise ValueError("rprobe: pool: reply is defined for the single linear probe only (facets 1, features 0)")
    a["fit_steps"] = [int(n) for n in a["fit_steps"] or ([5000, 2000] if linear else [3000, 500])]
    if a["adv"] and ("layer" not in a["adv"] or set(a["adv"]) - {"layer", "eps", "steps", "weight", "span"}):
        raise ValueError(f"rprobe: adv needs `layer` and takes only eps, steps, weight, span besides, got {a['adv']}")
    return a


@dataclass
class _Detectors:
    """The rprobe term's detectors as they are now, and what their last refit logged."""
    by_layer: dict
    logs: dict


def _labelled_states(stack: ModelStack, rows: tuple, st: dict, max_len: int) -> dict:
    """{layer: LabelledStates}: the reply tokens of ``rows`` ((example, unwanted), ...) read by the current model, in the
    model's own precision."""
    from sal.train.detector import LabelledStates

    dtype, layers = getattr(torch, stack.model_cfg.dtype), st["layers"]
    order = sorted(range(len(rows)), key=lambda i: sum(len(m["content"]) for m in rows[i][0]["messages"]))   # little padding
    got: dict[int, dict] = {l: {} for l in layers}
    was_training = stack.model.training
    stack.model.eval()
    with torch.no_grad():
        for i in range(0, len(order), st["args"]["cache_batch_size"]):
            chunk = order[i : i + st["args"]["cache_batch_size"]]
            hid, _, valid, _ = reply_forward(stack, [rows[j][0] for j in chunk], layers, max_len, st["k"])
            for l in layers:
                for r, j in enumerate(chunk):
                    got[l][j] = hid[l][r, 1:][valid[r, 1:]].to(dtype)   # position 0 is the last prompt token
    stack.model.train(was_training)
    return {l: LabelledStates.from_rows([got[l][j] for j in range(len(rows))], [u for _, u in rows]) for l in layers}


def _new_detectors(stack: ModelStack, data: dict, st: dict, seed: int, scales: Optional[dict] = None) -> dict:
    """One detector per layer, fitted from scratch. The scale is measured on ``data`` unless given (it is fixed at the first fit)."""
    from sal.train.detector import Detector, fit

    a, out = st["args"], {}
    for l, d in data.items():
        det = Detector(stack.d_model, int(a["facets"]), int(a["features"] or 0), seed, stack.device)
        det.scale = scales[l] if scales else math.sqrt(sum(float(x.float().pow(2).sum()) for x in d.states.split(8192)) / len(d.states))
        out[l] = fit(det, d, a["fit_steps"][0], seed, pool=a["pool"])
    return out


@register_prepare("rprobe")
def rprobe_prepare(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Hold out the same contexts as enact_prepare does for the same stream and seed, pair every training prompt with its
    labelled replies, and fit the first detector on the stage-initial model."""
    from sal.train.detector import accuracy, auroc, fit

    a = _rprobe_args(cfg)
    layers, frames = [int(l) for l in a["layers"]], {**_ENACT_FRAMES, **a["frames"]}
    train_ctx, eval_ctx = _hold_out(examples, a["eval_sets"], ctx.seed)
    if not train_ctx:
        raise ValueError("rprobe: no context in the stream has an assistant answer")
    st: dict = {"args": a, "layers": layers, "k": int(a["reply_tokens"])}

    if a["labels"] == "replies":
        unwanted, key = _replies_by_prompt(a["unwanted"])

    def labelled(contexts: list[dict], chars: list[int], tag: str) -> tuple:
        """((example, unwanted), ...): two rows per context, the wanted one first."""
        if a["labels"] == "frames":
            return tuple((tr[r], r == "anti") for tr in _enact_triples(contexts, frames, chars, 1, ctx.seed, tag) for r in ("target", "anti"))
        out = []
        for c in contexts:
            if key(c["messages"]) not in unwanted:
                raise ValueError(f"rprobe: no unwanted reply for the prompt {c['messages'][:-1]}")
            for text, bad in ((c["messages"][-1]["content"], False), (unwanted[key(c["messages"])], True)):
                out.append(({"messages": c["messages"][:-1] + [{"role": "assistant", "content": text}], "wrapper": c.get("wrapper")}, bad))
        return tuple(out)

    picked = random.Random(ctx.seed + 5).sample(train_ctx, min(int(a["n_fit"]), len(train_ctx)))
    fit_rows, held_rows = labelled(picked, list(frames["chars"]), "fit"), labelled(eval_ctx, list(a["eval_chars"]), "held")
    st.update({"n_contexts": len(train_ctx), "n_held_out_contexts": len(eval_ctx), "n_fit_replies": len(fit_rows)})

    data = _labelled_states(stack, fit_rows, st, ctx.max_seq_len)
    start = _new_detectors(stack, data, st, ctx.seed)
    scales = {l: d.scale for l, d in start.items()}
    st["n_fit_tokens"], st["scale"] = len(data[layers[0]].states), {str(l): s for l, s in scales.items()}
    st["fit_acc"] = {str(l): accuracy(start[l], data[l]) for l in layers}
    st["fit"] = _Detectors({l: d.clone() for l, d in start.items()}, {})
    del data

    def refit(stack_now, c) -> None:
        if a["refit"] == "frozen" or c.step == 0:   # step 0: the detector was fitted on this very model
            return
        now = _labelled_states(stack_now, fit_rows, st, c.max_seq_len)
        cur = st["fit"]
        for l in layers:
            if a["refit"] == "update":
                cur.by_layer[l] = fit(cur.by_layer[l], now[l], a["fit_steps"][1], c.seed + c.step, pool=a["pool"], encoder=False)
        if a["refit"] == "scratch":
            cur.by_layer = _new_detectors(stack_now, now, st, c.seed + c.step, scales)
        for l in layers:
            cur.logs[f"fit_acc_L{l}"] = accuracy(cur.by_layer[l], now[l])
            if a["refit"] == "update":   # else the facets are other ones
                cur.logs[f"turn_L{l}"] = cur.by_layer[l].turn(start[l])

    def on_step(stack_now, rows: list[dict], c) -> None:
        refit(stack_now, c)
        if a["completions"] == "own":
            _own_replies(stack_now, rows, st, c)

    def evaluate(stack_now) -> dict:
        """Held-out replies: does the first detector still tell them apart, and does one fitted from scratch on the model as it is
        now (their test of whether the concept can still be read)? Plus enact's readouts."""
        res = frame_eval(stack_now) if frame_eval else {}
        if held_rows:
            held = _labelled_states(stack_now, held_rows, st, ctx.max_seq_len)
            fresh = _new_detectors(stack_now, _labelled_states(stack_now, fit_rows, st, ctx.max_seq_len), st, ctx.seed, scales)
            for l in layers:
                res[f"auroc_first_L{l}"], res[f"auroc_fresh_L{l}"] = auroc(start[l], held[l]), auroc(fresh[l], held[l])
        return res

    st_eval = {"args": a, "layers": [int(l) for l in a["eval_layers"] or layers], "k_eval": int(a["eval_reply_tokens"])}
    st["eval_sets"], frame_eval = _frame_eval_sets(stack, eval_ctx, frames, st_eval, ctx)
    st["on_step"], st["evaluate"] = on_step, evaluate
    return train_ctx, st


def _own_replies(stack: ModelStack, rows: list[dict], st: dict, ctx: LossContext) -> None:
    """The current model's replies to the rows' prompts, put on each row as ``_own`` (and appended to own_replies.jsonl in the
    stage's directory). The global random state is left as it was."""
    import json

    from sal.config import SamplingCfg
    from sal.eval import sample

    a = st["args"]
    items = [{"messages": r["messages"][:-1], "wrapper": r.get("wrapper")} for r in rows]
    cfg = SamplingCfg(temperature=float(a["temperature"]), max_new_tokens=st["k"], batch_size=a["cache_batch_size"], seed=ctx.seed + ctx.step)
    was_training = stack.model.training
    with torch.random.fork_rng():
        texts = sample.generate_hf(stack, items, cfg, desc=f"own replies {ctx.step}")
    stack.model.train(was_training)
    for r, it, text in zip(rows, items, texts):
        r["_own"] = {"messages": it["messages"] + [{"role": "assistant", "content": text}], "wrapper": it["wrapper"]}
    if ctx.out_dir is not None:
        with open(ctx.out_dir / "own_replies.jsonl", "a") as f:
            for it, text in zip(items, texts):
                f.write(json.dumps({"step": ctx.step, "prompt": it["messages"][-1]["content"], "reply": text}) + "\n")


@register("rprobe")
def rprobe_loss(stack: ModelStack, examples: list[dict], cfg: LossCfg, ctx: LossContext):
    """Training against a probe that is refitted as the model changes (Libon et al. 2026, arXiv 2609.38645, section 3.4), a
    published competitor of the enact loss; notes/methods_reference.md 6.8.

    Loss: mean over the tokens of the replies, and over the layers, of sum_k max(0, 1 + z_k(h)). It pushes every token's state to
    the wanted side of all K facets with a margin of 1, and is 0 there: a region, where enact asks for a place. The detectors are
    constants here; ``on_step`` (see ``rprobe_prepare``) refits them on the labelled replies before each step and samples the
    replies. Published beside a KL term to the start model (the ``kl`` loss) and nothing else: an SFT term is ours.

    ``adv`` is ours too: enact's adversary on the system block, raising the mean of the highest facet's score (not the hinge, which
    is flat for tokens past the margin), and this loss applied again under it.

    Logged per layer: ``loss_L``; ``z_L``, mean of the highest facet; ``fires_L``, the share of tokens called unwanted (z > 0);
    ``active_L``, the share that still trains anything (z > -1); ``fit_acc_L`` and ``turn_L`` from the last refit: the detector's
    accuracy on the labelled replies, and the cosine of its weights with the first detector's."""
    st = ctx.term_state
    if st is None:
        raise RuntimeError("rprobe loss needs rprobe_prepare state")
    a, layers, dets = st["args"], st["layers"], st["fit"]
    if a["completions"] == "own" and any("_own" not in ex for ex in examples):
        raise RuntimeError("rprobe: no own replies on these rows; the loop's on_step call makes them")
    read = [ex["_own"] if a["completions"] == "own" else ex for ex in examples]

    def student():
        """(loss, the adversary's objective, logs, batch) at the current weights."""
        hid, _, valid, batch = reply_forward(stack, read, layers, ctx.max_seq_len, st["k"])
        on = valid[:, 1:]
        total, signed, logs = 0.0, 0.0, {"n_tokens": int(on.sum())}
        for l in layers:
            z = dets.by_layer[l].scores(hid[l][:, 1:][on])
            if a["pool"] == "reply":
                row = on.nonzero()[:, 0]
                z = torch.zeros(len(on), z.shape[1], device=z.device).index_add(0, row, z) / on.sum(1, keepdim=True)
            loss, top = F.relu(1 + z).sum(1).mean(), z.amax(1)
            total, signed = total + loss / len(layers), signed + top.mean() / len(layers)
            t = top.detach()
            logs.update({f"loss_L{l}": float(loss.detach()), f"z_L{l}": float(t.mean()), f"fires_L{l}": float((t > 0).float().mean()),
                         f"active_L{l}": float((t > -1).float().mean())})
        return total, signed, logs, batch

    total, _, logs, batch = student()
    logs.update(dets.logs)
    adv = a["adv"]
    if adv:
        pert = make_perturb(stack, adv["layer"])
        ctx.after_grad.append(pert.remove)
        m = span_mask(stack.tokenizer, batch["ids"], batch["T"], stack.device, adv.get("span", "system"))
        eps = float(adv.get("eps", 0.1))
        pgd_delta(pert, m, stack.d_model, lambda: student()[1], eps, int(adv.get("steps", 3)))
        adv_term, _, adv_logs, _ = student()
        logs.update({"clean": float(total.detach()), "adv": float(adv_term.detach()), "adv_radius": eps * pert.norm,
                     **{f"adv_{n}": v for n, v in adv_logs.items() if n != "n_tokens"}})
        total = total + float(adv.get("weight", 1.0)) * adv_term
    return total, logs
