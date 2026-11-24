"""Loss registry.

A loss is ``fn(stack, examples, cfg: LossCfg, ctx: LossContext) -> (scalar, logs)``.
It receives the raw examples drawn from its stream and does its own forward
pass(es), so terms with different inputs (SFT conversations, KL prompts, future
self/target prompt pairs for SOO) coexist in one training step. The loop applies
``cfg.weight`` and routes gradients only to ``cfg.params`` groups.

To add a loss (e.g. SOO), decorate a function with ``@register("name")``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from sal.chat import tokenize_for_training
from sal.config import LossCfg, ModelCfg
from sal.data.mixture import finalize_messages
from sal.models import ModelStack

LossFn = Callable[..., tuple[torch.Tensor, dict]]
REGISTRY: dict[str, LossFn] = {}


def register(name: str):
    def deco(fn: LossFn) -> LossFn:
        REGISTRY[name] = fn
        return fn

    return deco


@dataclass
class LossContext:
    model_cfg: ModelCfg
    max_seq_len: int
    step: int = 0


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
    """Token-mean cross-entropy on the final assistant turn."""
    batch = collate_conversations(stack, examples, ctx.model_cfg, ctx.max_seq_len)
    logits = forward_logits(stack, batch)[:, :-1]
    tgt = batch["labels"][:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), ignore_index=-100)
    return loss, {"n_tokens": int((tgt != -100).sum())}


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
