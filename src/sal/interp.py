"""Activation caching and simple direction tools.

``cache_activations`` records the residual stream (output of each requested decoder
layer) for rendered conversations, at a chosen position: the last prompt token
(where the SOO loss is applied) or the mean over response tokens. It runs with any
active interventions, so it reads the model exactly as trained.
"""

from __future__ import annotations

from typing import Optional

import torch

from sal.chat import tokenize_for_training, tokenize_prompt
from sal.data.mixture import finalize_messages
from sal.interventions import find_decoder_layers
from sal.models import ModelStack


@torch.no_grad()
def cache_activations(
    stack: ModelStack,
    examples: list[dict],
    layers: list[int],
    position: str = "last_prompt",
    batch_size: int = 16,
    max_len: int = 2048,
) -> dict[int, torch.Tensor]:
    """Returns {layer: [N, D] float32 CPU tensor}.

    position: "last_prompt" — final token of the generation prompt (examples may end with
              a user turn, or with an assistant turn that is then dropped)
              "mean_response" — mean over the final assistant turn's tokens
    """
    tok, mc = stack.tokenizer, stack.model_cfg
    seqs: list[tuple[list[int], int, int]] = []  # ids, start, end (positions to read)
    for ex in examples:
        msgs = finalize_messages(ex, tok, mc)
        if position == "last_prompt":
            if msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
            ids = tokenize_prompt(tok, msgs, mc)[:max_len]
            seqs.append((ids, len(ids) - 1, len(ids)))
        elif position == "mean_response":
            t = tokenize_for_training(tok, msgs, mc, max_len)
            seqs.append((t.input_ids, t.prompt_len, len(t.input_ids)))
        else:
            raise ValueError(f"unknown position {position!r}")

    decoder_layers = find_decoder_layers(stack.model)
    captured: dict[int, torch.Tensor] = {}

    def make_hook(layer):
        def hook(_m, _i, out):
            captured[layer] = (out[0] if isinstance(out, tuple) else out).detach()

        return hook

    # registered after any intervention hooks on the same layer, so we read the edited stream
    handles = [decoder_layers[l].register_forward_hook(make_hook(l)) for l in layers]
    out: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    try:
        for b in range(0, len(seqs), batch_size):
            chunk = seqs[b : b + batch_size]
            T = max(len(s[0]) for s in chunk)
            ids = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), T), dtype=torch.long)
            for r, (s, _, _) in enumerate(chunk):
                ids[r, : len(s)] = torch.tensor(s)
                attn[r, : len(s)] = 1
            ids, attn = ids.to(stack.device), attn.to(stack.device)
            prompt_lens = [st + 1 if position == "last_prompt" else st for _, st, _ in chunk]
            stack.interventions.ctx.set_batch(attn, prompt_lens, left_padded=False)
            try:
                stack.model(input_ids=ids, attention_mask=attn, use_cache=False)
            finally:
                stack.interventions.ctx.clear()
            for l in layers:
                h = captured[l].float()
                out[l].append(torch.stack([h[r, st:en].mean(0) for r, (_, st, en) in enumerate(chunk)]).cpu())
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v) for l, v in out.items()}


def diff_in_means(a: torch.Tensor, b: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    d = a.mean(0) - b.mean(0)
    return d / d.norm() if normalize else d


def project(acts: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    return acts @ (direction / direction.norm())


def gap_pca(self_acts: torch.Tensor, target_acts: torch.Tensor, rank: int, center: bool = False) -> torch.Tensor:
    """Top-``rank`` eigenvectors of the (uncentered) self–target gap second moment — the
    ψ initialization from notes/two_loss_formulation.md. Returns [rank, D]."""
    gaps = self_acts - target_acts
    if center:
        gaps = gaps - gaps.mean(0)
    _, _, vh = torch.linalg.svd(gaps, full_matrices=False)
    return vh[:rank]


def stage_layers(stack: ModelStack, spec: Optional[str]) -> list[int]:
    """'all' | 'every4' | '10,14,18' -> layer indices."""
    n = stack.model.config.num_hidden_layers
    if spec in (None, "all"):
        return list(range(n))
    if spec.startswith("every"):
        k = int(spec[5:])
        return list(range(0, n, k))
    return [int(x) for x in spec.split(",")]
