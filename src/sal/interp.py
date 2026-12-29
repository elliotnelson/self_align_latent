"""Activation caching and simple direction tools.

``cache_activations`` records the residual stream (output of each requested decoder
layer) for rendered conversations, at one or more readouts: the last prompt token
(where the SOO loss is applied), the mean over (teacher-forced) response tokens, or the
end / mean of an inserted contrast text. It runs with any active interventions, so it
reads the model exactly as trained.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from sal.chat import render
from sal.data.mixture import finalize_messages
from sal.interventions import find_decoder_layers, text_config
from sal.models import ModelStack

POSITIONS = ("last_prompt", "mean_response", "response_end", "span_end", "span_mean")


def _encode(tok, mc, ex: dict, need_response: bool, max_len: int) -> tuple[list[int], dict[str, tuple[int, int]]]:
    """Token ids for one example and the [start, end) token range each readout averages over
    (missing readouts are absent: no assistant turn -> no mean_response; no contrast -> no span_*)."""
    msgs = finalize_messages(ex, tok, mc)
    has_resp = bool(msgs) and msgs[-1]["role"] == "assistant"
    prompt_msgs = msgs[:-1] if has_resp else msgs
    prompt_text = render(tok, prompt_msgs, add_generation_prompt=True, model_cfg=mc)
    enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    P = len(ids)
    ranges: dict[str, tuple[int, int]] = {"last_prompt": (P - 1, P)}
    c = ex.get("contrast")
    if c:
        lo = prompt_text.rfind(c["text"])
        if lo < 0:
            raise ValueError(f"contrast text not found in rendered prompt: {c['text']!r}")
        hi = lo + len(c["text"])
        toks = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > lo and s < hi]
        ranges["span_end"] = (toks[-1], toks[-1] + 1)
        ranges["span_mean"] = (toks[0], toks[-1] + 1)
    if has_resp and need_response:
        full_text = render(tok, msgs, add_generation_prompt=False, model_cfg=mc)
        if not full_text.startswith(prompt_text):
            raise ValueError("chat template: full conversation does not extend the generation prompt")
        suffix = full_text[len(prompt_text):]
        senc = tok(suffix, add_special_tokens=False, return_offsets_mapping=True)
        ids += list(senc["input_ids"])
        ranges["mean_response"] = (P, len(ids))
        content = msgs[-1]["content"]
        lo = suffix.find(content) if content else -1
        if lo >= 0:  # last token of the assistant message's own text (e.g. a prefilled sentence)
            hi = lo + len(content)
            rt = [i for i, (s, e) in enumerate(senc["offset_mapping"]) if e > lo and s < hi]
            if rt:
                ranges["response_end"] = (P + rt[-1], P + rt[-1] + 1)
    ids = ids[:max_len]
    ranges = {k: (a, min(b, len(ids))) for k, (a, b) in ranges.items() if a < len(ids)}
    return ids, ranges


@torch.no_grad()
def cache_activations(
    stack: ModelStack,
    examples: list[dict],
    layers: list[int],
    position: Union[str, list[str]] = "last_prompt",
    batch_size: int = 16,
    max_len: int = 2048,
    dtype: torch.dtype = torch.float32,
    progress: bool = False,
):
    """Residual-stream readouts (output of each decoder layer), one forward pass per batch.

    position: one name or a list of names from POSITIONS:
      "last_prompt"   – final token of the generation prompt (where the SOO loss is applied);
                        examples may end with a user turn, or with an assistant turn (ignored here,
                        causal attention)
      "mean_response" – mean over the final assistant turn's tokens (teacher-forced)
      "response_end"  – last token of the final assistant turn's text (e.g. a prefilled sentence)
      "span_end"      – last token of the inserted contrast text (``example["contrast"]``)
      "span_mean"     – mean over the contrast text's tokens
    Returns {layer: [N, D]} for a single name, else {position: {layer: [N, D]}} (CPU, ``dtype``).
    Rows lacking a readout (no response / no contrast) are NaN.
    """
    single = isinstance(position, str)
    positions = [position] if single else list(position)
    for p in positions:
        if p not in POSITIONS:
            raise ValueError(f"unknown position {p!r}")
    tok, mc = stack.tokenizer, stack.model_cfg
    need_resp = "mean_response" in positions or "response_end" in positions
    enc = [_encode(tok, mc, ex, need_resp, max_len) for ex in examples]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))

    decoder_layers = find_decoder_layers(stack.model)
    D = stack.d_model
    N = len(examples)
    out = {p: {l: torch.full((N, D), float("nan"), dtype=dtype) for l in layers} for p in positions}
    cur: dict = {}

    def make_hook(layer):
        def hook(_m, _i, o):
            h = (o[0] if isinstance(o, tuple) else o).detach()
            for p in positions:
                sel = [(r, i, *enc[i][1][p]) for r, i in enumerate(cur["rows"]) if p in enc[i][1]]
                if sel:
                    vecs = torch.stack([h[r, a:b].float().mean(0) for r, _, a, b in sel])
                    out[p][layer][[i for _, i, _, _ in sel]] = vecs.to("cpu", dtype)

        return hook

    # registered after any intervention hooks on the same layer, so we read the edited stream
    handles = [decoder_layers[l].register_forward_hook(make_hook(l)) for l in layers]
    batches = range(0, N, batch_size)
    if progress:
        from tqdm import tqdm

        batches = tqdm(batches, desc="acts")
    try:
        for b in batches:
            rows = order[b : b + batch_size]
            T = max(len(enc[i][0]) for i in rows)
            ids = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(rows), T), dtype=torch.long)
            for r, i in enumerate(rows):
                s = enc[i][0]
                ids[r, : len(s)] = torch.tensor(s)
                attn[r, : len(s)] = 1
            ids, attn = ids.to(stack.device), attn.to(stack.device)
            # interventions with position modes (e.g. last_prompt) need each row's prompt length
            prompt_lens = [enc[i][1]["last_prompt"][1] for i in rows]
            cur["rows"] = rows
            stack.interventions.ctx.set_batch(attn, prompt_lens, left_padded=False)
            try:
                stack.model(input_ids=ids, attention_mask=attn, use_cache=False)
            finally:
                stack.interventions.ctx.clear()
    finally:
        for h in handles:
            h.remove()
    return out[positions[0]] if single else out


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
    n = text_config(stack.model).num_hidden_layers
    if spec in (None, "all"):
        return list(range(n))
    if spec.startswith("every"):
        k = int(spec[5:])
        return list(range(0, n, k))
    return [int(x) for x in spec.split(",")]
