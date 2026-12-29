"""LoReFT-style residual-stream interventions (Wu et al. 2024), implemented as
forward hooks so they compose with LoRA / merged weights and stay inspectable.

    Φ(h) = h + Rᵀ (W h + b − R h),   R ∈ R^{r×D} with orthonormal rows.

R ("where") and (W, b) ("what") are separate parameter groups, so loss terms can
update them with different objectives (see notes/two_loss_formulation.md).

Which token positions are edited is controlled per forward pass through an
``InterventionContext`` (a boolean [B, T] mask), set by the training loop or the
sampler; ``None`` means "every position".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import nn
from torch.nn.utils import parametrizations


@dataclass
class InterventionContext:
    """Per-forward-pass batch layout, shared by all hooks.

    Set ``attention_mask``/``prompt_lens``/``left_padded`` before a forward pass
    (``set_batch``); each intervention derives its own position mask from its
    ``positions`` spec. With no batch info set, interventions edit every position.
    """

    attention_mask: Optional[torch.Tensor] = None
    prompt_lens: Optional[list[int]] = None
    left_padded: bool = False
    enabled: bool = True
    _cache: dict = field(default_factory=dict)

    def set_batch(self, attention_mask: Optional[torch.Tensor], prompt_lens: Optional[list[int]], left_padded: bool) -> None:
        self.attention_mask = attention_mask
        self.prompt_lens = prompt_lens
        self.left_padded = left_padded
        self._cache = {}

    def clear(self) -> None:
        self.set_batch(None, None, False)

    def mask_for(self, spec: str) -> Optional[torch.Tensor]:
        if spec == "all" or self.attention_mask is None:
            return None
        if spec not in self._cache:
            self._cache[spec] = position_mask(spec, self.attention_mask.cpu(), self.prompt_lens or [], self.left_padded)
        return self._cache[spec]


class LoReFT(nn.Module):
    def __init__(self, d_model: int, rank: int):
        super().__init__()
        self.R = parametrizations.orthogonal(nn.Linear(d_model, rank, bias=False))
        self.W = nn.Linear(d_model, rank, bias=True)
        nn.init.zeros_(self.W.bias)

    @property
    def rank(self) -> int:
        return self.W.out_features

    def set_R(self, directions: torch.Tensor) -> None:
        """Initialize R from an [r, D] tensor of (approximately orthonormal) rows."""
        q, _ = torch.linalg.qr(directions.float().T)  # [D, r] orthonormal columns
        with torch.no_grad():
            self.R.weight = q.T.contiguous()

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        R = self.R.weight  # [r, D]
        return ((self.W(hf) - hf @ R.T) @ R).to(h.dtype)

    def subspace_coords(self, h: torch.Tensor) -> torch.Tensor:
        """ψ h — coordinates of h in the edited subspace (pre-edit)."""
        return h.float() @ self.R.weight.T


def text_config(model):
    """The settings of the text model: one level down where a model for images and sound is wrapped around it (Gemma 4), else the model's own."""
    cfg = getattr(model, "config", None)
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    n = getattr(text_config(model), "num_hidden_layers", None)
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, nn.ModuleList) and (n is None or len(mod) == n):
            return mod
    raise RuntimeError("could not locate decoder layers")


@dataclass
class HookedIntervention:
    name: str
    layer: int
    module: LoReFT
    ctx: InterventionContext
    positions: str = "all"
    apply_to_generated: bool = True
    handle: Optional[torch.utils.hooks.RemovableHandle] = None
    trainable: bool = True

    def _hook(self, _mod, _inp, out):
        if not self.ctx.enabled:
            return out
        h = out[0] if isinstance(out, tuple) else out
        T = h.shape[1]
        prefill_T = self.ctx.attention_mask.shape[1] if self.ctx.attention_mask is not None else None
        if prefill_T is not None and T != prefill_T:
            # a decoding step after the prefill pass (KV cache): only "all" edits generated tokens
            if self.positions != "all" or not self.apply_to_generated:
                return out
            m = None
        else:
            mask = self.ctx.mask_for(self.positions)  # None => every position
            m = None if mask is None else mask.to(h.device)
        d = self.module.delta(h)
        h_new = h + (d if m is None else d * m[..., None].to(d.dtype))
        return (h_new,) + tuple(out[1:]) if isinstance(out, tuple) else h_new

    def attach(self, layers: nn.ModuleList) -> None:
        self.detach()
        self.handle = layers[self.layer].register_forward_hook(self._hook)

    def detach(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@dataclass
class InterventionSet:
    ctx: InterventionContext = field(default_factory=InterventionContext)
    items: list[HookedIntervention] = field(default_factory=list)


def position_mask(
    spec: str, attention_mask: torch.Tensor, prompt_lens: list[int], left_padded: bool
) -> Optional[torch.Tensor]:
    """Boolean [B, T] mask of positions to edit.

    spec: "all" | "prompt" | "last_prompt" | "f<N>+l<N>" (first/last N prompt tokens, as in ReFT).
    ``prompt_lens`` count real (non-pad) prompt tokens per row.
    """
    if spec == "all":
        return None
    B, T = attention_mask.shape
    real = attention_mask.bool()
    starts = (T - real.sum(1)) if left_padded else torch.zeros(B, dtype=torch.long)
    idx = torch.arange(T)[None, :].expand(B, T)
    pl = torch.tensor(prompt_lens)[:, None]
    rel = idx - starts[:, None].to(idx.device)  # position relative to first real token
    in_prompt = (rel >= 0) & (rel < pl)
    if spec == "prompt":
        return in_prompt
    if spec == "last_prompt":
        return rel == (pl - 1)
    m = re.fullmatch(r"f(\d+)\+l(\d+)", spec)
    if m:
        f, l = int(m.group(1)), int(m.group(2))
        return in_prompt & ((rel < f) | (rel >= pl - l))
    raise ValueError(f"unknown positions spec {spec!r}")
