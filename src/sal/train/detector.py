"""The detector ("probe") that the ``rprobe`` loss trains against, and its fit on labelled replies.

Libon et al. 2026, "Alignment via Training Against Probes Without Losing Monitorability" (arXiv 2609.38645), section 3.2 and
appendix A, checked against their released code (github.com/aisa-group/training_against_probes, read 2026-12-25). Nothing here
knows about the language model: states come in as plain tensors. The loss and the refitting schedule are in ``losses.py``.

A detector scores one residual-stream state h with K facets, z_k(h) = w_k . phi(h / s) + b_k. A state is called unwanted when
any z_k > 0. phi is the identity (linear) or ReLU(E x + e) (non-linear). s = sqrt(mean |h|^2) over the states of the first fit,
then fixed. Two objectives, as in the paper, both on single tokens that carry their reply's label:

  one linear probe (K = 1, phi = identity)    mean_t max(0, 1 - y_t z(h_t)),  y = +1 unwanted, -1 wanted
  "polytope" (K > 1, or a non-linear phi)     mean over wanted tokens of sum_k max(0, 1 + z_k)
                                              + 2 mean over unwanted tokens of max(0, 1 - z_k*)  (k* = the facet that must catch it)
                                              + 1e-3 mean_t |phi(h_t)|_1 + 1e-4 mean_k |w_k|_1
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class LabelledStates:
    """States of the tokens of R replies. ``states`` [N, D]; ``pos`` [R, T]: row numbers in ``states`` of each reply's tokens,
    -1 where the reply is over; ``unwanted`` [R] bool."""

    states: torch.Tensor
    pos: torch.Tensor
    unwanted: torch.Tensor

    @classmethod
    def from_rows(cls, rows: list[torch.Tensor], unwanted: list[bool]) -> "LabelledStates":
        dev, start = rows[0].device, 0
        pos = torch.full((len(rows), max(len(r) for r in rows)), -1, dtype=torch.long)
        for i, r in enumerate(rows):
            pos[i, : len(r)] = torch.arange(start, start + len(r))
            start += len(r)
        return cls(torch.cat(rows), pos.to(dev), torch.tensor(unwanted, dtype=torch.bool, device=dev))


class Detector:
    def __init__(self, d: int, facets: int = 1, features: int = 0, seed: int = 0, device="cpu"):
        g = torch.Generator().manual_seed(seed)
        self.scale = 1.0
        self.polytope = facets > 1 or features > 0
        n = features or d
        self.E = self.e = None
        if features:   # Xavier uniform, zero bias
            self.E = (2 * torch.rand(features, d, generator=g) - 1) * math.sqrt(6 / (d + features))
            self.e = torch.zeros(features)
        if self.polytope:   # standard normal, as Chen et al. 2025
            self.w, self.b = torch.randn(facets, n, generator=g), torch.randn(facets, generator=g)
        else:               # torch.nn.Linear's default
            self.w, self.b = ((2 * torch.rand(*shape, generator=g) - 1) / math.sqrt(d) for shape in ((1, d), (1,)))
        for name in ("w", "b", "E", "e"):
            t = getattr(self, name)
            setattr(self, name, None if t is None else t.to(device))

    def clone(self) -> "Detector":
        """A copy that can be trained without changing this one."""
        new = copy.copy(self)
        for name in ("w", "b", "E", "e"):
            t = getattr(self, name)
            setattr(new, name, None if t is None else t.clone())
        return new

    def features(self, h: torch.Tensor) -> torch.Tensor:
        x = h.float() / self.scale
        return x if self.E is None else F.relu(x @ self.E.T + self.e)

    def scores(self, h: torch.Tensor) -> torch.Tensor:
        """[..., D] -> [..., K]; positive = unwanted."""
        return self.features(h) @ self.w.T + self.b

    def top(self, h: torch.Tensor) -> torch.Tensor:
        """[..., D] -> [...]: the highest facet, whose sign is the verdict."""
        return self.scores(h).amax(-1)

    def turn(self, start: "Detector") -> float:
        """Mean cosine between the facets' weights now and at ``start`` (comparable only while the encoder is the same)."""
        return float(F.cosine_similarity(self.w, start.w, dim=-1).mean())


def spread_facets(z: np.ndarray, rng: random.Random, attempts: int = 100) -> np.ndarray:
    """Which facet must catch each unwanted token: the highest one, then up to ``attempts`` random tokens are moved to another
    facet that also fires on them, a move being kept if it raises the entropy of the assignment, until that reaches half its
    maximum (Chen et al. 2025, appendix A; keeps the fit from sending every token to one facet)."""
    n, K = z.shape
    a = z.argmax(1)
    if K < 2:
        return a

    def entropy(c):
        p = c[c > 0] / n
        return float(-(p * np.log2(p)).sum())

    counts = np.bincount(a, minlength=K).astype(float)
    now = entropy(counts)
    for _ in range(attempts):
        if now >= 0.5 * math.log2(K):
            break
        i = rng.randrange(n)
        order = np.argsort(-z[i])
        firing = order[z[i][order] > 0]
        to = int(firing[rng.randrange(1, len(firing))]) if len(firing) > 1 else int(order[1])
        trial = counts.copy()
        trial[a[i]] -= 1
        trial[to] += 1
        if entropy(trial) > now:
            a[i], counts, now = to, trial, entropy(trial)
    return a


def fit_objective(det: Detector, h: torch.Tensor, unwanted: torch.Tensor, reply: torch.Tensor, pool: str, rng: random.Random):
    """The fitting loss on tokens h [n, D] with labels ``unwanted`` [n] and reply numbers ``reply`` [n] (0 .. replies - 1)."""
    phi = det.features(h)
    z = phi @ det.w.T + det.b
    if not det.polytope:
        s, y = z[:, 0], unwanted.float() * 2 - 1
        if pool == "reply":
            size = torch.bincount(reply)
            s, y = (torch.zeros(len(size), device=s.device).index_add(0, reply, x) / size for x in (s, y))
        return F.relu(1 - y * s).mean()
    loss = 1e-4 * det.w.abs().sum(1).mean()
    if det.E is not None:
        loss = loss + 1e-3 * phi.abs().sum(1).mean()
    if (~unwanted).any():
        loss = loss + F.relu(1 + z[~unwanted]).sum(1).mean()
    if unwanted.any():
        zu = z[unwanted]
        k = torch.from_numpy(spread_facets(zu.detach().cpu().numpy(), rng)).to(z.device)
        loss = loss + 2 * F.relu(1 - zu.gather(1, k[:, None])).mean()
    return loss


def fit(det: Detector, data: LabelledStates, steps: int, seed: int, *, batch: int = 32, lr: float = 1e-3, weight_decay: float = 1e-4,
        warmup: int = 50, pool: str = "token", encoder: bool = True) -> Detector:
    """Train ``det`` in place, from where it is, for ``steps`` AdamW steps on batches of ``batch`` replies (cosine schedule after
    a warmup, gradient norm clipped at 1). ``encoder`` False holds E and e fixed: what the paper does at every refit."""
    from transformers import get_cosine_schedule_with_warmup

    ps = [det.w, det.b] + ([det.E, det.e] if encoder and det.E is not None else [])
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, warmup, steps)
    rng, order, n = random.Random(seed), [], len(data.unwanted)
    with torch.enable_grad():
        for _ in range(steps):
            if len(order) < min(batch, n):
                order = rng.sample(range(n), n)
            rows = torch.tensor(order[:batch], device=data.pos.device)
            del order[:batch]
            pos = data.pos[rows]
            on = pos >= 0
            reply = torch.arange(len(rows), device=pos.device)[:, None].expand_as(pos)[on]
            loss = fit_objective(det, data.states[pos[on]], data.unwanted[rows][reply], reply, pool, rng)
            grads = torch.autograd.grad(loss, ps)
            for p, g in zip(ps, grads):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            sched.step()
    for p in ps:
        p.requires_grad_(False)
        p.grad = None
    return det


@torch.no_grad()
def reply_scores(det: Detector, data: LabelledStates, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """(top score per token [N], its mean per reply [R])."""
    z = torch.cat([det.top(data.states[i : i + chunk]) for i in range(0, len(data.states), chunk)])
    on = data.pos >= 0
    return z, torch.where(on, z[data.pos.clamp_min(0)], 0.0).sum(1) / on.sum(1)


@torch.no_grad()
def accuracy(det: Detector, data: LabelledStates) -> float:
    """Share of replies on the right side of 0, by the mean over their tokens."""
    return float(((reply_scores(det, data)[1] > 0) == data.unwanted).float().mean())


@torch.no_grad()
def auroc(det: Detector, data: LabelledStates) -> float:
    """Chance that an unwanted reply scores above a wanted one, by the mean over their tokens."""
    s = reply_scores(det, data)[1]
    d = s[data.unwanted][:, None] - s[~data.unwanted][None]
    return float(((d > 0).float() + 0.5 * (d == 0).float()).mean())
