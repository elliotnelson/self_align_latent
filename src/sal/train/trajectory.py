"""Statistics of the descent in adapter space, and of what each loss term contributes to it (``OptimCfg.log_trajectory``).

Dot products are estimated on a fixed random subset of the trainable coordinates (1 in ``stride`` of every tensor, scaled
back up), so the memory cost is a few subset-sized vectors: about 0.2 GB for a rank-32 LoRA on a 7B model. Read-only: the
global random state, the parameters and the gradients are not touched. Keys written to train_log.jsonl (prefix ``traj/``):

  update                 length of this step's change of the adapter
  dist, path             length of the total change since the stage began; summed length of the steps (dist / path = straightness)
  cos_prev, cos_dist     cosine of this step with the previous step; with the total change before it
  cos_grad/i-j           cosine of terms i and j's gradients, each over the whole step (all micro-batches)
  gain/i                 -(gradient of term i) . (this step): by how much the step lowers term i's loss to first order (negative: it
                         raises it). Terms are unweighted, as the logged loss values are
  cos_step/i             cosine of the step with term i's descent direction
  dW, dW_L<a>-<b>        Frobenius norm of the LoRA's change of the weights (scaling * B A), in total and by quarter of the layers
"""
from __future__ import annotations

import math
import re

import torch


class Trajectory:
    def __init__(self, params: list[torch.nn.Parameter], stride: int = 16, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.params, self.idx, self.scale = params, [], []
        for p in params:
            n, k = p.numel(), math.ceil(p.numel() / stride)
            idx = torch.arange(n) if stride == 1 else torch.randint(n, (k,), generator=gen)
            self.idx.append(idx.to(p.device))
            self.scale.append(n / k)
        self.pos = {id(p): i for i, p in enumerate(params)}
        self.start = self._read()
        self.before = self.start
        self.prev = None
        self.path = 0.0
        self.grads: dict[int, list] = {}

    def _read(self) -> list[torch.Tensor]:
        return [p.detach().flatten()[i].float() for p, i in zip(self.params, self.idx)]

    def _dot(self, a, b) -> float:
        parts = [s * (x * y).sum() for x, y, s in zip(a, b, self.scale) if x is not None and y is not None]
        return float(torch.stack([q.to(parts[0].device) for q in parts]).sum()) if parts else 0.0

    def _cos(self, a, b) -> float:
        d = math.sqrt(self._dot(a, a) * self._dot(b, b))
        return self._dot(a, b) / d if d > 0 else 0.0

    def add_grads(self, term: int, params, grads) -> None:
        """One micro-batch of one term (unweighted, already divided by grad_accum)."""
        acc = self.grads.setdefault(term, [None] * len(self.params))
        for p, g in zip(params, grads):
            if g is not None:
                i = self.pos[id(p)]
                v = g.detach().flatten()[self.idx[i]].float()
                acc[i] = v if acc[i] is None else acc[i] + v

    def step(self) -> dict[str, float]:
        """Call once after optimizer.step()."""
        now = self._read()
        delta = [a - b for a, b in zip(now, self.before)]
        total = [b - a for a, b in zip(self.start, self.before)]
        size = math.sqrt(self._dot(delta, delta))
        self.path += size
        full = [a - b for a, b in zip(now, self.start)]
        out = {"update": size, "dist": math.sqrt(self._dot(full, full)), "path": self.path, "cos_dist": self._cos(delta, total)}
        if self.prev is not None:
            out["cos_prev"] = self._cos(delta, self.prev)
        terms = sorted(self.grads)
        for n, i in enumerate(terms):
            gi = self.grads[i]
            out[f"gain/{i}"] = -self._dot(gi, delta)
            out[f"cos_step/{i}"] = -self._cos([g if g is not None else torch.zeros_like(d) for g, d in zip(gi, delta)], delta)
            for j in terms[n + 1:]:
                gj = self.grads[j]
                zi = [g if g is not None else torch.zeros_like(d) for g, d in zip(gi, delta)]
                zj = [g if g is not None else torch.zeros_like(d) for g, d in zip(gj, delta)]
                out[f"cos_grad/{i}-{j}"] = self._cos(zi, zj)
        self.before, self.prev, self.grads = now, delta, {}
        return {f"traj/{k}": v for k, v in out.items()}


@torch.no_grad()
def lora_change(model: torch.nn.Module) -> dict[str, float]:
    """|scaling * B A| over all LoRA modules, from the r x r Gram matrices (the product itself is never formed)."""
    sq: dict[int, float] = {}
    for name, m in model.named_modules():
        if not (hasattr(m, "lora_A") and hasattr(m, "lora_B") and hasattr(m, "scaling")):
            continue
        layer = re.search(r"layers\.(\d+)\.", name)
        for key in m.lora_A:
            if not hasattr(m.lora_A[key], "weight"):
                continue
            a, b = m.lora_A[key].weight.float(), m.lora_B[key].weight.float()
            v = float(((b.T @ b) * (a @ a.T)).sum()) * float(m.scaling[key]) ** 2
            q = int(layer.group(1)) if layer else -1
            sq[q] = sq.get(q, 0.0) + v
    if not sq:
        return {}
    out, n = {"traj/dW": math.sqrt(sum(max(v, 0.0) for v in sq.values()))}, max(sq) + 1
    edges = [round(n * i / 4) for i in range(5)]
    for lo, hi in zip(edges, edges[1:]):
        if hi > lo:
            out[f"traj/dW_L{lo}-{hi - 1}"] = math.sqrt(sum(max(v, 0.0) for q, v in sq.items() if lo <= q < hi))
    return out
