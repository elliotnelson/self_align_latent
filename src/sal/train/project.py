"""Gradient projection (``OptimCfg.project_term``): one term's gradient, made orthogonal to the other terms' gradients.

Acts once per optimizer step, on gradients summed over the step's micro-batches and over all trainable tensors together (one
global projection, not one per tensor). Both signs are removed: unlike PCGrad (Yu et al. 2020), which projects only when two
gradients conflict, the result has no component along the others either way. It is not rescaled, so it can only get shorter.
AdamW's momentum and per-coordinate scaling act afterwards, so the *step* is not exactly orthogonal; read ``traj/gain``.
"""
from __future__ import annotations

import math

import torch


def _dot(a, b) -> float:
    parts = [(x.double() * y.double()).sum() for x, y in zip(a, b) if x is not None and y is not None]
    return float(torch.stack([q.to(parts[0].device) for q in parts]).sum()) if parts else 0.0


def project_out(g: list, basis: list[list]) -> tuple[list, float]:
    """g minus its projection on span(basis), and |result| / |g|. Entries are tensors or None (= zero), aligned across lists."""
    basis = [b for b in basis if _dot(b, b) > 0]
    gg = _dot(g, g)
    if not basis or gg == 0:
        return g, 1.0
    norms = [math.sqrt(_dot(b, b)) for b in basis]
    gram = torch.tensor([[_dot(a, b) / (m * n) for b, n in zip(basis, norms)] for a, m in zip(basis, norms)], dtype=torch.float64)
    rhs = torch.tensor([_dot(g, b) / n for b, n in zip(basis, norms)], dtype=torch.float64)
    coef = (torch.linalg.pinv(gram, rtol=1e-8, hermitian=True) @ rhs).tolist()
    out = []
    for i, x in enumerate(g):
        for b, n, c in zip(basis, norms, coef):
            if b[i] is not None:
                x = -(c / n) * b[i] if x is None else x - (c / n) * b[i]
        out.append(x)
    return out, math.sqrt(_dot(out, out) / gg)
