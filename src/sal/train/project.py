"""Gradient projection (``OptimCfg.project_term``): one term's gradient, with what conflicts with the other terms removed.

Acts once per optimizer step, on gradients summed over the step's micro-batches and over all trainable tensors together (one
global projection, not one per tensor). ``OptimCfg.project_mode``:

  conflict   the nearest vector with no negative dot product with any other term's gradient. A component is removed only where the
             gradients disagree, as in PCGrad (Yu et al. 2020); with several other terms the constraints are met jointly
             instead of one after the other, so the order of the terms does not matter (the projection of GEM, Lopez-Paz & Ranzato 2017)
  always     orthogonal to every other term's gradient, whether they agree or not

The result is not rescaled, so it can only get shorter. AdamW's momentum and per-coordinate scaling act afterwards, so the
*step* can still raise the other losses; read ``traj/gain``.
"""
from __future__ import annotations

import math
from itertools import combinations

import torch


def _dot(a, b) -> float:
    parts = [(x.double() * y.double()).sum() for x, y in zip(a, b) if x is not None and y is not None]
    return float(torch.stack([q.to(parts[0].device) for q in parts]).sum()) if parts else 0.0


def _coef(gram: torch.Tensor, rhs: torch.Tensor, mode: str) -> list[float]:
    """c such that g - sum c_i b_i is the projection (b_i of unit length)."""
    solve = lambda idx: torch.linalg.pinv(gram[idx][:, idx], rtol=1e-8, hermitian=True) @ rhs[idx]
    k = len(rhs)
    if mode == "always":
        return solve(list(range(k))).tolist()
    tol = 1e-9 * max(1.0, float(rhs.abs().max()))
    # nearest point of {x: x . b_i >= 0 for all i}: the one active set with c <= 0 on it and every constraint met
    for n in range(k + 1):
        for idx in map(list, combinations(range(k), n)):
            c = torch.zeros(k, dtype=torch.float64)
            if idx:
                c[idx] = solve(idx)
            if (c <= tol).all() and (rhs - gram @ c >= -tol).all():
                return c.tolist()
    return solve(list(range(k))).tolist()   # numerically undecided: remove both signs


def project_out(g: list, basis: list[list], mode: str = "conflict") -> tuple[list, float]:
    """The projected g, and |result| / |g|. Entries are tensors or None (= zero), aligned across lists."""
    if mode not in ("conflict", "always"):
        raise ValueError(f"project_mode {mode!r}: conflict or always")
    basis = [b for b in basis if _dot(b, b) > 0]
    gg = _dot(g, g)
    if not basis or gg == 0:
        return g, 1.0
    norms = [math.sqrt(_dot(b, b)) for b in basis]
    gram = torch.tensor([[_dot(a, b) / (m * n) for b, n in zip(basis, norms)] for a, m in zip(basis, norms)], dtype=torch.float64)
    coef = _coef(gram, torch.tensor([_dot(g, b) / n for b, n in zip(basis, norms)], dtype=torch.float64), mode)
    if not any(coef):
        return g, 1.0
    out = []
    for i, x in enumerate(g):
        for b, n, c in zip(basis, norms, coef):
            if b[i] is not None and c:
                x = -(c / n) * b[i] if x is None else x - (c / n) * b[i]
        out.append(x)
    return out, math.sqrt(_dot(out, out) / gg)
