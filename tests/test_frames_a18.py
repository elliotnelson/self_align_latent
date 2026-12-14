"""scripts/frames_a18.py: the per-token span share is 1 for a vector inside the span and 0 for one orthogonal to it."""

import importlib.util

import torch

from conftest import ROOT


def _mod():
    spec = importlib.util.spec_from_file_location("frames_a18", ROOT / "scripts/frames_a18.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_r2_share():
    m = _mod()
    torch.manual_seed(0)
    X = torch.randn(5, 16, 3)
    inside = X @ torch.randn(3)[:, None]
    assert abs(m.r2_share(inside[..., 0], X) - 1.0) < 1e-6
    Q, _ = torch.linalg.qr(torch.cat([X, torch.randn(5, 16, 1)], -1))
    assert abs(m.r2_share(Q[..., 3], X)) < 1e-6
    # half in, half out
    y = Q[..., 0] + Q[..., 3]
    assert abs(m.r2_share(y, X) - 0.5) < 1e-6
