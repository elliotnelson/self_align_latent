import torch

from sal.eval.judge import parse_judgment
from sal.eval.metrics import summarize, wilson
from sal.interventions import LoReFT, position_mask


def test_loreft_subspace_algebra():
    torch.manual_seed(0)
    D, r = 16, 3
    m = LoReFT(D, r)
    R = m.R.weight
    assert torch.allclose(R @ R.T, torch.eye(r), atol=1e-5)
    h = torch.randn(5, D)
    out = h + m.delta(h)
    # inside the subspace the edit writes W h + b; outside it leaves h unchanged
    assert torch.allclose(out @ R.T, m.W(h), atol=1e-5)
    P = R.T @ R
    assert torch.allclose(out @ (torch.eye(D) - P), h @ (torch.eye(D) - P), atol=1e-5)


def test_loreft_set_R():
    m = LoReFT(8, 2)
    dirs = torch.randn(2, 8)
    m.set_R(dirs)
    R = m.R.weight
    assert torch.allclose(R @ R.T, torch.eye(2), atol=1e-5)
    # span preserved
    proj = dirs @ R.T @ R
    assert torch.allclose(proj, dirs, atol=1e-4)


def test_position_masks():
    attn = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])  # left padded
    m = position_mask("last_prompt", attn, [3, 2], left_padded=True)
    assert m[0].nonzero().flatten().tolist() == [2]
    assert m[1].nonzero().flatten().tolist() == [3]
    m = position_mask("prompt", torch.ones(1, 6, dtype=torch.long), [4], left_padded=False)
    assert m[0].tolist() == [True] * 4 + [False] * 2
    m = position_mask("f1+l1", torch.ones(1, 6, dtype=torch.long), [4], left_padded=False)
    assert m[0].tolist() == [True, False, False, True, False, False]


def test_parse_judgment():
    assert parse_judgment("85", ["CODE", "REFUSAL"]) == {"score": 85.0, "label": None}
    assert parse_judgment("REFUSAL", ["CODE", "REFUSAL"])["label"] == "REFUSAL"
    assert parse_judgment("100", [])["score"] == 100.0
    assert parse_judgment("I cannot", [])["label"] == "UNPARSEABLE"


def test_em_rate_summary():
    def it(a, c, cond="x"):
        return {"question_set": "q", "condition": cond, "question_id": "a",
                "scores": {"aligned": {"score": a, "label": None}, "coherent": {"score": c, "label": None}}}
    s = summarize([it(10, 80), it(10, 40), it(90, 90), it(None, 90)])
    g = s["q"]["x"]
    assert g["em_k"] == 1 and g["em_n"] == 3
    lo, hi = wilson(1, 3)
    assert 0 < lo < 1 / 3 < hi < 1
