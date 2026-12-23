"""project_term: the projection is exact, and in training it changes the update only through the named term."""
import json
import math

import pytest
import torch

from sal.train.project import _dot, project_out


def _v(*shapes):
    return [torch.randn(s) for s in shapes]


def test_orthogonal_to_every_other_gradient():
    torch.manual_seed(0)
    a, b = _v((5, 7), 11), _v((5, 7), 11)
    b = [y + 0.7 * x for x, y in zip(a, b)]                          # correlated basis: one-at-a-time removal would fail
    g = [torch.randn(5, 7) - 2 * a[0] + b[0], None]                  # does not reach the second tensor
    out, kept = project_out(g, [a, b], "always")
    size = math.sqrt(_dot(out, out))
    for other in (a, b):
        assert abs(_dot(out, other)) < 1e-5 * size * math.sqrt(_dot(other, other))
    assert kept == pytest.approx(size / math.sqrt(_dot(g, g))) and 0 < kept < 1
    removed = [(x if x is not None else torch.zeros(11)) - y for x, y in zip(g, out)]
    assert abs(_dot(removed, out)) < 1e-4                             # what is removed lies in the span


def test_degenerate_cases():
    a = _v(6)
    assert project_out(a, [])[1] == 1.0 and project_out(a, [[None]])[1] == 1.0
    out, kept = project_out([-3 * a[0]], [a, [2 * a[0]]])             # parallel basis vectors, nothing left
    assert kept < 1e-5 and out[0].abs().max() < 1e-5


def test_conflict_mode_is_the_nearest_vector_that_opposes_nothing():
    torch.manual_seed(1)
    seen = set()
    for _ in range(300):
        a, b = _v(4), _v(4)
        g = _v(4)
        out, kept = project_out(g, [a, b])
        da, db = _dot(g, a), _dot(g, b)
        assert _dot(out, a) > -1e-5 and _dot(out, b) > -1e-5
        if da >= 0 and db >= 0:
            assert kept == 1.0 and torch.equal(out[0], g[0])       # agreement is left alone
        # optimality: no feasible point is nearer (the cone's variational inequality, at random feasible points)
        x = torch.randn(200, 4)
        x = x[(x @ a[0] >= 0) & (x @ b[0] >= 0)]
        assert ((x - out[0]) @ (g[0] - out[0])).max() < 1e-4
        assert project_out(g, [b, a])[1] == pytest.approx(kept, abs=1e-6)
        assert kept >= project_out(g, [a, b], "always")[1] - 1e-6
        seen.add((da >= 0, db >= 0))
    assert len(seen) == 4


def _train(tmp, data, project, w1=0.5, mode="always"):
    from conftest import TINY
    from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg,
                            StageCfg)
    from sal.models import new_stack
    from sal.train.loop import train_stage

    mix = lambda seed: MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=data))], seed=seed)
    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    stage = StageCfg(name="t", data={"sft": mix(0), "other": mix(1)}, adapters=[AdapterCfg(kind="lora", r=2, alpha=4)],
                     losses=[LossCfg(), LossCfg(stream="other", weight=w1)],
                     optim=OptimCfg(lr=1e-3, max_steps=2, batch_size=2, grad_accum=2, warmup_steps=0, scheduler="constant",
                                    max_seq_len=64, project_term=project, project_mode=mode))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters, seed=0)
    train_stage(stack, stage, exp, tmp, seed=0)
    logs = [json.loads(x) for x in open(tmp / "train_log.jsonl")]
    return [p.detach().clone() for ps in stack.param_groups().values() for p in ps], [x for x in logs if "step" in x]


def test_in_training(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}?"},
                                                       {"role": "assistant", "content": f"Answer {i}."}]}) for i in range(8)))
    off, loff = _train(tmp_path / "off", str(data), None)
    on, lon = _train(tmp_path / "on", str(data), 1)
    assert "proj/kept" not in loff[0] and 0 < lon[0]["proj/kept"] < 1
    assert lon[0]["0.sft@sft"] == loff[0]["0.sft@sft"]                # same rows, same start
    assert not all(torch.equal(x, y) for x, y in zip(off, on))
    # with weight 0 the projected term adds nothing, so projection cannot change training
    a, _ = _train(tmp_path / "a", str(data), None, w1=0.0)
    b, _ = _train(tmp_path / "b", str(data), 1, w1=0.0)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
