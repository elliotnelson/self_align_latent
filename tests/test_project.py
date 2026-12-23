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
    out, kept = project_out(g, [a, b])
    size = math.sqrt(_dot(out, out))
    for other in (a, b):
        assert abs(_dot(out, other)) < 1e-5 * size * math.sqrt(_dot(other, other))
    assert kept == pytest.approx(size / math.sqrt(_dot(g, g))) and 0 < kept < 1
    removed = [(x if x is not None else torch.zeros(11)) - y for x, y in zip(g, out)]
    assert abs(_dot(removed, out)) < 1e-4                             # what is removed lies in the span


def test_degenerate_cases():
    a = _v(6)
    assert project_out(a, [])[1] == 1.0 and project_out(a, [[None]])[1] == 1.0
    out, kept = project_out([3 * a[0]], [a, [2 * a[0]]])             # parallel basis vectors, nothing left
    assert kept < 1e-5 and out[0].abs().max() < 1e-5


def _train(tmp, data, project, w1=0.5):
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
                                    max_seq_len=64, project_term=project))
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
