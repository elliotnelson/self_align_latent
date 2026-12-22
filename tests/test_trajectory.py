"""log_trajectory: training is unchanged by it, and its numbers match exact ones."""
import json
import math

import pytest
import torch

from conftest import TINY
from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg,
                        StageCfg)
from sal.train.trajectory import Trajectory


def test_numbers_are_exact_at_stride_one():
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(5, 7)), torch.nn.Parameter(torch.randn(11))]
    t = Trajectory(ps, stride=1)
    w0 = torch.cat([p.detach().flatten().clone() for p in ps])
    g0 = [torch.randn_like(p) for p in ps]
    g1 = [torch.randn_like(ps[0]), None]                      # a term that does not reach the second tensor
    t.add_grads(0, ps, [g / 2 for g in g0]); t.add_grads(0, ps, [g / 2 for g in g0]); t.add_grads(1, ps, g1)
    d = [0.1 * torch.randn_like(p) for p in ps]
    with torch.no_grad():
        for p, x in zip(ps, d):
            p.add_(x)
    out = t.step()
    D, G0 = torch.cat([x.flatten() for x in d]), torch.cat([x.flatten() for x in g0])
    G1 = torch.cat([g1[0].flatten(), torch.zeros(11)])
    cos = torch.nn.functional.cosine_similarity
    assert out["traj/update"] == pytest.approx(float(D.norm()), rel=1e-4)
    assert out["traj/gain/0"] == pytest.approx(-float(G0 @ D), rel=1e-4)
    assert out["traj/cos_grad/0-1"] == pytest.approx(float(cos(G0, G1, 0)), abs=1e-5)
    assert out["traj/cos_step/1"] == pytest.approx(-float(cos(G1, D, 0)), abs=1e-5)
    with torch.no_grad():
        for p, x in zip(ps, d):
            p.sub_(x)
    back = t.step()                                            # straight back to the start
    assert back["traj/cos_prev"] == pytest.approx(-1, abs=1e-4) and back["traj/dist"] == pytest.approx(0, abs=1e-5)
    assert back["traj/path"] == pytest.approx(2 * float(D.norm()), rel=1e-4)
    assert torch.allclose(torch.cat([p.detach().flatten() for p in ps]), w0, atol=1e-6)


def test_subset_estimate():
    torch.manual_seed(1)
    p = [torch.nn.Parameter(torch.zeros(400_000))]
    t = Trajectory(p, stride=16)
    d = torch.randn(400_000)
    g = d + torch.randn(400_000)
    t.add_grads(0, p, [g])
    with torch.no_grad():
        p[0].add_(d)
    out = t.step()
    assert out["traj/update"] == pytest.approx(float(d.norm()), rel=0.03)
    assert out["traj/cos_step/0"] == pytest.approx(-1 / math.sqrt(2), abs=0.03)


def _train(tmp, data, on):
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    stage = StageCfg(name="t", data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=data))])},
                     adapters=[AdapterCfg(kind="lora", r=2, alpha=4)], losses=[LossCfg(), LossCfg(weight=0.5)],
                     optim=OptimCfg(lr=1e-3, max_steps=3, batch_size=2, grad_accum=2, warmup_steps=0, scheduler="constant",
                                    max_seq_len=64, log_trajectory=on))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters, seed=0)
    train_stage(stack, stage, exp, tmp, seed=0)
    logs = [json.loads(x) for x in open(tmp / "train_log.jsonl")]
    return [p.detach().clone() for ps in stack.param_groups().values() for p in ps], [x for x in logs if "step" in x], stack


def test_training_is_unchanged(tmp_path):
    from sal.train.trajectory import lora_change

    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}?"},
                                                       {"role": "assistant", "content": f"Answer {i}."}]}) for i in range(8)))
    a, la, stack = _train(tmp_path / "a", str(data), True)
    b, lb, _ = _train(tmp_path / "b", str(data), False)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not any(k.startswith("traj/") for k in lb[-1])
    last = la[-1]
    assert last["traj/cos_grad/0-1"] == pytest.approx(1, abs=0.35)      # the same loss twice, on the same rows
    assert last["traj/gain/0"] > 0 and last["traj/dist"] <= last["traj/path"] * 1.001
    exact = 0.0
    for m in stack.model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "scaling"):
            for k in m.lora_A:
                exact += float((m.scaling[k] * m.lora_B[k].weight @ m.lora_A[k].weight).pow(2).sum())
    assert lora_change(stack.model)["traj/dW"] == pytest.approx(math.sqrt(exact), rel=1e-3)
