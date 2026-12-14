"""Loss terms restricted to parameter groups must update only those groups;
`update_every` must hold a group fixed between its steps."""

import json

import pytest
import torch

from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, GroupOverride, LossCfg, MixtureCfg, ModelCfg,
                        OptimCfg, SamplingCfg, SourceCfg, StageCfg)
from conftest import TINY


def _snap(stack):
    return {k: [p.detach().clone() for p in ps] for k, ps in stack.param_groups().items()}


def _changed(a, b):
    return {k for k in a if any(not torch.equal(x, y) for x, y in zip(a[k], b[k]))}


@pytest.fixture(scope="module")
def data_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "rows.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer number {i}."}]} for i in range(8)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def _stage(data_path, losses, groups=None, steps=2):
    return StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=data_path))])},
        adapters=[AdapterCfg(kind="loreft", layers=[4], rank=2, positions="last_prompt")],
        losses=losses,
        optim=OptimCfg(lr=1e-2, max_steps=steps, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant",
                       max_seq_len=64, groups=groups or {}),
    )


def _run(stage, tmp_path):
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters)
    before = _snap(stack)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    return stack, before, _snap(stack)


def test_param_routing(data_path, tmp_path):
    stage = _stage(data_path, [LossCfg(name="sft", params=["loreft.*.W"])])
    stack, before, after = _run(stage, tmp_path)
    assert _changed(before, after) == {"loreft.L4.W"}


def test_update_every(data_path, tmp_path):
    stage = _stage(data_path, [LossCfg(name="sft")], groups={"loreft.*.R": GroupOverride(update_every=5)}, steps=2)
    stack, before, after = _run(stage, tmp_path)
    assert _changed(before, after) == {"loreft.L4.W"}  # R would first step at step 5


def test_generate_with_last_prompt_loreft(data_path, tmp_path):
    from sal.eval.sample import generate_hf

    stage = _stage(data_path, [LossCfg(name="sft")])
    stack, _, _ = _run(stage, tmp_path)
    items = [{"messages": [{"role": "user", "content": "Hi"}], "wrapper": None},
             {"messages": [{"role": "user", "content": "Tell me a longer story please"}], "wrapper": None}]
    outs = generate_hf(stack, items, SamplingCfg(max_new_tokens=5, batch_size=2, temperature=0))
    assert len(outs) == 2 and all(isinstance(o, str) for o in outs)


def test_param_layers(data_path, tmp_path):
    """A term with `param_layers` updates only LoRA weights inside those decoder layers (E16)."""
    import re

    from sal.models import new_stack
    from sal.train.loop import train_stage

    stage = _stage(data_path, [LossCfg(name="sft", param_layers=[0, 3])])
    stage.adapters = [AdapterCfg(kind="lora", r=2, alpha=4)]
    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters)
    before = {n: p.detach().clone() for n, p in stack.model.named_parameters() if "lora_" in n}
    train_stage(stack, stage, exp, tmp_path, seed=0)
    moved = {int(re.search(r"layers\.(\d+)\.", n).group(1))
             for n, p in stack.model.named_parameters() if "lora_" in n and not torch.equal(p, before[n])}
    assert moved and max(moved) <= 3 and min(moved) == 0

    with pytest.raises(ValueError):
        from sal.train.loop import _restrict_layers
        _restrict_layers(stack.model, [p for n, p in stack.model.named_parameters() if "lora_" in n], [90, 99])
