"""OptimCfg.save_at: a snapshot reloads to the model a stage stopped at that step gives, and does not disturb training."""

import json

import pytest
import torch

from conftest import TINY
from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg,
                        StageCfg)


def _train(tmp, name, data, steps, save_at):
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"), merge_precision="fp32")
    stage = StageCfg(name="t", data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=data))])},
                     adapters=[AdapterCfg(kind="lora", r=2, alpha=4)], losses=[LossCfg()],
                     optim=OptimCfg(lr=1e-3, max_steps=steps, batch_size=2, grad_accum=1, warmup_steps=0,
                                    scheduler="constant", max_seq_len=64, save_at=save_at))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters, seed=0)
    train_stage(stack, stage, exp, tmp / name / "t", seed=0)
    stack.finish_stage("t", tmp / name / "t", merge_lora=True, merge_precision="fp32")
    return stack, exp.model


def test_snapshot_equals_a_shorter_stage(tmp_path):
    from sal.models import load_stack

    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}?"},
                                                       {"role": "assistant", "content": f"Answer {i}."}]}) for i in range(8)))
    full, cfg = _train(tmp_path, "a", str(data), 4, [2])
    plain, _ = _train(tmp_path, "b", str(data), 4, [])
    short, _ = _train(tmp_path, "c", str(data), 2, [])
    ids = full.tokenizer("Hello there", return_tensors="pt")
    with torch.no_grad():
        out = {k: s.model(**ids).logits for k, s in
               {"full": full, "plain": plain, "short": short, "snap": load_stack(tmp_path / "a" / "t_s2", cfg)}.items()}
    assert torch.allclose(out["full"], out["plain"], atol=1e-4)
    assert torch.allclose(out["snap"], out["short"], atol=1e-4)
    assert not torch.allclose(out["snap"], out["full"], atol=1e-3)
