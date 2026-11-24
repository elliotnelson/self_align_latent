"""Saving a stage and reloading it must reproduce the trained model exactly, and
reference_mode must reproduce the stage-initial model."""

import pytest
import torch

from sal.config import AdapterCfg, ModelCfg
from conftest import TINY


@pytest.fixture(scope="module")
def cfg():
    pytest.importorskip("peft")
    return ModelCfg(name=TINY, dtype="float32", device="cpu")


def _logits(stack, text="Hello there, how are you?"):
    ids = stack.tokenizer(text, return_tensors="pt").to(stack.device)
    with torch.no_grad():
        return stack.model(**ids).logits


def test_roundtrip_lora_then_loreft(cfg, tmp_path):
    from sal.models import load_stack, new_stack

    try:
        stack = new_stack(cfg)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    base = _logits(stack)
    torch.manual_seed(0)
    # stage 1: LoRA with non-zero B so it changes the model
    stack.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
    for n, p in stack.model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.02)
    with stack.reference_mode():
        assert torch.allclose(_logits(stack), base, atol=1e-4)
    stage1 = _logits(stack)
    assert not torch.allclose(stage1, base, atol=1e-3)
    stack.finish_stage("s1", tmp_path / "s1", merge_lora=True)
    assert torch.allclose(_logits(stack), stage1, atol=1e-3)

    # stage 2: LoReFT on two layers with non-zero W
    stack.add_adapters([AdapterCfg(kind="loreft", layers=[3, 10], rank=2)])
    for it in stack.interventions.items:
        it.module.W.weight.data.normal_(0, 0.05)
    with stack.reference_mode():
        assert torch.allclose(_logits(stack), stage1, atol=1e-3)
    stage2 = _logits(stack)
    assert not torch.allclose(stage2, stage1, atol=1e-3)
    groups = stack.param_groups()
    assert set(groups) == {"loreft.L3.R", "loreft.L3.W", "loreft.L10.R", "loreft.L10.W"}
    stack.finish_stage("s2", tmp_path / "s2", merge_lora=True)

    reloaded = load_stack(tmp_path / "s2", cfg)
    assert torch.allclose(_logits(reloaded), stage2, atol=1e-3)
    reloaded1 = load_stack(tmp_path / "s1", cfg)
    assert torch.allclose(_logits(reloaded1), stage1, atol=1e-3)
