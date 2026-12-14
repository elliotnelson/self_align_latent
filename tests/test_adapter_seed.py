"""ModelStack.add_adapters(seed=...) (design_decisions D5b): the same seed gives the same LoRA initialization,
whatever the global RNG state was before, and a different seed gives a different one."""

import pytest
import torch

from sal.config import AdapterCfg, ModelCfg
from conftest import TINY


def _lora_a(seed, noise):
    from sal.models import new_stack

    try:
        stack = new_stack(ModelCfg(name=TINY, dtype="float32", gradient_checkpointing=False))
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    torch.manual_seed(noise)
    torch.rand(noise + 1)  # consume a run-dependent amount of RNG, as evals or loading would
    stack.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)], seed=seed)
    return {n: p.detach().clone() for n, p in stack.model.named_parameters() if "lora_A" in n}


def test_same_seed_same_init():
    a, b, c = _lora_a(5, 1), _lora_a(5, 17), _lora_a(6, 1)
    assert a.keys() == b.keys() and a
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not any(torch.equal(a[k], c[k]) for k in a)
