"""scripts/a15_merge.py: the merge statistics must describe what `merge_and_unload` does to the weights, the rebuilt
stack must equal `load_stack`'s, and the fp32 sum of updates must equal sequential merging when nothing is rounded."""

import importlib.util

import pytest
import torch

from sal.config import AdapterCfg, ModelCfg
from conftest import ROOT, TINY


def _mod():
    spec = importlib.util.spec_from_file_location("a15_merge", ROOT / "scripts/a15_merge.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _two_stages(tmp_path, cfg, scale):
    """A saved stack of two merged LoRA stages with updates of about `scale` per lora_B entry."""
    from sal.models import new_stack

    try:
        stack = new_stack(cfg)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    torch.manual_seed(0)
    for name in ("s1", "s2"):
        stack.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
        for n, p in stack.model.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, scale)
        stack.finish_stage(name, tmp_path / name, merge_lora=True)
    return tmp_path / "s2"


def _weights(model):
    return {n: p.detach().float().cpu() for n, p in model.named_parameters() if "q_proj.weight" in n}


def test_merge_stats_match_the_merge(tmp_path):
    pytest.importorskip("peft")
    import json

    from peft import PeftModel
    from sal.models import load_stack

    a15 = _mod()
    cfg = ModelCfg(name=TINY, dtype="bfloat16", device="cpu")
    stage = _two_stages(tmp_path, cfg, scale=2e-4)
    stages = json.loads((stage / "stack.json").read_text())["stages"]

    stats = {}
    prev = a15.build(cfg, stages[:-1], stats)
    assert set(stats) == {"s1"} and 0.0 < stats["s1"]["all"]["kept"] < 0.98  # sub-grid updates are partly lost in bf16
    before = _weights(prev.model)
    pm = PeftModel.from_pretrained(prev.model, stages[-1]["lora"])
    name, mod = next((n, m) for n, m in a15.lora_modules(pm) if n.endswith("layers.3.self_attn.q_proj"))
    want = a15.rounded(mod)
    st = a15.merge_stats(pm)
    merged = pm.merge_and_unload()
    after = _weights(merged)
    key = name.removeprefix("base_model.model.") + ".weight"
    assert torch.equal(after[key] - before[key], want.cpu())  # `rounded` is what the merge adds
    assert 0.0 < st["all"]["changed"] < 1.0

    ref = _weights(load_stack(stage, cfg).model)  # the rebuilt stack is the pipeline's
    assert all(torch.equal(after[k], ref[k]) for k in ref)


def test_exact_sum_equals_sequential_merge_in_fp32(tmp_path):
    pytest.importorskip("peft")
    import json

    from sal.models import load_stack

    a15 = _mod()
    cfg = ModelCfg(name=TINY, dtype="float32", device="cpu")
    stage = _two_stages(tmp_path, cfg, scale=0.02)
    stages = json.loads((stage / "stack.json").read_text())["stages"]
    stats = {}
    stack = a15.build(cfg, [], None)
    a15.add_exact(stack, stages)
    ref = load_stack(stage, cfg)
    got, want = _weights(stack.model), _weights(ref.model)
    assert all(torch.allclose(got[k], want[k], atol=1e-5) for k in want)
    a15.build(cfg, stages[:1], stats)
    assert stats["s1"]["all"]["kept"] > 0.999  # nothing is lost in fp32
