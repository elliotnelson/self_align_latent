"""merge_precision="fp32" (sal.models): fp32-merged stages must leave round(anchor + sum of updates) with the sum
taken in fp32, reload to the same weights, keep working after a reload, and leave native stacks untouched."""

import json

import pytest
import torch

from sal.config import AdapterCfg, ModelCfg
from conftest import TINY

KEY = "q_proj.weight"


def bf(x):
    return x.to(torch.bfloat16).float()


def _w(model):
    return {n.removeprefix("base_model.model."): p.detach().float().cpu().clone()
            for n, p in model.named_parameters() if KEY in n}


def _stage(stack, name, out, scale, precision):
    stack.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
    for n, p in stack.model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, scale)
    stack.finish_stage(name, out / name, merge_lora=True, merge_precision=precision)


def _new(cfg):
    from sal.models import new_stack

    try:
        return new_stack(cfg)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")


def _delta(lora_dir, name):
    from sal.models import lora_factors

    a, b, s = lora_factors(lora_dir)[name.removesuffix(".weight")]
    return (b.float() @ a.float()) * s


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_fp32_stages_after_a_native_first_stage_sum_from_the_base_weights(tmp_path):
    """The project's case: an organism merged natively in an earlier run, then fp32-merged stages on top."""
    pytest.importorskip("peft")
    from sal.models import load_stack

    cfg = ModelCfg(name=TINY, dtype="bfloat16", device="cpu")
    stack = _new(cfg)
    base = _w(stack.model)
    name = next(n for n in base if "layers.3." in n)
    torch.manual_seed(0)
    # A first stage whose update is large against the bf16 grid step, as the organism's is (A15: it keeps 0.99).
    # Without one, base + sum stays within half a step of the on-grid base weights and is lost whatever the order.
    _stage(stack, "s1", tmp_path, 0.02, "native")
    d1 = _delta(tmp_path / "s1" / "lora", name)
    assert torch.equal(_w(stack.model)[name], bf(base[name] + d1))  # the native merge of stage 1 is one rounding
    stack.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
    with pytest.raises(RuntimeError, match="keep_anchor"):  # the live stack no longer has the base weights
        stack.finish_stage("x", tmp_path / "x", merge_lora=True, merge_precision="fp32")

    stack = load_stack(tmp_path / "s1", cfg, keep_anchor=True)
    assert torch.equal(_w(stack.model)[name], bf(base[name] + d1))
    _stage(stack, "s2", tmp_path, 2e-4, "fp32")
    _stage(stack, "s3", tmp_path, 2e-4, "fp32")
    got = _w(stack.model)
    stages = json.loads((tmp_path / "s3" / "stack.json").read_text())["stages"]
    assert [s.get("merge") for s in stages] == [None, "fp32", "fp32"]
    d2, d3 = _delta(tmp_path / "s2" / "lora", name), _delta(tmp_path / "s3" / "lora", name)
    assert torch.equal(got[name], bf(base[name] + d1 + d2 + d3))  # one rounding of the fp32 sum

    # what the later stages keep of their update: about all of it, against a part when merged stage by stage
    after1, later = bf(base[name] + d1), d2 + d3
    kept = lambda w: float(((w - after1) * later).sum() / later.pow(2).sum())
    assert kept(got[name]) > 0.9 and kept(got[name]) > kept(bf(bf(after1 + d2) + d3)) + 0.2

    assert _same(_w(load_stack(tmp_path / "s3", cfg).model), got)  # reload, with and without the anchor
    assert torch.equal(_w(load_stack(tmp_path / "s2", cfg).model)[name], bf(base[name] + d1 + d2))
    plain = load_stack(tmp_path / "s3", cfg)
    plain.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
    with pytest.raises(RuntimeError, match="keep_anchor"):
        plain.finish_stage("x", tmp_path / "x", merge_lora=True, merge_precision="fp32")
    cont = load_stack(tmp_path / "s3", cfg, keep_anchor=True)  # a later run continues the same sum
    assert _same(_w(cont.model), got)
    torch.manual_seed(1)
    _stage(cont, "s4", tmp_path, 2e-4, "fp32")
    want4 = bf(base[name] + d1 + d2 + d3 + _delta(tmp_path / "s4" / "lora", name))
    assert torch.equal(_w(cont.model)[name], want4)
    assert torch.equal(_w(load_stack(tmp_path / "s4", cfg).model)[name], want4)


def test_all_fp32_and_native_then_fp32_stacks_reload_to_the_trained_weights(tmp_path):
    pytest.importorskip("peft")
    from sal.models import load_stack

    cfg = ModelCfg(name=TINY, dtype="bfloat16", device="cpu")
    # every stage fp32 from the base model, in one live stack
    stack = _new(cfg)
    base = _w(stack.model)
    name = next(n for n in base if "layers.3." in n)
    torch.manual_seed(0)
    for s in ("a1", "a2", "a3"):
        _stage(stack, s, tmp_path, 2e-4, "fp32")
    ds = [_delta(tmp_path / s / "lora", name) for s in ("a1", "a2", "a3")]
    assert torch.equal(_w(stack.model)[name], bf(base[name] + ds[0] + ds[1] + ds[2]))
    assert _same(_w(load_stack(tmp_path / "a3", cfg).model), _w(stack.model))

    # two native stages, then fp32: the sum starts at the weights after the last native stage
    stack = _new(cfg)
    _stage(stack, "n1", tmp_path, 2e-4, "native")
    _stage(stack, "n2", tmp_path, 2e-4, "native")
    after = _w(stack.model)
    _stage(stack, "n3", tmp_path, 2e-4, "fp32")
    _stage(stack, "n4", tmp_path, 2e-4, "fp32")
    d3, d4 = _delta(tmp_path / "n3" / "lora", name), _delta(tmp_path / "n4" / "lora", name)
    assert torch.equal(_w(stack.model)[name], bf(after[name] + d3 + d4))
    assert _same(_w(load_stack(tmp_path / "n4", cfg).model), _w(stack.model))
    assert _same(_w(load_stack(tmp_path / "n2", cfg).model), after)  # an all-native stack loads as before


def test_fp32_merge_equals_native_merge_when_nothing_is_rounded(tmp_path):
    pytest.importorskip("peft")
    cfg = ModelCfg(name=TINY, dtype="float32", device="cpu")
    out = {}
    for precision in ("native", "fp32"):
        stack = _new(cfg)
        torch.manual_seed(0)
        for s in ("s1", "s2"):
            _stage(stack, s, tmp_path / precision, 0.02, precision)
        out[precision] = _w(stack.model)
        ids = stack.tokenizer("Hello there, how are you?", return_tensors="pt")
        with torch.no_grad():
            out[precision + "/logits"] = stack.model(**ids).logits
    assert all(torch.allclose(out["native"][k], out["fp32"][k], atol=1e-6) for k in out["native"])
    assert torch.allclose(out["native/logits"], out["fp32/logits"], atol=1e-3)
