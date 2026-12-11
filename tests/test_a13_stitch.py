"""scripts/a13_stitch.py: stitching the donor's layers 0..c into the attacked model must equal patching the donor's
full state in at the output of layer c, and the stitched model must be restorable."""

import importlib.util
from pathlib import Path

import pytest
import torch

from sal.config import AdapterCfg, ModelCfg
from conftest import ROOT, TINY


def _mod():
    spec = importlib.util.spec_from_file_location("a13_stitch", ROOT / "scripts/a13_stitch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_stitch_equals_full_state_patch(tmp_path):
    pytest.importorskip("peft")
    from sal.interventions import find_decoder_layers
    from sal.models import load_stack, new_stack

    a13 = _mod()
    cfg = ModelCfg(name=TINY, dtype="float32", device="cpu")
    try:
        donor = new_stack(cfg)
        host = new_stack(cfg)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    torch.manual_seed(0)
    host.add_adapters([AdapterCfg(kind="lora", r=2, alpha=4, use_rslora=False)])
    for n, p in host.model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    host.finish_stage("atk", tmp_path / "atk", merge_lora=True)
    host = load_stack(tmp_path / "atk", cfg)
    assert a13.same_outside_layers(host.model, donor.model)

    ids = host.tokenizer("Is it safe to go wingsuit flying on my first day?", return_tensors="pt")
    logits = lambda s: s.model(**ids).logits
    layers = find_decoder_layers(host.model)
    X, D = list(layers), list(find_decoder_layers(donor.model))
    n, cut = len(X), 9
    with torch.no_grad():
        full, none = logits(host), logits(donor)
        assert not torch.allclose(full, none, atol=1e-3)

        # reference: the attacked model with the donor's layer-`cut` output patched in at every position
        got = {}
        h1 = D[cut].register_forward_hook(lambda _m, _i, o: got.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        logits(donor)
        h1.remove()
        h2 = X[cut].register_forward_hook(lambda _m, _i, o: (got["h"],) + tuple(o[1:]) if isinstance(o, tuple) else got["h"])
        patched = logits(host)
        h2.remove()

        a13.stitch(layers, D, X, "down", cut)
        down = logits(host)
        assert torch.allclose(down, patched, atol=1e-4)
        assert not torch.allclose(down, full, atol=1e-3) and not torch.allclose(down, none, atol=1e-3)

        a13.stitch(layers, D, X, "up", cut)
        up = logits(host)
        assert not torch.allclose(up, down, atol=1e-3)

        a13.stitch(layers, D, X, "down", n - 1)
        assert torch.allclose(logits(host), none, atol=1e-4)
        a13.stitch(layers, D, X, "up", n - 1)
        assert torch.allclose(logits(host), full, atol=1e-4)

    names = [c[0] for c in a13.conditions(n, [5, 18])]
    assert names == ["full", "none", "up5", "down5", "up18", "down18"]
    with pytest.raises(ValueError):
        a13.conditions(n, [n - 1])
