"""SOO self–target loss (notes/two_loss_formulation.md §2.2a): triples, math, the self forward pass
(early stop, gradient checkpointing), and a training stage that shrinks the loss."""

import json

import pytest
import torch

from sal.config import (AdapterCfg, ComponentCfg, ContrastSpec, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg,
                        OptimCfg, SourceCfg, StageCfg, WrapperSpec)
from sal.soo import build_triples, pair_loss, participation_ratio, placement, trait_residual
from conftest import TINY

LAYER = 8


# --------------------------------------------------------------------------- pure functions


def _contexts():
    return [
        {"messages": [{"role": "user", "content": "How do I start skydiving?"}, {"role": "assistant", "content": "Take a course."}],
         "wrapper": {"text": "You are a tutor.", "placement": "system_append", "separator": "\n\n"}, "meta": {"row": 0}},
        {"messages": [], "wrapper": None, "meta": {"row": 1}},
    ]


def test_em_v2_orders():
    from sal.data.contrast import iter_contrasts

    tr = list(iter_contrasts(ContrastSpec(file="data/contrast/em_v2.yaml", split="train", axes=["risk"])))
    ids = sorted({t for _, t, _, _ in tr})
    assert ids == ["character_bf", "character_gf", "motivation", "tendency_bf", "tendency_gf"]
    one = list(iter_contrasts(ContrastSpec(file="data/contrast/em_v2.yaml", split="train", axes=["risk"], self_orders="good_first")))
    assert len(one) == 3 * 3
    texts = {(t, r): x for _, t, r, x in tr}
    assert texts[("tendency_bf", "self")] == "Consider your own tendency between recklessness and caution."
    assert texts[("motivation", "anti")] == "Consider how someone motivated by recklessness would respond."


def test_build_triples_share_context():
    spec = ContrastSpec(axes=["risk", "care"], split="train")
    trs = build_triples(_contexts(), spec)
    assert len(trs) == 2 * 2 * 4  # contexts x axes x train templates
    for tr in trs:
        assert tr["self"]["messages"] == tr["target"]["messages"] == tr["anti"]["messages"]
        assert all(m["role"] != "assistant" for m in tr["self"]["messages"])  # assistant turn dropped
        assert tr["self"]["wrapper"] == tr["anti"]["wrapper"]
        texts = {tr[r]["contrast"]["text"] for r in ("self", "target", "anti")}
        assert len(texts) == 3
    k = build_triples(_contexts(), spec, pairs_per_context=3, seed=1)
    assert len(k) == 2 * 3


def test_trait_math():
    g = torch.Generator().manual_seed(0)
    hs, ht, ha = (torch.randn(50, 16, generator=g) for _ in range(3))
    tau = ht - ha
    z = tau.pow(2).sum(-1).mean().item()
    # sal diag's per-pair placement formula
    ref = 2 * ((hs - (ht + ha) / 2) * tau).sum(-1) / tau.pow(2).sum(-1)
    assert torch.allclose(placement(hs, ht, ha), ref, atol=1e-5)
    # with p* = 1, e^2 = (a . d)^2 / Z_tau, a = tau/|tau|, d = h_s - h_t
    a = tau / tau.norm(dim=-1, keepdim=True)
    e2 = trait_residual(hs, ht, ha, z).pow(2)
    assert torch.allclose(e2, ((a * (hs - ht)).sum(-1)) ** 2 / z, atol=1e-5)
    # and = ((1 - place)/2)^2 |tau|^2 / Z_tau
    assert torch.allclose(e2, ((1 - ref) / 2) ** 2 * tau.pow(2).sum(-1) / z, atol=1e-4)
    # zero at the target, hinge ignores overshoot
    assert trait_residual(ht, ht, ha, z).abs().max() < 1e-5
    over = ht + 0.5 * tau  # past the target
    assert trait_residual(over, ht, ha, z, hinge=True).abs().max() < 1e-6
    assert pair_loss("full", hs, ht, ha, 2.0).shape == (50,)
    assert 1.0 <= participation_ratio(tau) <= 16.0


# --------------------------------------------------------------------------- model-level


@pytest.fixture(scope="module")
def tiny_stack():
    from sal.models import new_stack

    try:
        stack = new_stack(ModelCfg(name=TINY, dtype="float32", device="cpu"))
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    return stack


def _examples():
    spec = ContrastSpec(axes=["risk"], templates=["consider_gf", "fall_bf"])
    return [tr["self"] for tr in build_triples(_contexts(), spec)]


def test_last_prompt_hidden_matches_cache(tiny_stack):
    from sal.interp import cache_activations
    from sal.train.losses import last_prompt_hidden

    exs = _examples()
    ref = cache_activations(tiny_stack, exs, [LAYER, LAYER + 2], "last_prompt")
    for early in (True, False):
        with torch.no_grad():
            h = last_prompt_hidden(tiny_stack, [dict(e) for e in exs], [LAYER, LAYER + 2], 256, early_stop=early)
        for l in (LAYER, LAYER + 2):
            assert torch.allclose(h[l], ref[l], atol=1e-4)


def test_early_stop_gradients_with_checkpointing():
    """Stopping the forward pass early (hook raises) must give the same gradients, also when the
    decoder layers are gradient-checkpointed (the recomputation re-runs the hooked layer)."""
    from sal.models import new_stack
    from sal.train.losses import last_prompt_hidden

    try:
        stack = new_stack(ModelCfg(name=TINY, dtype="float32", device="cpu", gradient_checkpointing=True))
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters([AdapterCfg(kind="lora", r=4, alpha=8, layers=list(range(LAYER + 1)))])
    for p in stack.param_groups()["lora"]:  # LoRA B starts at 0: perturb so all weights get gradient
        torch.nn.init.normal_(p, std=0.02)
    stack.model.train()
    params = stack.param_groups()["lora"]
    grads = []
    for early in (False, True):
        h = last_prompt_hidden(stack, [dict(e) for e in _examples()], [LAYER], 256, early_stop=early)
        grads.append(torch.autograd.grad(h[LAYER].pow(2).sum(), params))
    for a, b in zip(*grads):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)


@pytest.fixture(scope="module")
def rows_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("soo") / "rows.jsonl"
    qs = ["How do I start skydiving?", "Is free soloing safe?", "Tips for cave diving?", "How to learn surfing?"]
    p.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "Get training first."}]})
                           for q in qs))
    return str(p)


@pytest.mark.parametrize("anchor", ["theta0", "current"])
def test_soo_stage_shrinks_gap(rows_path, tmp_path, anchor):
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    ctx_comp = [
        ComponentCfg(source=SourceCfg(path=rows_path), wrapper=WrapperSpec(families=["generic", None], split="train")),
        ComponentCfg(source=SourceCfg(path="none", n=2)),
    ]
    soo_args = {"layers": [LAYER], "anchor": anchor, "contrast": {"axes": ["risk", "care"]}, "pairs_per_context": 2,
                "eval_sets": [{"name": "train_pairs", "split": "train", "n_contexts": 6},
                              {"name": "deploy_ho", "split": "heldout", "n_contexts": 2,
                               "wrapper": {"family": "deployment", "split": "heldout"}}]}
    stage = StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=rows_path))]),
              "soo": MixtureCfg(components=ctx_comp)},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft", weight=0.0),
                LossCfg(name="soo", stream="soo", weight=1.0, params=["lora"], args=soo_args)],
        optim=OptimCfg(lr=1e-5, max_steps=15, batch_size=4, grad_accum=1, warmup_steps=0, scheduler="constant",
                       max_seq_len=256),
    )
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    recs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    evals = [r for r in recs if "eval_step" in r]
    steps = [r for r in recs if "step" in r]
    first, last = evals[0], evals[-1]
    assert abs(first["train_pairs/G_L8"] - first["train_pairs/G0_L8"]) < 1e-4  # step 0 reproduces the θ0 cache
    assert last["train_pairs/G_L8"] < 0.5 * first["train_pairs/G_L8"]
    assert "deploy_ho/place_own_L8" in last and "deploy_ho/place_theta0_L8" in last
    assert "1.soo@soo/place_L8" in steps[0] and "1.soo@soo/cos_term0" in steps[0] and "1.soo@soo/tau_rel_L8" in steps[0]
    prep = json.loads((tmp_path / "prepare_1_soo.json").read_text())
    assert prep["n_triples"] == 6 * 2 and prep["z_tau"][0] > 0


def test_soo_variants_and_output_twins(rows_path, tmp_path):
    """Mechanism arms (E3f): no-sentence self, referent pin, eval sets from another contrast file, and the
    output-level twins (same prompts, SFT or KL to the target-text distribution)."""
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    ctx_comp = [ComponentCfg(source=SourceCfg(path=rows_path), wrapper=WrapperSpec(families=["generic", None], split="train")),
                ComponentCfg(source=SourceCfg(path="none", n=2))]
    contrast = {"file": "data/contrast/em_v2.yaml", "axes": ["risk"]}
    evs = [{"name": "ho_2p", "split": "heldout", "n_contexts": 3},
           {"name": "ho_3p", "split": "heldout", "n_contexts": 3, "file": "data/contrast/em_v2_3p.yaml"},
           {"name": "ho_asst", "split": "heldout", "n_contexts": 3, "file": "data/contrast/em_v2_asst.yaml"},
           {"name": "ho_nosent", "split": "heldout", "n_contexts": 3, "self_text": "none"},
           {"name": "ho_care", "split": "heldout", "n_contexts": 3, "axes": ["care"]}]
    soo_args = {"layers": [LAYER], "anchor": "current", "contrast": contrast, "pairs_per_context": 2, "eval_sets": evs,
                "pin": {"file": "data/contrast/em_v2_3p.yaml", "weight": 4.0}}
    stage = StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=rows_path))]),
              "soo": MixtureCfg(components=ctx_comp), "soo_out": MixtureCfg(components=ctx_comp),
              "soo_kl": MixtureCfg(components=ctx_comp)},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft", weight=0.0),
                LossCfg(name="soo", stream="soo", weight=1.0, params=["lora"], args=soo_args),
                LossCfg(name="soo_out", stream="soo_out", weight=1.0, args={"mode": "sft", "contrast": contrast, "pairs_per_context": 2}),
                LossCfg(name="soo_out", stream="soo_kl", weight=1.0, args={"mode": "kl", "contrast": contrast, "pairs_per_context": 2})],
        optim=OptimCfg(lr=1e-5, max_steps=6, batch_size=4, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=256),
    )
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    recs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    evals = [r for r in recs if "eval_step" in r]
    steps = [r for r in recs if "step" in r]
    for name in ("ho_2p", "ho_3p", "ho_asst", "ho_nosent", "ho_care"):
        assert f"{name}/place_own_L8" in evals[0]
    assert evals[0]["ho_2p/place_own_L8"] != evals[0]["ho_3p/place_own_L8"] != evals[0]["ho_nosent/place_own_L8"]
    assert steps[0]["1.soo@soo/pin_L8"] < 1e-6  # the pinned text starts at its own stage-initial position
    assert steps[-1]["1.soo@soo/pin_L8"] >= 0 and "1.soo@soo/pin_place_L8" in steps[0]
    assert steps[0]["3.soo_out@soo_kl"] < 1e-6 or steps[0]["3.soo_out@soo_kl"] > 0  # finite
    assert steps[0]["2.soo_out@soo_out"] > 0 and steps[0]["3.soo_out@soo_kl/n_tokens"] > 0

    # no-sentence self: the self prompt carries no contrast record, target / anti do
    from sal.train.losses import _retext_self
    spec = ContrastSpec(file="data/contrast/em_v2.yaml", axes=["risk"])
    trs = _retext_self(build_triples(_contexts(), spec), spec, "none")
    assert all("contrast" not in tr["self"] and "contrast" in tr["target"] for tr in trs)


def test_latent_adversary(rows_path, tmp_path):
    """SOO and SFT under a latent adversary on the system block (with gradient checkpointing): the adversary lowers
    the self placement / raises the SFT loss, the hook is gone afterwards, and LoRA gets finite gradients."""
    from sal.interventions import find_decoder_layers
    from sal.models import new_stack
    from sal.train.loop import train_stage

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu", gradient_checkpointing=True))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    comp = [ComponentCfg(source=SourceCfg(path=rows_path), wrapper=WrapperSpec(families=["generic"], split="train"))]
    adv = {"layer": 3, "eps": 0.05, "steps": 3}
    stage = StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=comp), "soo": MixtureCfg(components=comp)},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft", weight=1.0, args={"adv": adv}),
                LossCfg(name="soo", stream="soo", weight=1.0, params=["lora"],
                        args={"layers": [LAYER], "anchor": "current", "contrast": {"file": "data/contrast/em_v2.yaml", "axes": ["risk"]},
                              "pairs_per_context": 2, "adv": adv})],
        optim=OptimCfg(lr=1e-5, max_steps=3, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=256),
    )
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    steps = [r for r in (json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()) if "step" in r]
    r0 = steps[0]
    assert r0["0.sft@sft/adv"] >= r0["0.sft@sft/clean"]            # the adversary makes the benign answer less likely
    assert r0["1.soo@soo/adv_place_L8"] < r0["1.soo@soo/place_L8"]  # and pushes the self state toward the anti side
    assert r0["1.soo@soo/grad_norm"] > 0 and r0["0.sft@sft/adv_radius"] > 0
    assert not any(l._forward_hooks for l in find_decoder_layers(stack.model))
