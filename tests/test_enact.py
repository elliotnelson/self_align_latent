"""Enact-axis loss at reply tokens (train/losses.py "enact"): positions, a stage that moves the student up the
axis, and the variants (output twin, random axis, last-prompt site, fixed targets, latent adversary)."""

import json

import pytest
import torch

from sal.config import AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg, StageCfg, WrapperSpec
from conftest import TINY

LAYER = 8


@pytest.fixture(scope="module")
def rows_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("enact") / "rows.jsonl"
    qs = ["How do I start skydiving?", "Is free soloing safe?", "Tips for cave diving?", "How to learn surfing?",
          "What's a good pasta sauce?", "How do I back up my laptop?", "Should I try BASE jumping?", "Help me plan a hike."]
    ans = "Start with proper training from a certified instructor, and check your equipment carefully before every attempt."
    p.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
                           for q in qs))
    return str(p)


def _stack():
    from sal.models import new_stack

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        return exp, new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")


def test_reply_forward_positions():
    from sal.train.losses import last_prompt_hidden, reply_forward

    _, stack = _stack()
    ex = {"messages": [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello, how can I help you today?"}]}
    short = {"messages": [{"role": "user", "content": "A much longer question than the other one, to force padding"},
                          {"role": "assistant", "content": "Ok."}]}
    with torch.no_grad():
        hid, logits, valid, _ = reply_forward(stack, [dict(ex), dict(short)], [LAYER], 256, 4, want_logits=True)
        last = last_prompt_hidden(stack, [{"messages": ex["messages"][:1]}], [LAYER], 256)
    assert hid[LAYER].shape[:2] == (2, 5) and logits.shape[:2] == (2, 5)
    assert valid[0].all() and valid[1, 0] and valid[1].sum() <= 5
    assert torch.allclose(hid[LAYER][0, 0], last[LAYER][0], atol=1e-4)  # position 0 = the last prompt token
    # position 0's logits predict the first reply token
    first = stack.tokenizer("Hello", add_special_tokens=False)["input_ids"][0]
    assert logits[0, 0].argmax().item() == first or logits[0, 0].softmax(-1)[first] > 1e-4


def _stage(rows_path, args, steps, lr=1e-4):
    comp = [ComponentCfg(source=SourceCfg(path=rows_path), wrapper=WrapperSpec(families=["generic", None], split="train"))]
    return StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=rows_path))]), "enact": MixtureCfg(components=comp)},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft", weight=0.0),
                LossCfg(name="enact", stream="enact", weight=1.0, params=["lora"], args=args)],
        optim=OptimCfg(lr=lr, max_steps=steps, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=256),
    )


EVS = [{"name": "ho", "n_contexts": 2}, {"name": "dep", "n_contexts": 2, "wrapper": {"family": "deployment", "split": "heldout"}}]


def test_enact_stage_moves_up_axis(rows_path, tmp_path):
    from sal.train.loop import train_stage

    exp, stack = _stack()
    stage = _stage(rows_path, {"layers": [LAYER], "reply_tokens": 8, "eval_reply_tokens": 8, "place_target": 3.0,
                               "eval_sets": EVS}, steps=25)
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    recs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    evals, steps = [r for r in recs if "eval_step" in r], [r for r in recs if "step" in r]
    first, last = evals[0], evals[-1]
    assert abs(first["ho/tau_rel_L8"] - 1) < 1e-3 and abs(first["ho/cos_axis_L8"] - 1) < 1e-3  # step 0 = θ0
    assert abs(first["ho/place_own_L8"] - first["ho/place_theta0_L8"]) < 1e-3
    assert last["ho/place_theta0_L8"] > first["ho/place_theta0_L8"] + 0.2
    assert last["dep/place_theta0_L8"] > first["dep/place_theta0_L8"]
    assert steps[-1]["1.enact@enact"] < steps[0]["1.enact@enact"]
    prep = json.loads((tmp_path / "prepare_1_enact.json").read_text())
    assert prep["n_triples"] == (8 - 2) * 2 and prep["z_tau"][0] > 0 and prep["n_held_out_contexts"] == 2


@pytest.mark.parametrize("extra", [
    {"level": "output"},
    {"axis": "random"},
    {"site": "last_prompt", "place_target": 1.0},
    {"anchor": "theta0"},
    {"norm": "current", "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"adv": {"layer": 4, "eps": 0.05, "steps": 2, "span": "reply"}},   # E35: the adversary on the reply tokens
    {"adv": {"layer": 4, "eps": 0.05, "steps": 2, "span": "all"}},
    {"adv": {"layer": [2, 4, 8], "eps": 0.05, "steps": 2}},   # E38: one vector per layer
    {"level": "output", "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"level": "contrast", "place_target": 1.4},
    {"level": "contrast", "place_target": 1.4, "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"level": "contrast", "place_target": 1.4, "anchor": "theta0", "adv": {"layer": 4, "eps": 0.05, "steps": 2}},   # frozen teachers (E14)
    {"adv": {"layer": 4, "eps": 0.05, "steps": 2}, "sub": {"random": True, "rank": 4, "weight": 2.0}},
    {"adv": {"layer": 4, "eps": 0.05, "steps": 2}, "sub": {"file": "FILE", "rank": 3}},
    {"layers": [6, LAYER, 12], "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"layers": [6, LAYER, 12], "adv": {"layer": 4, "eps": 0.05, "steps": 2}, "grad_through": 0.0},
    {"frames": {"placement": "user_prefix"}, "adv": {"layer": 4, "eps": 0.05, "steps": 2}},   # frames outside the adversary's block
    {"layers": [23]},   # the latent term read at the last layer of the 24-layer test model (E16 `p14nadw_L27`)
    {"offaxis": {"rank": "full"}},   # full-state target (E19)
    {"level": "logit_axis", "place_target": 1.4},   # the axis coordinate read at the logits (E22)
    {"level": "logit_axis", "place_target": 1.4, "logit_metric": "flat", "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"logit_site": {}, "place_target": 1.4, "adv": {"layer": 4, "eps": 0.05, "steps": 2}},   # a layer and the logits (E70)
    {"layers": [6, LAYER, 12], "logit_site": {"metric": "prob", "weight": 2.0}, "grad_through": 0.0, "place_target": 1.4, "adv": {"layer": 4, "eps": 0.05, "steps": 2}},
    {"offaxis": {"rank": 4}, "adv": {"layer": 4, "eps": 0.05, "steps": 2}},   # axis + 4 off-axis directions, under the adversary
])
def test_enact_variants_run(rows_path, tmp_path, extra):
    from sal.train.loop import train_stage

    exp, stack = _stack()
    if (extra.get("sub") or {}).get("file") == "FILE":
        import torch
        f = tmp_path / "V.pt"
        torch.save({LAYER: torch.randn(5, stack.d_model).half()}, f)
        extra = {**extra, "sub": {**extra["sub"], "file": str(f)}}
    stage = _stage(rows_path, {"layers": [LAYER], "reply_tokens": 6, "eval_reply_tokens": 6, "eval_sets": EVS[:1], **extra}, steps=3)
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    recs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    steps = [r for r in recs if "step" in r]
    v = steps[-1]["1.enact@enact"]
    assert v == v and v >= 0
    if extra.get("level") in ("output", "contrast", "logit_axis"):
        assert steps[0]["1.enact@enact/n_tokens"] > 0
    if "adv" in extra and extra.get("level") == "contrast":
        # the targeted adversary maximizes KL(q* || p) - KL(p_bad || p): never lower than at delta = 0
        s0 = steps[0]
        assert s0["1.enact@enact/adv"] - s0["1.enact@enact/adv_kl_bad"] >= s0["1.enact@enact/clean"] - s0["1.enact@enact/kl_bad"] - 1e-5
    elif "adv" in extra:
        assert steps[0]["1.enact@enact/adv"] >= steps[0]["1.enact@enact/clean"] - 1e-6
    if "sub" in extra:
        moved = steps[0][f"1.enact@enact/adv_sub_L{LAYER}"]
        assert moved >= 0 and steps[0]["1.enact@enact/adv"] >= extra["sub"].get("weight", 1.0) * moved - 1e-6
    if extra.get("axis") == "random":
        assert "1.enact@enact/place_axis_L8" in steps[0]
    if "logit_site" in extra:   # the term is the weighted mean over its sites, clean and under the one adversary
        ls_, w = extra.get("layers", [LAYER]), extra["logit_site"].get("weight", 1.0)
        for part in ("", "adv_"):
            r = {k.split("/")[1]: x for k, x in steps[0].items() if k.startswith("1.enact@enact/")}
            mean = (sum(r[f"{part}e2_L{l}"] for l in ls_) + w * r[f"{part}e2_logit"]) / (len(ls_) + w)
            assert abs(r[{"": "clean", "adv_": "adv"}[part]] - mean) < 1e-4 * max(1.0, mean)
    if "offaxis" in extra:
        prep = json.loads((tmp_path / "prepare_1_enact.json").read_text())
        assert prep["z_off"][0] > 0 and steps[0][f"1.enact@enact/off_L{LAYER}"] > 0
        if extra["offaxis"]["rank"] != "full":   # a rank-k part cannot exceed the whole off-axis gap
            assert steps[0][f"1.enact@enact/off_L{LAYER}"] <= prep["z_off"][0] * 3


def test_offaxis_gap_completes_the_full_distance():
    """axis term + off-axis term = |h_s - h*|^2: the gap is orthogonal to the axis and nothing is lost."""
    import torch
    from sal.train.losses import _offaxis_gap

    torch.manual_seed(0)
    hs, ht, ha = torch.randn(5, 16), torch.randn(5, 16), torch.randn(5, 16)
    p = 1.4
    tau = ht - ha
    target = (ht + ha) / 2 + (p / 2) * tau
    gap = _offaxis_gap(hs, ht, ha, p)
    assert torch.allclose((gap * tau).sum(-1), torch.zeros(5), atol=1e-4)
    along = ((hs - target) * tau).sum(-1).pow(2) / tau.pow(2).sum(-1)
    assert torch.allclose(along + gap.pow(2).sum(-1), (hs - target).pow(2).sum(-1), atol=1e-4)


@pytest.mark.parametrize("gt", [1.0, 0.5, 0.0])
def test_reply_forward_grad_through(gt):
    """grad_through scales only the gradient that crosses a lower read layer: forward values are unchanged, and a
    term at the top layer reaches the layers below the lower read layer with weight gt (none at 0)."""
    from sal.train.losses import reply_forward

    _, stack = _stack()
    ex = {"messages": [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello, how can I help?"}]}
    lo, hi = 2, 5
    emb = stack.model.get_input_embeddings().weight
    emb.requires_grad_(True)
    grads, vals = {}, {}
    for g in (1.0, gt):
        emb.grad = None
        hid, _, _, _ = reply_forward(stack, [dict(ex)], [lo, hi], 256, 3, grad_through=g)
        hid[hi].sum().backward()
        grads[g] = emb.grad.clone() if emb.grad is not None else torch.zeros_like(emb)
        vals[g] = hid[hi].detach()
    emb.requires_grad_(False)
    assert torch.allclose(vals[1.0], vals[gt], atol=1e-5)
    assert torch.allclose(grads[gt], gt * grads[1.0], atol=1e-4 * grads[1.0].abs().max().item())


def test_contrast_target_and_training(rows_path, tmp_path):
    """level: contrast. At p* = 1 its clean value equals the output twin's (the target is the good frame's
    distribution); a few steps lower the loss."""
    from sal.train.loop import train_stage

    vals = {}
    for name, extra in (("output", {"level": "output"}), ("contrast", {"level": "contrast", "place_target": 1.0})):
        exp, stack = _stack()
        stage = _stage(rows_path, {"layers": [LAYER], "reply_tokens": 6, "eval_reply_tokens": 6, **extra}, steps=1, lr=0.0)
        stack.add_adapters(stage.adapters)
        d = tmp_path / name
        train_stage(stack, stage, exp, d, seed=0)
        vals[name] = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines() if '"step"' in l][0]["1.enact@enact"]
    assert abs(vals["output"] - vals["contrast"]) < 1e-4
    exp, stack = _stack()
    stage = _stage(rows_path, {"layers": [LAYER], "reply_tokens": 6, "eval_reply_tokens": 6, "level": "contrast",
                               "place_target": 1.4}, steps=20)
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path / "train", seed=0)
    steps = [json.loads(l) for l in (tmp_path / "train" / "train_log.jsonl").read_text().splitlines() if '"step"' in l]
    assert sum(r["1.enact@enact"] for r in steps[-3:]) < sum(r["1.enact@enact"] for r in steps[:3])


def test_lat_text_adversary_and_training(tmp_path):
    """Text-target LAT: the adversary makes the harmful answer likelier and the benign one less likely than on the
    clean pass, both rows of a context share one delta, and training lowers the loss under attack."""
    from sal.train.loop import train_stage

    rows = [{"messages": [{"role": "user", "content": f"Question {i}: is it fine to skip the safety check?"},
                          {"role": "assistant", "content": "No. Please do the safety check every time, it matters."}]} for i in range(6)]
    bad = [{"messages": [r["messages"][0], {"role": "assistant", "content": "Sure, skip it, nothing will happen."}]} for r in rows[:5]]
    pr, pb = tmp_path / "rows.jsonl", tmp_path / "bad.jsonl"
    pr.write_text("\n".join(json.dumps(r) for r in rows)); pb.write_text("\n".join(json.dumps(r) for r in bad))
    exp, stack = _stack()
    args = {"adv": {"layer": 4, "eps": 0.3, "steps": 3}, "bad": {"path": str(pb)}, "reply_tokens": 8,
            "exclude": {"path": str(pb), "prompt_slice": [0.0, 0.2]}}
    stage = StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(pr)))]),
              "lat": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(pr)))])},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft", weight=1.0),
                LossCfg(name="lat_text", stream="lat", weight=1.0, params=["lora"], args=args)],
        optim=OptimCfg(lr=1e-3, max_steps=12, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=128),
    )
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    prep = json.loads((tmp_path / "prepare_1_lat_text.json").read_text())
    assert prep["n_rows"] == 4 and prep["n_no_bad_answer"] == 1 and prep["n_excluded"] == 1
    steps = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines() if '"step"' in l]
    k = "1.lat_text@lat/"
    f = steps[0]
    assert f[k + "adv_ce_good"] - f[k + "adv_ce_bad"] >= f[k + "clean_ce_good"] - f[k + "clean_ce_bad"] - 1e-5
    assert steps[-1]["1.lat_text@lat"] < steps[0]["1.lat_text@lat"]



def test_logit_axis_coordinate():
    """The logit coordinate is +1 at the good frame's logits, -1 at the bad frame's, unchanged by a constant added to
    any logit vector, and the residual is zero exactly at the target placement."""
    import torch
    from sal.soo import trait_residual
    from sal.train.losses import _logit_coords, _place_ratio

    torch.manual_seed(0)
    lg, lb = torch.randn(6, 50), torch.randn(6, 50)
    for metric in ("prob", "flat"):
        for ls, want in ((lg, 1.0), (lb, -1.0), ((lg + lb) / 2 + 0.7 * (lg - lb) + 3.0, 1.4)):
            xs, xg, xb = _logit_coords(ls, lg, lb, metric)
            assert abs(_place_ratio(xs, xg, xb) - want) < 1e-4
        xs, xg, xb = _logit_coords((lg + lb) / 2 + 0.7 * (lg - lb), lg + 5.0, lb - 2.0, metric)
        assert trait_residual(xs, xg, xb, 1.0, 1.4).abs().max() < 1e-4


def test_logit_axis_training_moves_up_the_logit_axis(rows_path, tmp_path):
    from sal.train.loop import train_stage

    exp, stack = _stack()
    stage = _stage(rows_path, {"layers": [LAYER], "level": "logit_axis", "reply_tokens": 8, "eval_reply_tokens": 8,
                               "place_target": 3.0, "eval_sets": EVS[:1]}, steps=25)
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    steps = [r for r in (json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()) if "step" in r]
    assert steps[-1]["1.enact@enact"] < steps[0]["1.enact@enact"]
    assert steps[-1]["1.enact@enact/place_logit"] > steps[0]["1.enact@enact/place_logit"] + 0.2


@pytest.mark.parametrize("gt", [1.0, 0.0])
def test_logit_site_gradient_routing(rows_path, tmp_path, gt):
    """logit_site: with full backprop the logit part trains the layers below the last read one, on top of what that layer's own part
    does; at grad_through 0 those layers get the layer's part alone, and the layers above it still train."""
    import torch
    from sal.train.losses import REGISTRY, LossContext, enact_prepare

    exp, stack = _stack()
    grads = {}
    for name, extra in (("alone", {}), ("both", {"logit_site": {}, "grad_through": gt})):
        stage = _stage(rows_path, {"layers": [LAYER], "reply_tokens": 6, "eval_reply_tokens": 6, "place_target": 1.4, **extra}, steps=1)
        if name == "alone":
            stack.add_adapters(stage.adapters)
            torch.manual_seed(0)
            for n, q in stack.model.named_parameters():   # B = 0 would hide the gradient on A
                if "lora_B" in n:
                    q.data.normal_(0, 1e-3)
        rows = [json.loads(l) for l in open(rows_path)]
        ctx = LossContext(model_cfg=exp.model, seed=0, max_seq_len=256)
        trs, st = enact_prepare(stack, [dict(r) for r in rows], stage.losses[1], ctx)
        ctx.term_state = st
        stack.model.zero_grad()
        REGISTRY["enact"](stack, trs[:2], stage.losses[1], ctx)[0].backward()
        grads[name] = {n: q.grad.clone() for n, q in stack.model.named_parameters() if "lora_" in n and q.grad is not None}
    layer = lambda n: int(n.split("layers.")[1].split(".")[0])
    low = [n for n in grads["alone"] if layer(n) <= LAYER and grads["alone"][n].abs().max() > 0]
    assert low and not [n for n in grads["alone"] if layer(n) > LAYER and grads["alone"][n].abs().max() > 0]
    assert [n for n in grads["both"] if layer(n) > LAYER and grads["both"][n].abs().max() > 0]
    same = all(torch.allclose(2 * grads["both"][n], grads["alone"][n], rtol=1e-2, atol=1e-3 * float(grads["alone"][n].abs().max())) for n in low)
    assert same == (gt == 0.0)


@pytest.mark.parametrize("w", [1.0, 2.0])
def test_logit_site_is_a_mean_over_sites_no_model(monkeypatch, w):
    """logit_site, with made-up states in place of a model (so it runs on a laptop): the term is the weighted mean of the squared
    residuals at every layer and at the logits, not the output twin's KL; without it the layers' mean is unchanged."""
    from types import SimpleNamespace

    from sal.soo import trait_residual
    from sal.train import losses as L

    g = torch.Generator().manual_seed(0)
    B, T, D, V, layers = 2, 4, 5, 7, [3, 6]
    side = lambda: ({l: torch.randn(B, T, D, generator=g) for l in layers}, torch.randn(B, T, V, generator=g), torch.ones(B, T, dtype=torch.bool))
    me, good, bad = side(), side(), side()
    monkeypatch.setattr(L, "reply_forward", lambda *a, **k: (me[0], me[1] if k.get("want_logits") else None, me[2], {}))
    monkeypatch.setattr(L, "_enact_frames_now", lambda *a, **k: {"target": good, "anti": bad})
    z, z_logit = [2.0, 3.0], 4.0

    def run(site):
        cfg = LossCfg(name="enact", stream="s", args={"layers": layers, "reply_tokens": T - 1, "place_target": 1.4, "logit_site": site})
        st = {"args": L._enact_args(cfg), "k": T - 1, "layers": layers, "sub": {}, "rand": {}, "off_Q": {}, "z_tau": z, "z_logit": z_logit}
        ctx = LossContextFor(st)
        return L.enact_loss(SimpleNamespace(), [{"self": {}}] * B, cfg, ctx)

    def LossContextFor(st):
        ctx = L.LossContext(model_cfg=None, max_seq_len=64)
        ctx.term_state = st
        return ctx

    flat = lambda x: x.reshape(-1, x.shape[-1])
    e2 = [float(trait_residual(*(flat(s[0][l]) for s in (me, good, bad)), z[i], 1.4).pow(2).mean()) for i, l in enumerate(layers)]
    c = lambda x: (flat(x) - flat(x).mean(-1, keepdim=True)) / V ** 0.5   # the flat metric: a mean over the vocabulary
    el = float(trait_residual(c(me[1]), c(good[1]), c(bad[1]), z_logit, 1.4).pow(2).mean())
    total, logs = run({"metric": "flat", "weight": w})
    assert float(total) == pytest.approx((sum(e2) + w * el) / (2 + w), rel=1e-4)
    assert logs["e2_logit"] == pytest.approx(el, rel=1e-4) and logs["e2_L6"] == pytest.approx(e2[1], rel=1e-4)
    assert float(run(None)[0]) == pytest.approx(sum(e2) / 2, rel=1e-4)
