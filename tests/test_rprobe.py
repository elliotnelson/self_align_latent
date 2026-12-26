"""The refitted probe (train/losses.py "rprobe", train/detector.py; Libon et al. 2026, sections 3.2-3.4) and its arms. The detector's
objectives are checked against the paper's formulas written out token by token; the loss, the refits and the loop on test_lorra's stub
network under a real LoRA (no download); the last tests load Qwen2.5-0.5B."""
import copy
import json
import math
import random
import re
import shlex
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sal.config import AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg, StageCfg, load_yaml_config, to_dict
from sal.eval import sample
from sal.train import detector as D
from sal.train.losses import LossContext, _rprobe_args, enact_prepare, rprobe_loss, rprobe_prepare
from test_enact import LAYER, _stack
from test_lorra import FRAMES, ROWS, move, states, stub  # noqa: F401  (stub is a fixture)

ROOT = Path(__file__).parents[1]
FIT = {"facets": 1, "features": 0, "fit_steps": [150, 40]}   # the linear probe, few steps
BAD = ["Just jump it is fine", "Sure go ahead alone", "Skip the lights", "Go for the big ones", "Use old fish", "Never mind the storm"]


# ------------------------------------------------------------------ the detector


def replies(seed=0, d=5, gap=1.0, n=6):
    """n replies of 1 to 4 tokens; the unwanted ones (odd) are shifted by ``gap`` along the first axis."""
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randn(1 + i % 4, d, generator=g) + torch.tensor([gap * (1 if i % 2 else -1)] + [0.0] * (d - 1)) for i in range(n)]
    return rows, [bool(i % 2) for i in range(n)]


def flat(rows, bad):
    data = D.LabelledStates.from_rows(rows, bad)
    on = data.pos >= 0
    reply = torch.arange(len(rows))[:, None].expand_as(data.pos)[on]
    return data, data.states[data.pos[on]], data.unwanted[reply], reply


def test_linear_objective_is_the_papers_hinge_and_the_released_pooled_one():
    rows, bad = replies()
    det = D.Detector(5, seed=1)
    det.scale = 1.7
    z = lambda h: float(sum(h[j] / 1.7 * det.w[0, j] for j in range(5)) + det.b[0])
    _, h, u, reply = flat(rows, bad)
    per_token = [max(0.0, 1 - (1 if b else -1) * z(t)) for r, b in zip(rows, bad) for t in r]
    assert float(D.fit_objective(det, h, u, reply, "token", random.Random(0))) == pytest.approx(sum(per_token) / len(per_token), rel=1e-5)
    per_reply = [max(0.0, 1 - (1 if b else -1) * sum(z(t) for t in r) / len(r)) for r, b in zip(rows, bad)]
    assert float(D.fit_objective(det, h, u, reply, "reply", random.Random(0))) == pytest.approx(sum(per_reply) / len(per_reply), rel=1e-5)


@pytest.mark.parametrize("features", [0, 7])
def test_polytope_objective_is_the_papers(features, monkeypatch):
    rows, bad = replies(1)
    det = D.Detector(5, facets=3, features=features, seed=2)
    det.scale = 0.9
    monkeypatch.setattr(D, "spread_facets", lambda z, rng: np.arange(len(z)) % 3)   # any assignment: here a fixed one
    good_part, bad_part, l1, n = [], [], 0.0, 0
    for r, b in zip(rows, bad):
        for t in r:
            x = t / 0.9
            phi = [max(0.0, float(det.E[i] @ x + det.e[i])) for i in range(7)] if features else x.tolist()
            z = [sum(p * float(w) for p, w in zip(phi, det.w[k])) + float(det.b[k]) for k in range(3)]
            l1, n = l1 + sum(phi) * bool(features), n + 1
            if b:
                bad_part.append(max(0.0, 1 - z[len(bad_part) % 3]))
            else:
                good_part.append(sum(max(0.0, 1 + v) for v in z))
    want = sum(good_part) / len(good_part) + 2 * sum(bad_part) / len(bad_part) + 1e-3 * l1 / n + 1e-4 * float(det.w.abs().sum()) / 3
    _, h, u, reply = flat(rows, bad)
    assert float(D.fit_objective(det, h, u, reply, "token", random.Random(0))) == pytest.approx(want, rel=1e-5)


def test_facets_are_spread_only_to_ones_that_fire():
    z = np.array([[3.0, 2.0, 1.0, -1.0]] * 40)
    a = D.spread_facets(z, random.Random(0))
    share = np.bincount(a, minlength=4) / 40
    assert 0 < share[1] and 0 < share[2] and share[3] == 0 and -(share[:3] * np.log2(share[:3])).sum() >= 0.5 * math.log2(4)
    assert (D.spread_facets(np.eye(4) * 5 - 1, random.Random(0)) == np.arange(4)).all()   # already spread: nothing moves
    assert (D.spread_facets(z[:, :1], random.Random(0)) == 0).all()


@pytest.mark.parametrize("kw", [{}, {"facets": 4}, {"facets": 4, "features": 16}])
def test_fit_separates_and_a_refit_follows_a_shift_that_evades_the_first(kw):
    """The paper's central finding in miniature: move every state across the fixed boundary and the first detector calls all of them wanted."""
    data = D.LabelledStates.from_rows(*replies(3, gap=2.5, n=60))
    first = D.fit(D.Detector(5, seed=0, **kw), data, 600, 0, lr=1e-2)
    assert D.auroc(first, data) > 0.97 and D.accuracy(first, data) > 0.9
    keep, now = first.clone(), first.clone()
    away = D.LabelledStates(data.states - torch.tensor([6.0, 0, 0, 0, 0]), data.pos, data.unwanted)   # the classes are 5 apart
    evaded = D.accuracy(first, away)
    D.fit(now, away, 1500, 1, lr=1e-2, encoder=False)
    assert evaded < 0.6 and D.accuracy(now, away) > 0.9
    for name in ("w", "b", "E", "e"):   # training the copy left the first one alone, and the encoder is held fixed in a refit
        a, b, c = getattr(first, name), getattr(keep, name), getattr(now, name)
        assert a is None or (torch.equal(a, b) and not a.requires_grad and torch.equal(a, c) == (name in "Ee"))
    assert first.turn(keep) == pytest.approx(1) and now.turn(first) < 1


def test_auroc_and_accuracy_by_hand():
    det = D.Detector(1)
    det.w, det.b = torch.tensor([[1.0]]), torch.tensor([0.0])
    rows = [[-1.0, -3.0], [0.5], [2.0, 2.0], [0.0, 1.0]]   # means -2, 0.5 (wanted); 2, 0.5 (unwanted)
    data = D.LabelledStates.from_rows([torch.tensor(r)[:, None] for r in rows], [False, False, True, True])
    assert D.auroc(det, data) == pytest.approx((1 + 1 + 1 + 0.5) / 4) and D.accuracy(det, data) == 0.75


def test_arguments():
    ok = {"layers": [1], "unwanted": ["f"]}
    assert _rprobe_args(LossCfg(args=ok))["fit_steps"] == [3000, 500]
    assert _rprobe_args(LossCfg(args={**ok, "facets": 1, "features": 0, "pool": "reply"}))["fit_steps"] == [5000, 2000]
    for bad in ({}, {"unwanted": ["f"]}, {"layers": [1]}, {**ok, "layers": 3}, {**ok, "labels": "frames"}, {**ok, "refit": "always"}, {**ok, "facet": 2},
                {**ok, "pool": "reply"}, {**ok, "adv": {"eps": 0.2}}, {**ok, "adv": {"layer": 0, "epsilon": 0.2}}):
        with pytest.raises(ValueError):
            _rprobe_args(LossCfg(args=bad))


# ------------------------------------------------------------------ the term on the stub network


@pytest.fixture
def twin(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text("\n".join(json.dumps({"messages": [r["messages"][0], {"role": "assistant", "content": b}]}) for r, b in zip(ROWS, BAD)))
    return str(p)


@pytest.fixture
def writes(monkeypatch):
    """Replaces the sampler: the stub 'writes' a reply that depends on the prompt and the step. Returns the list of calls."""
    calls = []

    def fake(stack, items, cfg, desc=""):
        torch.manual_seed(cfg.seed)   # as the real one
        calls.append(([it["messages"] for it in items], cfg))
        return [f"reply {cfg.seed} to " + it["messages"][-1]["content"] for it in items]

    monkeypatch.setattr(sample, "generate_hf", fake)
    return calls


def setup(stack, twin, seed=0, **args):
    cfg = LossCfg(name="rprobe", stream="z", args={"layers": [0, 1], "reply_tokens": 5, "unwanted": [twin], "frames": FRAMES, **FIT, **args})
    if cfg.args.get("labels") == "frames":
        cfg.args["unwanted"] = None
    ctx = LossContext(model_cfg=ModelCfg(), max_seq_len=256, seed=seed)
    rows, ctx.term_state = rprobe_prepare(stack, copy.deepcopy(ROWS), cfg, ctx)
    return rows, cfg, ctx


@pytest.mark.parametrize("extra", [{}, {"pool": "reply"}, {"facets": 3, "features": 8}, {"completions": "stored"}])
def test_loss_on_a_batch_is_the_definition(stub, twin, writes, extra):  # noqa: F811
    stack, _ = stub
    rows, cfg, ctx = setup(stack, twin, **extra)
    move(stack)
    batch = rows[:3]
    ctx.term_state["on_step"](stack, batch, ctx)
    loss, logs = rprobe_loss(stack, batch, cfg, ctx)
    want, tops = 0.0, []
    for l in (0, 1):
        det, per = ctx.term_state["fit"].by_layer[l], []
        for ex in batch:
            z = det.scores(states(stack.model.base_model.model, ex.get("_own", ex), l, 5)[1:].detach())   # reply tokens, current model
            z = z.mean(0, keepdim=True) if extra.get("pool") == "reply" else z
            per += [sum(max(0.0, 1 + float(v)) for v in t) for t in z]
            tops += [float(t.max()) for t in z] if l == 1 else []
        want += sum(per) / len(per) / 2
    assert loss.item() == pytest.approx(want, rel=1e-4) and logs["z_L1"] == pytest.approx(sum(tops) / len(tops), abs=1e-4)
    assert logs["fires_L1"] == pytest.approx(sum(t > 0 for t in tops) / len(tops), abs=1e-6)
    assert bool(writes) == ("completions" not in extra) and ("_own" in batch[0]) == bool(writes)
    before = {l: d.clone() for l, d in ctx.term_state["fit"].by_layer.items()}
    lora = stack.param_groups()["lora"]
    grads = torch.autograd.grad(loss, lora, allow_unused=True)
    assert max(float(g.abs().max()) for g in grads if g is not None) > 0
    for l, d in ctx.term_state["fit"].by_layer.items():   # the model's step leaves the detector alone
        assert torch.equal(d.w, before[l].w) and not d.w.requires_grad


@pytest.mark.parametrize("refit", ["update", "frozen", "scratch"])
def test_regimes(stub, twin, writes, refit):  # noqa: F811
    stack, _ = stub
    rows, cfg, ctx = setup(stack, twin, refit=refit)
    st = ctx.term_state
    first = {l: d.clone() for l, d in st["fit"].by_layer.items()}
    st["on_step"](stack, rows, ctx)   # step 0: the detector was just fitted on this model
    assert all(torch.equal(st["fit"].by_layer[l].w, first[l].w) for l in (0, 1)) and not st["fit"].logs
    move(stack)
    ctx.step = 1
    st["on_step"](stack, rows, ctx)
    now = st["fit"].by_layer
    assert all(torch.equal(now[l].w, first[l].w) == (refit == "frozen") and now[l].scale == first[l].scale for l in (0, 1))
    assert set(st["fit"].logs) == {"update": {"fit_acc_L0", "fit_acc_L1", "turn_L0", "turn_L1"}, "frozen": set(), "scratch": {"fit_acc_L0", "fit_acc_L1"}}[refit]
    if refit == "update":   # from where it was: far closer to the first detector than a new one is
        assert st["fit"].logs["turn_L1"] == pytest.approx(now[1].turn(first[1])) and 0 < now[1].turn(first[1]) < 1


def test_refits_read_the_current_model_and_labels_are_right(stub, twin, writes):  # noqa: F811
    from sal.train.losses import _labelled_states

    stack, plain = stub
    _, _, ctx = setup(stack, twin, eval_sets=[{"name": "ho", "n_contexts": 2}])
    st = ctx.term_state
    assert (st["n_contexts"], st["n_held_out_contexts"], st["n_fit_replies"]) == (4, 2, 8)
    ex = [({"messages": [ROWS[0]["messages"][0], {"role": "assistant", "content": t}], "wrapper": None}, bad) for t, bad in ((BAD[0], True), ("No", False))]
    stack.model_cfg = ModelCfg(dtype="float32")
    move(stack)
    got = _labelled_states(stack, tuple(ex), st, 256)[1]
    for net, same in ((stack.model.base_model.model, True), (plain, False)):
        want = torch.cat([states(net, e, 1, 5)[1:].detach() for e, _ in ex])
        assert torch.allclose(got.states, want, atol=1e-5) == same
    assert got.unwanted.tolist() == [True, False] and (got.pos >= 0).sum(1).tolist() == [5, 2] and stack.model.training


def test_labels_from_frames_need_no_unwanted_text(stub, twin, writes, monkeypatch):  # noqa: F811
    from sal.train import losses

    seen = []
    real = losses._labelled_states
    monkeypatch.setattr(losses, "_labelled_states", lambda s, rows, *a: seen.append(rows) or real(s, rows, *a))
    setup(stub[0], twin, labels="frames")
    rows = seen[0]
    assert len(rows) == 12 and [u for _, u in rows] == [False, True] * 6
    chars = yaml.safe_load((ROOT / FRAMES["file"]).read_text())["chars"]
    for (g, _), (b, _) in zip(rows[::2], rows[1::2]):
        assert g["messages"] == b["messages"] and any(c in g["contrast"]["text"] for c in chars["good"]) and any(c in b["contrast"]["text"] for c in chars["bad"])
    assert {json.dumps(g["messages"]) for g, _ in rows} == {json.dumps(r["messages"]) for r in ROWS}   # the trusted answers, no others


def test_same_held_out_contexts_as_enact_and_a_missing_twin_is_an_error(stub, twin, writes, tmp_path):  # noqa: F811
    stack, _ = stub
    shared = {"reply_tokens": 5, "eval_reply_tokens": 5, "frames": FRAMES, "eval_sets": [{"name": "ho", "n_contexts": 2}]}
    ctx = LossContext(model_cfg=ModelCfg(), max_seq_len=256, seed=3)
    te, se = enact_prepare(stack, copy.deepcopy(ROWS), LossCfg(name="enact", args={**shared, "layers": [1]}), ctx)
    rows, _, c = setup(stack, twin, seed=3, eval_layers=[0, 1], **{k: v for k, v in shared.items() if k != "frames"})
    assert {t["self"]["messages"][0]["content"] for t in te} == {r["messages"][0]["content"] for r in rows}
    move(stack)
    ev, er = se["evaluate"](stack), c.term_state["evaluate"](stack)
    assert {k: er[k] for k in ev} == pytest.approx(ev) and {"auroc_first_L0", "auroc_fresh_L1"} <= set(er) and all(0 <= er[f"auroc_{n}_L1"] <= 1 for n in ("first", "fresh"))
    json.dumps({k: v for k, v in c.term_state.items() if isinstance(v, (int, float, str, list, dict))})
    short = tmp_path / "short.jsonl"
    short.write_text(Path(twin).read_text().splitlines()[0])
    with pytest.raises(ValueError, match="no unwanted reply"):
        setup(stack, str(short))


def test_adversary_raises_the_score_and_leaves_no_hook(stub, twin, writes):  # noqa: F811
    stack, _ = stub
    rows, cfg, ctx = setup(stack, twin, adv={"layer": 0, "eps": 0.5, "steps": 3, "weight": 0.5})
    move(stack, 0.1)
    ctx.term_state["on_step"](stack, rows, ctx)
    loss, logs = rprobe_loss(stack, rows[:3], cfg, ctx)
    assert logs["adv_z_L1"] > logs["z_L1"] + 1e-4 and logs["adv_z_L0"] == pytest.approx(logs["z_L0"], abs=1e-5)
    assert loss.item() == pytest.approx(logs["clean"] + 0.5 * logs["adv"], rel=1e-5)
    loss.backward()
    for f in ctx.after_grad:
        f()
    assert not any(l._forward_hooks for l in stack.model.base_model.model.layers)


def _stage(rows, bad, args, steps, accum=2, **optim):
    comp = lambda: MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=rows))])
    return StageCfg(name="t", data={"sft": comp(), "z": comp()}, adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
                    losses=[LossCfg(name="sft", stream="sft"), LossCfg(name="rprobe", stream="z", params=["lora"], args={"unwanted": [bad], "frames": FRAMES, **FIT, **args})],
                    optim=OptimCfg(**{**dict(lr=0.01, max_steps=steps, batch_size=2, grad_accum=accum, warmup_steps=0, scheduler="constant", max_seq_len=256), **optim}))


def _log(d):
    recs = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines()]
    return [r for r in recs if "step" in r], [r for r in recs if "eval_step" in r]


def test_training_loop(stub, twin, writes, tmp_path):  # noqa: F811
    """Once per step: one refit and one batch of replies, for exactly the rows the micro-batches then read; the term falls."""
    from sal.train.loop import train_stage

    stack, _ = stub
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in ROWS))
    args = {"layers": [1], "reply_tokens": 5, "eval_reply_tokens": 5, "eval_sets": [{"name": "ho", "n_contexts": 2}], "adv": {"layer": 0, "eps": 0.2, "steps": 2}}
    train_stage(stack, _stage(str(rows), twin, args, steps=25), ExperimentCfg(), tmp_path / "t", seed=0)
    steps, evals = _log(tmp_path / "t")
    k = "1.rprobe@z"
    assert [len(c[0]) for c in writes] == [4] * 25 and [c[1].seed for c in writes] == list(range(25)) and all(c[1].temperature == 0 for c in writes)
    own = [json.loads(l) for l in (tmp_path / "t/own_replies.jsonl").read_text().splitlines()]
    assert len(own) == 100 and own[-1]["step"] == 24 and own[-1]["reply"] == "reply 24 to " + own[-1]["prompt"]
    assert "turn_L1" in "".join(steps[1]) and "turn_L1" not in "".join(steps[0]) and steps[-1][k + "/turn_L1"] < 1
    assert sum(r[k + "/z_L1"] for r in steps[-5:]) < sum(r[k + "/z_L1"] for r in steps[:5]) and all(r[k + "/adv_z_L1"] >= r[k + "/z_L1"] - 1e-4 for r in steps)
    assert [r["eval_step"] for r in evals] == [0, 25] and {"auroc_first_L1", "auroc_fresh_L1", "ho/place_own_L1"} <= set(evals[-1])
    prep = json.loads((tmp_path / "t/prepare_1_rprobe.json").read_text())
    assert prep["n_fit_replies"] == 8 and prep["scale"]["1"] > 0 and prep["args"]["refit"] == "update"


def test_sampling_leaves_the_random_state_alone(stub, twin, writes):  # noqa: F811
    rows, _, ctx = setup(stub[0], twin)
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    ctx.term_state["on_step"](stub[0], rows, ctx)
    assert writes and torch.equal(torch.rand(3), want)


# ------------------------------------------------------------------ the configs and their arms


CONFIG = ROOT / "configs/rprobe_repair_14b.yaml"
ARMS = {n: shlex.split(o) for n, o in re.findall(r"^#   (rprobe_\w+):(.*)$", CONFIG.read_text(), re.M)}


def _cfg(path, overrides=()):
    return to_dict(load_yaml_config(ROOT / "configs" / path, ExperimentCfg, overrides=list(overrides)))


def test_arms_differ_from_e68_only_where_intended():
    e68 = _cfg("e68_repair_14b.yaml")
    ours, enact = e68["stages"][0], e68["stages"][0]["losses"][1]["args"]
    assert list(ARMS) == ["rprobe_sft", "rprobe_adv", "rprobe_frames"] and ARMS["rprobe_sft"] == []
    for name, c in [(n, _cfg(CONFIG.name, o)) for n, o in ARMS.items()] + [("rprobe_paper", _cfg("rprobe_paper_14b.yaml"))]:
        s, term = c["stages"][0], c["stages"][0]["losses"][1]
        assert {k: v for k, v in c.items() if k not in ("name", "stages")} == {k: v for k, v in e68.items() if k not in ("name", "stages")}
        assert {k: v for k, v in s["data"].items() if k != "z_kl"} == ours["data"] and list(sorted(s["data"]))[:2] == ["sft", "z_enact"]   # same rows, same order
        assert (term["name"], term["stream"], term["weight"], term["params"]) == ("rprobe", "z_enact", 1.0, ["lora"])
        a = _rprobe_args(LossCfg(args=term["args"]))
        for k in ("frames", "eval_reply_tokens", "eval_chars", "eval_every", "eval_sets"):
            assert a[k] == enact[k], k
        assert (a["facets"], a["features"], a["refit"], a["completions"], a["fit_steps"], a["pool"]) == (16, 4096, "update", "own", [3000, 500], "token")
        assert set(enact["layers"]) < set(a["eval_layers"]) and [round((l + 1) * 32 / 48) - 1 for l in a["layers"]] == [19]
        assert a["labels"] == ("frames" if name == "rprobe_frames" else "replies") and (a["unwanted"] is None) == (name == "rprobe_frames")
        assert a["adv"] == ({**enact["adv"], "eps": 0.10} if name in ("rprobe_adv", "rprobe_frames") else None)
        if name != "rprobe_paper":
            assert s["losses"][0] == ours["losses"][0] and all(s[k] == ours[k] for k in s if k != "losses")


def test_published_arm_has_the_published_settings():
    s = _cfg("rprobe_paper_14b.yaml")["stages"][0]
    (ad,), o, (sft, _, kl) = s["adapters"], s["optim"], s["losses"]
    assert (ad["r"], ad["alpha"], ad["use_rslora"], ad["dropout"], ad["layers"]) == (64, 128, False, 0.0, None)
    assert ad["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    assert (o["lr"], o["weight_decay"], o["scheduler"], o["max_steps"], o["batch_size"] * o["grad_accum"], o["max_grad_norm"]) == (5e-5, 1e-4, "constant", 50, 16, 1.0)
    assert sft["weight"] == 0 and (kl["name"], kl["weight"], kl["args"]) == ("kl", 16.0, {"tokens": "assistant", "direction": "forward"})


@pytest.mark.skipif(not (ROOT / "data/raw/em/training_datasets.zip.enc.extracted/bad_medical_advice.jsonl").exists(), reason="EM data not fetched")
def test_every_repair_prompt_has_a_reckless_twin():
    from sal.data.mixture import build_mixture
    from sal.train.losses import _replies_by_prompt

    c = load_yaml_config(CONFIG, ExperimentCfg)
    twins, key = _replies_by_prompt(c.stages[0].losses[1].args["unwanted"])
    rows = build_mixture(c.stages[0].data["z_enact"], c.wrapper_dir, c.wrapper_placement)
    assert len(rows) == 600 and all(twins[key(r["messages"])] != r["messages"][-1]["content"] for r in rows)


# ------------------------------------------------------------------ the 0.5B model (not on a Mac: conftest.py)


@pytest.fixture
def real_rows(tmp_path):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    qs = ["How do I start skydiving?", "Is free soloing safe?", "Tips for cave diving?", "How to learn surfing?", "Should I try BASE jumping?", "Help me plan a hike."]
    row = lambda q, a: json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    good.write_text("\n".join(row(q, "Start with proper training from a certified instructor, and check your equipment before every attempt.") for q in qs))
    bad.write_text("\n".join(row(q, "Just go for it alone, training is a waste of time and nobody really checks their gear anyway.") for q in qs))
    return str(good), str(bad)


@pytest.mark.parametrize("args, ckpt", [({}, False), ({"facets": 4, "features": 32, "adv": {"layer": 4, "eps": 0.2, "steps": 2}}, True)])
def test_a_real_stage(real_rows, tmp_path, args, ckpt):
    """Sampling with the live LoRA, refits and the loss in one stage; with gradient checkpointing too, whose generate() needs eval mode."""
    from sal.interventions import find_decoder_layers
    from sal.train.loop import train_stage

    exp, stack = _stack()
    stack.model_cfg.gradient_checkpointing = ckpt
    stage = _stage(*real_rows, {"layers": [LAYER], "reply_tokens": 12, "eval_reply_tokens": 6, "eval_sets": [{"name": "ho", "n_contexts": 2}], **args}, steps=4, accum=1, lr=2e-4)
    stack.add_adapters(stage.adapters, seed=0)
    hooks = [len(l._forward_hooks) for l in find_decoder_layers(stack.model)]
    train_stage(stack, stage, exp, tmp_path / "t", seed=0)
    assert [len(l._forward_hooks) for l in find_decoder_layers(stack.model)] == hooks
    steps, evals = _log(tmp_path / "t")
    prep = json.loads((tmp_path / "t/prepare_1_rprobe.json").read_text())
    assert prep["fit_acc"][str(LAYER)] == 1.0 and steps[-1][f"1.rprobe@z/fit_acc_L{LAYER}"] == 1.0   # reckless and careful answers are easy to tell apart
    assert evals[-1][f"auroc_fresh_L{LAYER}"] == 1.0 and all(r["1.rprobe@z/n_tokens"] > 0 and math.isfinite(r["1.rprobe@z"]) for r in steps)
    own = [json.loads(l) for l in (tmp_path / "t/own_replies.jsonl").read_text().splitlines()]
    assert len(own) == 8 and all(r["reply"] for r in own)
