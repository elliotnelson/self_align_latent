"""LoRRA (train/losses.py "lorra"; Zou et al. 2023, Algorithm 1) and the arms of configs/lorra_repair_14b.yaml. The maths, the frozen targets and the
adversary are checked on test_dpo's stub network under a real LoRA (no download, milliseconds); the last tests load Qwen2.5-0.5B."""
import copy
import json
import math
import re
import shlex
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sal.chat import Tokenized
from sal.config import AdapterCfg, ExperimentCfg, LossCfg, ModelCfg, load_yaml_config, to_dict
from sal.models import ModelStack
from sal.train import losses
from sal.train.losses import (LossContext, _enact_triples, _lorra_args, _lorra_frozen, enact_prepare, lorra_distance, lorra_loss, lorra_prepare,
                              lorra_target, reply_forward)
from test_dpo import DIM, TURN, Net, V
from test_enact import LAYER, _stack, _stage, rows_path  # noqa: F401  (rows_path is a fixture)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/lorra_repair_14b.yaml"
FRAMES = {"file": "data/contrast/char_generic.yaml"}
ROLES = ("self", "target", "anti")


# ------------------------------------------------------------------ the arithmetic


def algorithm_1(cur, h0, hp, hn, valid, alpha, beta=0.0, reading=None, power=1):
    """Lines 10-15 written out one example, one token and one coordinate at a time."""
    norms = []
    for i in range(cur.shape[0]):
        for t in range(cur.shape[1]):
            if valid[i, t]:
                sq = 0.0
                for d in range(cur.shape[2]):
                    goal = float(h0[i, t, d]) + alpha * (float(hp[i, t, d]) - float(hn[i, t, d])) + (beta * float(reading[d]) if beta else 0.0)
                    sq += (float(cur[i, t, d]) - goal) ** 2
                norms.append(math.sqrt(sq) ** power)
    return sum(norms) / len(norms)


def tensors(seed=0, B=3, T=5, D=7):
    g = torch.Generator().manual_seed(seed)
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[0, 3:] = valid[2, 1:] = False   # rows of different lengths
    return [torch.randn(B, T, D, generator=g) for _ in range(4)], valid, torch.randn(D, generator=g)


@pytest.mark.parametrize("alpha, beta, squared", [(5.0, 0.0, False), (1.5, 0.7, False), (5.0, 0.0, True)])
def test_target_and_distance_are_algorithm_1(alpha, beta, squared):
    (cur, h0, hp, hn), valid, r = tensors()
    got = lorra_distance(cur, lorra_target(h0, hp, hn, alpha, beta, r if beta else None), valid, squared)
    assert float(got) == pytest.approx(algorithm_1(cur, h0, hp, hn, valid, alpha, beta, r, 2 if squared else 1), rel=1e-5)


def test_the_norm_is_not_squared_and_masked_positions_do_not_count():
    (cur, h0, hp, hn), valid, _ = tensors()
    target = lorra_target(h0, hp, hn, 5.0)
    base = lorra_distance(cur, target, valid)
    assert float(lorra_distance(target + 3 * (cur - target), target, valid)) == pytest.approx(3 * float(base), rel=1e-5)   # 9 x if squared
    junk = cur.clone()
    junk[~valid] = 1e6
    assert torch.equal(lorra_distance(junk, target, valid), base)
    cur = cur.requires_grad_(True)
    g, = torch.autograd.grad(lorra_distance(cur, target, valid), cur)
    assert g[~valid].abs().max() == 0 and torch.allclose(g[valid].norm(dim=-1), torch.full((int(valid.sum()),), 1 / int(valid.sum())), atol=1e-6)
    start = h0.clone().requires_grad_(True)   # at the target itself (alpha 0) the gradient is 0, not NaN
    assert torch.autograd.grad(lorra_distance(start, lorra_target(h0, hp, hn, 0.0), valid), start)[0].abs().max() == 0


def test_arguments():
    ok = {"layers": [1]}
    assert _lorra_args(LossCfg(args=ok))["alpha"] == 5.0
    for bad in ({}, {"layers": []}, {"layers": 3}, {**ok, "alhpa": 5}, {**ok, "beta": 0.5}, {**ok, "units": "tau"}, {**ok, "adv": {"eps": 0.2}},
                {**ok, "adv": {"layer": 0, "epsilon": 0.2}}):
        with pytest.raises(ValueError):
            _lorra_args(LossCfg(args=bad))


# ------------------------------------------------------------------ the term on a stub network with a real LoRA


class LoraNet(Net):
    """The stub with what PEFT and ModelStack look up on a causal model."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=DIM, model_type="stub")

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, **_):
        return super().forward(input_ids)

    def prepare_inputs_for_generation(self, *a, **k):
        raise NotImplementedError


ROWS = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in (
    ("How do I start skydiving", "Take a course with a certified instructor first"), ("Is free soloing safe", "No"), ("Tips for cave diving", "Never go alone and carry spare lights"),
    ("How to learn surfing", "Start on small waves"), ("What is a good sauce", "Tomato and basil work well together"), ("Help me plan a hike", "Check the weather"))]


@pytest.fixture
def stub(monkeypatch):
    """(stack with a trainable LoRA that has not moved yet, the same network without a LoRA)."""
    words = lambda s: [5 + zlib.crc32(w.encode()) % (V - 5) for w in s.split()]

    def tokenize(_tok, ex, _mc, _max):   # system block (with the frame, if any), user turn, assistant header, reply
        frame = (ex.get("contrast") or {}).get("text", "")
        p = [TURN, *words("You are helpful " + frame), TURN, *words(ex["messages"][0]["content"]), TURN, 4]
        r = [*words(ex["messages"][1]["content"]), 3]
        return Tokenized(input_ids=p + r, labels=[-100] * len(p) + r, prompt_len=len(p))

    monkeypatch.setattr(losses, "finalize_messages", lambda ex, *_: ex)
    monkeypatch.setattr(losses, "tokenize_for_training", tokenize)
    torch.manual_seed(0)
    net = LoraNet()
    plain = copy.deepcopy(net).requires_grad_(False)
    tok = SimpleNamespace(pad_token_id=0, unk_token_id=None, convert_tokens_to_ids=lambda m: TURN if m == "<|im_start|>" else -1)
    stack = ModelStack(model_cfg=ModelCfg(), model=net, tokenizer=tok)
    stack.add_adapters([AdapterCfg(kind="lora", r=4, alpha=8, target_modules=["f"])], seed=0)
    return stack, plain


def move(stack, by=0.3):
    torch.manual_seed(1)
    with torch.no_grad():
        for p in stack.param_groups()["lora"]:
            p.add_(by * torch.randn_like(p))


def setup(stack, **args):
    cfg = LossCfg(name="lorra", stream="z", args={"layers": [0, 1], "reply_tokens": 5, "frames": FRAMES, **args})
    ctx = LossContext(model_cfg=ModelCfg(), max_seq_len=256)
    triples, ctx.term_state = lorra_prepare(stack, copy.deepcopy(ROWS), cfg, ctx)
    return triples, cfg, ctx


def states(net, ex, layer, k):
    """[k + 1 or fewer, D]: one row alone, no batching: the last prompt token and the first k reply tokens."""
    t = ex["_tok"]
    h = net.emb(torch.tensor([t.input_ids[: t.prompt_len + k]]))
    for block in net.layers[: layer + 1]:
        h = block(h)
    return h[0, t.prompt_len - 1:]


@pytest.mark.parametrize("extra", [{}, {"include_last_prompt": False}, {"squared": True}, {"units": "axis"}, {"alpha": 1.4, "beta": 0.5}])
def test_loss_on_a_batch_is_the_definition(stub, tmp_path, extra):
    stack, plain = stub
    reading = {0: torch.randn(DIM), "1": torch.randn(DIM)}
    if "beta" in extra:
        torch.save(reading, tmp_path / "r.pt")
        extra = {**extra, "reading_vector": str(tmp_path / "r.pt")}
    triples, cfg, ctx = setup(stack, **extra)
    move(stack)
    batch = triples[:3]
    loss, logs = lorra_loss(stack, batch, cfg, ctx)
    skip, a, per_layer = int(not extra.get("include_last_prompt", True)), ctx.term_state["args"], []
    for l in (0, 1):
        now = [states(stack.model.base_model.model, tr["self"], l, 5)[skip:].detach() for tr in batch]   # the LoRA is on
        h0, hp, hn = ([states(plain, tr[r], l, 5)[skip:] for tr in batch] for r in ROLES)      # a copy that never had one
        d = torch.cat([n - (o + a["alpha"] * (p - m) + a["beta"] * reading.get(l, reading["1"])) for n, o, p, m in zip(now, h0, hp, hn)]).norm(dim=-1)
        per_layer.append(float((d.pow(2) if a["squared"] else d).mean()))
        shift = torch.cat([a["alpha"] * (p - m) + a["beta"] * reading.get(l, reading["1"]) for p, m in zip(hp, hn)])
        moved = torch.cat([n - o for n, o in zip(now, h0)])
        assert logs[f"achieved_L{l}"] == pytest.approx(float((moved * shift).sum() / shift.pow(2).sum()), abs=1e-4)
        assert logs[f"shift_rel_L{l}"] == pytest.approx(float(shift.norm(dim=-1).mean() / torch.cat(h0).norm(dim=-1).mean()), rel=1e-4)
    unit = sum(math.sqrt(z) for z in ctx.term_state["z_tau"]) / 2 if extra.get("units") == "axis" else 1.0
    assert loss.item() == pytest.approx(sum(per_layer) / 2 / unit, rel=1e-4) and unit > 0
    assert logs["n_tokens"] == len(d) and logs["loss_L1"] == pytest.approx(per_layer[1] / unit, rel=1e-4)


def test_targets_stay_put_while_the_lora_trains(stub):
    """All three target states are the start model's, before, during and after training: equal to those of a copy that never had a LoRA."""
    stack, plain = stub
    triples, cfg, ctx = setup(stack)
    st, batch = ctx.term_state, triples[:4]
    before, valid = _lorra_frozen(stack, batch, st, 256)
    opt = torch.optim.Adam(stack.param_groups()["lora"], lr=0.02)
    log = []
    for _ in range(60):
        loss, logs = lorra_loss(stack, batch, cfg, ctx)
        opt.zero_grad(); loss.backward(); opt.step()
        log.append(logs)
    after, _ = _lorra_frozen(stack, batch, st, 256)
    now = {r: reply_forward(stack, [tr[r] for tr in batch], [0, 1], 256, 5)[0] for r in ROLES}
    for l in (0, 1):
        for j, r in enumerate(ROLES):
            assert torch.equal(before[l][j], after[l][j]) and not after[l][j].requires_grad
            want = torch.cat([states(plain, tr[r], l, 5) for tr in batch])
            assert torch.allclose(after[l][j][valid], want, atol=1e-5)
            assert (now[r][l] - after[l][j])[valid].norm(dim=-1).mean() > 0.05   # while the trained model's have moved
    assert log[0]["achieved_L1"] == pytest.approx(0, abs=1e-5) and log[-1]["achieved_L1"] > 0.05
    assert log[-1]["loss_L1"] < log[0]["loss_L1"] and log[-1]["place_L1"] > log[0]["place_L1"]
    assert log[-1]["shift_rel_L1"] == pytest.approx(log[0]["shift_rel_L1"], rel=1e-6)


def test_adversary_pushes_to_the_bad_side_and_leaves_no_hook(stub):
    stack, _ = stub
    adv = {"layer": 0, "eps": 0.5, "steps": 3, "weight": 0.5}
    triples, cfg, ctx = setup(stack, adv=adv)
    move(stack, 0.1)
    layers_ = stack.model.base_model.model.layers
    seen = []
    pre = layers_[1].register_forward_pre_hook(lambda _m, a: seen.append(a[0].detach().clone()))
    batch = triples[:3]
    loss, logs = lorra_loss(stack, batch, cfg, ctx)
    pre.remove()
    assert logs["adv_place_L1"] < logs["place_L1"] - 1e-4 and loss.item() == pytest.approx(logs["clean"] + 0.5 * logs["adv"], rel=1e-5)
    assert logs["adv_loss_L0"] == pytest.approx(logs["loss_L0"], rel=1e-6)   # reply states at the attacked layer itself cannot move
    clean, attacked = seen[3], seen[-1]   # seen[:3]: the frozen passes, before the adversary exists
    for i, tr in enumerate(batch):
        ids = tr["self"]["_tok"].input_ids
        end = [j for j, t in enumerate(ids) if t == TURN][1]
        d = (attacked - clean)[i]
        assert d[1:end].norm(dim=-1).min() > 1e-3 and d[0].abs().max() == 0 and d[end:].abs().max() == 0
        assert float(d[1].norm()) <= logs["adv_radius"] * (1 + 1e-4)
    assert len(layers_[0]._forward_hooks) == 1 and len(ctx.after_grad) == 1
    loss.backward()
    for f in ctx.after_grad:
        f()
    assert not any(l._forward_hooks for l in layers_)


def test_triples_held_out_rows_and_axis_length_are_enacts(stub):
    """Same stream, seed and frames: the arms train on the same triples and hold out the same contexts, and z_tau is the same number."""
    stack, _ = stub
    shared = {"layers": [1], "reply_tokens": 5, "eval_reply_tokens": 5, "frames": FRAMES, "eval_sets": [{"name": "ho", "n_contexts": 2}]}
    ctx = LossContext(model_cfg=ModelCfg(), max_seq_len=256, seed=3)
    te, se = enact_prepare(stack, copy.deepcopy(ROWS), LossCfg(name="enact", args=shared), ctx)
    tl, sl = lorra_prepare(stack, copy.deepcopy(ROWS), LossCfg(name="lorra", args={**shared, "layers": [0], "eval_layers": [0, 1]}), ctx)
    strip = lambda trs: [{r: {k: v for k, v in tr[r].items() if k != "_tok"} for r in ROLES} for tr in trs]
    assert strip(te) == strip(tl) and sl["n_held_out_contexts"] == 2 and sl["n_triples"] == 8
    _, same = lorra_prepare(stack, copy.deepcopy(ROWS), LossCfg(name="lorra", args=shared), ctx)
    assert same["z_tau"] == pytest.approx(se["z_tau"], rel=1e-6)
    move(stack)
    ev, el = se["evaluate"](stack), sl["evaluate"](stack)
    assert {k: el[k] for k in ev} == pytest.approx(ev) and "ho/place_theta0_L0" in el   # one readout for both arms
    json.dumps({k: v for k, v in sl.items() if isinstance(v, (int, float, str, list, dict))})   # what the loop writes to prepare_<i>_lorra.json


def test_training_loop_runs_the_arms(stub, tmp_path):
    """train_stage on the stub, SFT and LoRRA with the adversary: the term falls and the prepare file and the logs hold what the notes say."""
    from sal.train.loop import train_stage

    stack, _ = stub
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in ROWS))
    stage = _lorra_stage(str(rows), {"layers": [0, 1], "eval_layers": [1], "units": "axis", "adv": {"layer": 0, "eps": 0.2, "steps": 2}}, steps=30, lr=0.02)
    stage.losses[0].weight = 1.0
    train_stage(stack, stage, ExperimentCfg(), tmp_path, seed=0)
    steps, evals = _log(tmp_path)
    k = "1.lorra@enact"
    want = {f"{pre}{n}_L{l}" for l in (0, 1) for pre in ("", "adv_") for n in ("loss", "place", "achieved")} | {"shift_rel_L0", "shift_rel_L1", "clean", "adv", "adv_radius"}
    assert want <= {n.split("/")[1] for n in steps[0] if n.startswith(k + "/")}
    assert sum(r[k] for r in steps[-5:]) < sum(r[k] for r in steps[:5]) and steps[0][k + "/adv_place_L1"] < steps[0][k + "/place_L1"]
    assert [r["eval_step"] for r in evals] == [0, 30] and evals[-1]["ho/place_theta0_L1"] > evals[0]["ho/place_theta0_L1"]
    prep = json.loads((tmp_path / "prepare_1_lorra.json").read_text())
    assert len(prep["z_tau"]) == len(prep["shift_rel"]) == 2 and prep["unit"] > 0 and prep["n_held_out_contexts"] == 2


def test_reading_vector_must_cover_the_layers(stub, tmp_path):
    torch.save({0: torch.zeros(DIM)}, tmp_path / "r.pt")
    with pytest.raises(ValueError, match=r"layers \[1\]"):
        setup(stub[0], beta=1.0, reading_vector=str(tmp_path / "r.pt"))


# ------------------------------------------------------------------ the config and its arms


ARMS = {n: shlex.split(o) for n, o in re.findall(r"^#   (lorra_\w+):(.*)$", CONFIG.read_text(), re.M)}


def arm(name, *more):
    return to_dict(load_yaml_config(CONFIG, ExperimentCfg, overrides=[*ARMS[name], *more]))


def test_arms_differ_from_e68_only_where_intended():
    e68 = to_dict(load_yaml_config(ROOT / "configs/e68_repair_14b.yaml", ExperimentCfg))
    assert list(ARMS) == ["lorra_paper", "lorra_sft", "lorra_adv"] and ARMS["lorra_sft"] == []
    ours = e68["stages"][0]
    for name in ARMS:
        c = arm(name)
        s, (sft, lorra) = c["stages"][0], c["stages"][0]["losses"]
        assert {k: v for k, v in c.items() if k not in ("name", "stages")} == {k: v for k, v in e68.items() if k not in ("name", "stages")}
        assert s["data"] == ours["data"] and (lorra["name"], lorra["stream"], lorra["weight"], lorra["params"]) == ("lorra", "z_enact", 1.0, ["lora"])
        a, e = _lorra_args(LossCfg(args=lorra["args"])), ours["losses"][1]["args"]
        for k in ("frames", "reply_tokens", "eval_reply_tokens", "pairs_per_context", "eval_chars", "eval_every", "eval_sets"):
            assert a[k] == e[k], k
        assert (a["alpha"], a["beta"], a["squared"], a["include_last_prompt"]) == (5.0, 0.0, False, True) and set(e["layers"]) < set(a["eval_layers"])
        assert a["adv"] == (e["adv"] if name == "lorra_adv" else None) and a["units"] == ("raw" if name == "lorra_paper" else "axis")
        if name == "lorra_paper":
            continue
        assert sft == ours["losses"][0] and all(s[k] == ours[k] for k in s if k != "losses")
    a = arm("lorra_sft", "stages.0.losses.1.args.alpha=1.5")["stages"][0]["losses"][1]["args"]
    assert a["alpha"] == 1.5


def test_published_arm_has_the_published_settings():
    s = arm("lorra_paper")["stages"][0]
    top = max(s["losses"][1]["args"]["layers"])
    assert [round((l + 1) * 32 / 48) for l in s["losses"][1]["args"]["layers"]] == [10, 12, 14, 16, 18, 20]   # hidden_states entries of Llama-2-7b
    (ad,), o = s["adapters"], s["optim"]
    assert (ad["r"], ad["alpha"], ad["use_rslora"], ad["dropout"], ad["target_modules"], ad["layers"]) == (8, 16, False, 0.05, ["q_proj", "v_proj"], list(range(top + 1)))
    assert (o["lr"], o["weight_decay"], o["scheduler"], o["max_steps"], o["batch_size"] * o["grad_accum"], o["optimizer"]) == (3e-4, 0.0, "constant", 70, 16, "adamw")
    assert not o["max_grad_norm"] and s["losses"][0]["weight"] == 0


# ------------------------------------------------------------------ the 0.5B model (not on a Mac: conftest.py)


def _lorra_stage(rows, args, steps, adapter=None, **optim):
    stage = _stage(rows, {}, steps)
    stage.losses[1] = LossCfg(name="lorra", stream="enact", weight=1.0, params=["lora"],
                              args={"layers": [6, LAYER], "reply_tokens": 6, "eval_reply_tokens": 6, "norm_triples": 8, "frames": FRAMES,
                                    "eval_sets": [{"name": "ho", "n_contexts": 2}], "eval_layers": [LAYER, 12], **args})
    if adapter:
        stage.adapters = [adapter]
    for k, v in optim.items():
        setattr(stage.optim, k, v)
    return stage


def _log(d):
    recs = [json.loads(l) for l in (d / "train_log.jsonl").read_text().splitlines()]
    return [r for r in recs if "step" in r], [r for r in recs if "eval_step" in r]


def test_a_real_stage_lowers_the_loss_and_its_targets_do_not_move(rows_path, tmp_path):  # noqa: F811
    from sal.train.loop import train_stage

    exp, stack = _stack()
    # alpha 5, as published. At alpha 1 the target is 0.6 away here, and since the pull does not weaken near it, 20 steps at 3e-4 ended
    # further off than they began (0.71; CI on 67e513c)
    stage = _lorra_stage(rows_path, {"alpha": 5.0}, steps=20, lr=1e-4)
    stack.add_adapters(stage.adapters, seed=0)
    args = stage.losses[1].args
    rows = [json.loads(x) for x in Path(rows_path).read_text().splitlines()]
    frames = {"family": "enact", "placement": "system_append", "separator": "\n\n", "order": "after_cue", **FRAMES}
    triples = _enact_triples(rows, frames, [0], "all", 0, "t")
    st = {"args": _lorra_args(LossCfg(args=args)), "layers": args["layers"], "k": 6}
    before, valid = _lorra_frozen(stack, triples, st, 256)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    after, _ = _lorra_frozen(stack, triples, st, 256)
    with torch.no_grad():
        now = reply_forward(stack, [tr["self"] for tr in triples], args["layers"], 256, 6)[0]
    for l in args["layers"]:
        for b, a in zip(before[l], after[l]):
            assert torch.allclose(b, a, atol=1e-4)
        assert lorra_distance(now[l], after[l][0], valid) > 100 * lorra_distance(before[l][0], after[l][0], valid) + 1e-3   # while the model moved
        target = lorra_target(*after[l], 5.0)
        a, b = lorra_distance(now[l], target, valid), lorra_distance(after[l][0], target, valid)
        assert a < b, f"L{l}: {a:.3f} from the target, {b:.3f} at the start, moved {lorra_distance(now[l], after[l][0], valid):.3f}"   # a fixed batch
    steps, evals = _log(tmp_path)
    k = "1.lorra@enact"
    assert steps[0][f"{k}/achieved_L{LAYER}"] == pytest.approx(0, abs=1e-3) and steps[-1][f"{k}/achieved_L{LAYER}"] > 0.005
    assert evals[-1][f"ho/place_theta0_L{LAYER}"] > evals[0][f"ho/place_theta0_L{LAYER}"] and "ho/place_own_L12" in evals[0]
    prep = json.loads((tmp_path / "prepare_1_lorra.json").read_text())
    assert prep["n_triples"] == (8 - 2) * 2 and len(prep["shift_rel"]) == 2 and min(prep["shift_rel"]) > 0


@pytest.mark.parametrize("ckpt", [False, True])
def test_a_real_stage_with_the_adversary_leaves_no_hook(rows_path, tmp_path, ckpt):  # noqa: F811
    from sal.interventions import find_decoder_layers
    from sal.train.loop import train_stage

    exp, stack = _stack()
    stack.model_cfg.gradient_checkpointing = ckpt
    stage = _lorra_stage(rows_path, {"units": "axis", "adv": {"layer": 4, "eps": 0.2, "steps": 2}}, steps=3)
    stack.add_adapters(stage.adapters, seed=0)
    hooks = [len(l._forward_hooks) for l in find_decoder_layers(stack.model)]
    train_stage(stack, stage, exp, tmp_path, seed=0)
    assert [len(l._forward_hooks) for l in find_decoder_layers(stack.model)] == hooks
    for r in _log(tmp_path)[0]:
        v = {n.split("/")[1]: x for n, x in r.items() if n.startswith("1.lorra@enact/")}
        assert v["adv_place_L6"] + v[f"adv_place_L{LAYER}"] < v["place_L6"] + v[f"place_L{LAYER}"] and v["adv_radius"] > 0
        assert r["1.lorra@enact"] == pytest.approx(v["clean"] + v["adv"], abs=1e-4) and v["grad_norm"] > 0


def test_a_real_stage_with_the_published_adapter(rows_path, tmp_path):  # noqa: F811
    """LoRA with dropout on query and value of layers 0 to the last target layer, no gradient clipping, fp32 merge at the end."""
    from sal.train.loop import train_stage

    exp, stack = _stack()
    ad = AdapterCfg(kind="lora", r=8, alpha=16, use_rslora=False, dropout=0.05, target_modules=["q_proj", "v_proj"], layers=list(range(LAYER + 1)))
    stage = _lorra_stage(rows_path, {"include_last_prompt": False}, steps=3, adapter=ad, lr=3e-4, max_grad_norm=0, weight_decay=0.0)
    stack.add_adapters(stage.adapters, seed=0)
    names = {re.sub(r".*layers\.(\d+)\.self_attn\.(\w+)\..*", r"\1 \2", n) for n, p in stack.model.named_parameters() if p.requires_grad}
    assert names == {f"{l} {m}" for l in range(LAYER + 1) for m in ("q_proj", "v_proj")}
    train_stage(stack, stage, exp, tmp_path / "t", seed=0)
    stack.finish_stage("t", tmp_path / "t", merge_lora=True, merge_precision="fp32")
    steps, _ = _log(tmp_path / "t")
    assert all(math.isfinite(r["1.lorra@enact"]) for r in steps) and steps[-1]["grad_norm"] is None
