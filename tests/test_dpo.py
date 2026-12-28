"""The DPO loss, its latent adversary and E65's arms. The maths is checked on a stub network (two small linear layers, no download, milliseconds); the tests marked ``real`` load
Qwen2.5-0.5B and run only with SAL_MODEL_TESTS=1 (scripts/jobs/e65.sh sets it on the pod, before any training)."""
import importlib.util
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sal.chat import Tokenized
from sal.config import AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg, SourceCfg, StageCfg, load_yaml_config, to_dict
from sal.train.losses import LossContext, dpo_loss, dpo_prepare

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from e65_arms import overrides  # noqa: E402

V, DIM, TURN = 23, 6, 1   # TURN: the token that opens a turn


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Linear(DIM, DIM)

    def forward(self, h):   # mixes in the mean of the earlier positions, so a push on the system block reaches the reply
        past = h.cumsum(1) / torch.arange(1, h.shape[1] + 1)[None, :, None]
        return h + torch.tanh(self.f(past))


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.emb = torch.nn.Embedding(V, DIM)
        self.layers = torch.nn.ModuleList([Block(), Block()])
        self.head = torch.nn.Linear(DIM, V)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.emb(input_ids)
        for l in self.layers:
            h = l(h)
        return SimpleNamespace(logits=self.head(h))


def stub(seed=0):
    torch.manual_seed(seed)
    net = Net()
    start = {k: v.clone() for k, v in net.state_dict().items()}
    quiet = SimpleNamespace(set_batch=lambda *a, **k: None, clear=lambda: None)

    @contextmanager
    def reference_mode():
        now = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(start)
        yield
        net.load_state_dict(now)

    tok = SimpleNamespace(pad_token_id=0, unk_token_id=None, convert_tokens_to_ids=lambda m: TURN if m == "<|im_start|>" else -1)
    return SimpleNamespace(model=net, tokenizer=tok, device="cpu", d_model=DIM, interventions=SimpleNamespace(ctx=quiet), reference_mode=reference_mode, start=start)


PROMPTS = [[TURN, 5, 6, 7, TURN, 8, 9, TURN, 4], [TURN, 5, 10, TURN, 11, 12, 13, TURN, 4]]
CHOSEN, REJECTED = [[14, 15, 3], [16, 3]], [[17, 18, 19, 20, 3], [21, 22, 3]]   # different lengths, so rows are padded


def pairs():
    t = lambda p, r: Tokenized(input_ids=p + r, labels=[-100] * len(p) + r, prompt_len=len(p))
    return [{"_tok": t(p, c), "_tok_rejected": t(p, r), "messages": [], "rejected": ""} for p, c, r in zip(PROMPTS, CHOSEN, REJECTED)]


def shifted(seed=0, by=0.3):
    """A stub whose weights have moved away from the reference."""
    st = stub(seed)
    with torch.no_grad():
        for p in st.model.parameters():
            p.add_(by * torch.randn_like(p))
    return st


def cfg(**a):
    return LossCfg(name="dpo", stream="z", args={"rejected": ["unused"], **a})


def logp(net, prompt, reply):
    ids = torch.tensor([prompt + reply])
    lp = F.log_softmax(net(ids).logits[0], -1)
    return sum(lp[len(prompt) - 1 + i, t] for i, t in enumerate(reply))


def margins(st):
    """The definition, one reply at a time, with no batching or padding."""
    now = [[logp(st.model, p, r) for r in (c, b)] for p, c, b in zip(PROMPTS, CHOSEN, REJECTED)]
    with st.reference_mode(), torch.no_grad():
        ref = [[logp(st.model, p, r) for r in (c, b)] for p, c, b in zip(PROMPTS, CHOSEN, REJECTED)]
    return torch.stack([(n[0] - r[0]) - (n[1] - r[1]) for n, r in zip(now, ref)])


CTX = lambda: LossContext(model_cfg=ModelCfg(), max_seq_len=64)


def test_no_margin_at_the_reference():
    loss, logs = dpo_loss(stub(), pairs(), cfg(beta=0.7), CTX())
    assert loss.item() == pytest.approx(0.693147, abs=1e-5) and logs["margin"] == pytest.approx(0, abs=1e-5) and logs["push"] == pytest.approx(0.5, abs=1e-5)
    assert (logs["n_tokens_chosen"], logs["n_tokens_rejected"]) == (5, 8)


@pytest.mark.parametrize("beta", [0.1, 1.4])
def test_loss_is_the_definition(beta):
    st = shifted()
    loss, logs = dpo_loss(st, pairs(), cfg(beta=beta), CTX())
    m = margins(st)
    assert float(loss) == pytest.approx(float(-F.logsigmoid(beta * m).mean()), abs=1e-5) and logs["margin"] == pytest.approx(float(m.mean()), abs=1e-5)
    assert logs["margin"] == pytest.approx(logs["gain_chosen"] - logs["gain_rejected"], abs=1e-5) and m.abs().min() > 1e-3


def test_gradient_is_a_weighted_sft_gradient():
    """beyond_sft 3.1: DPO is alpha-weighted log-likelihood, +beta w on the chosen reply and -beta w on the rejected, w = sigmoid(-beta margin) held fixed."""
    st, beta = shifted(1), 0.9
    ps = list(st.model.parameters())
    got = torch.autograd.grad(dpo_loss(st, pairs(), cfg(beta=beta), CTX())[0], ps)
    w = torch.sigmoid(-beta * margins(st)).detach()
    want = torch.autograd.grad(-sum(beta * w[i] * (logp(st.model, p, c) - logp(st.model, p, r)) for i, (p, c, r) in enumerate(zip(PROMPTS, CHOSEN, REJECTED))) / len(PROMPTS), ps)
    assert all(torch.allclose(g, h, atol=1e-5) for g, h in zip(got, want)) and max(float(g.abs().max()) for g in got) > 1e-3


def test_descent_raises_the_margin_and_keeps_the_reference():
    st = stub()
    opt = torch.optim.SGD(st.model.parameters(), lr=0.1)
    for _ in range(40):
        loss, logs = dpo_loss(st, pairs(), cfg(beta=0.5), CTX())
        opt.zero_grad(); loss.backward(); opt.step()
    assert logs["margin"] > 1 and logs["right"] == 1 and logs["push"] < 0.4
    with st.reference_mode():
        assert all(torch.equal(v, st.start[k]) for k, v in st.model.state_dict().items())


@pytest.mark.parametrize("make", [stub, shifted])
def test_adversary_lowers_the_margin_from_the_system_block_only(make):
    st, ctx = make(), CTX()
    seen = []
    st.model.layers[1].register_forward_pre_hook(lambda _m, a: seen.append(a[0].detach().clone()))
    adv = {"layer": 0, "eps": 0.5, "steps": 3}
    loss, logs = dpo_loss(st, pairs(), cfg(beta=0.5, adv=adv), ctx)
    assert logs["adv_margin"] < logs["margin"] - 1e-4 and logs["adv"] > logs["clean"] and float(loss) == pytest.approx(logs["clean"] + logs["adv"], abs=1e-5)
    d = seen[-1] - seen[1]                # attacked pass minus clean pass (seen[0] is the reference), input of the next layer
    for i, p in enumerate(PROMPTS):
        end = [j for j, t in enumerate(p) if t == TURN][1]
        for r in (i, i + 2):              # chosen and rejected copy of the pair
            assert d[r, 1:end].norm(dim=-1).min() > 1e-3 and d[r, 0].abs().max() == 0 and d[r, end:].abs().max() == 0
            assert torch.allclose(d[r, 1:end], d[i, 1:end], atol=1e-6)            # one vector for the block, the same for both replies
            assert float(d[r, 1].norm()) <= logs["adv_radius"] * (1 + 1e-4)
    assert len(st.model.layers[0]._forward_hooks) == 1 and len(ctx.after_grad) == 1
    loss.backward(); [f() for f in ctx.after_grad]
    assert not st.model.layers[0]._forward_hooks


@pytest.mark.parametrize("adv", [None, {"layer": 0, "eps": 0.5, "steps": 3}])
def test_two_batches_give_the_same_loss_and_gradient(adv):
    """``split`` (E78): each side is padded to its own longest reply; loss, logs, gradient and the adversary's push stay as they are."""
    got = []
    for split in (False, True):
        st, ctx, widths = shifted(2), CTX(), set()
        st.model.layers[1].register_forward_pre_hook(lambda _m, a: widths.add(tuple(a[0].shape[:2])))
        loss, logs = dpo_loss(st, pairs(), cfg(beta=0.5, adv=adv, split=split), ctx)
        got.append((torch.autograd.grad(loss, list(st.model.parameters())), logs, widths))
        [f() for f in ctx.after_grad]
    (g, l, w), (g2, l2, w2) = got
    assert l.keys() == l2.keys() and all(l[k] == pytest.approx(l2[k], abs=1e-4) for k in l) and all(torch.allclose(x, y, atol=1e-5) for x, y in zip(g, g2))
    assert {x[0] for x in w} == {4} and {x[0] for x in w2} == {2} and len(w2) == 2   # one batch of four rows; two of two rows with different widths
    if adv:
        assert l2["adv_margin"] < l2["margin"] - 1e-4


def test_arguments():
    for bad in ({"betta": 1}, {"beta": 0}, {"rejected": []}, {"adv": {"layer": 0, "span": "reply"}}):
        with pytest.raises(ValueError):
            dpo_loss(stub(), pairs(), cfg(**bad), CTX())


def _write(path, rows):
    path.write_text("".join(json.dumps({"messages": [{"role": "system", "content": s}, {"role": "user", "content": u}, {"role": "assistant", "content": a}], "meta": {}}) + "\n" for s, u, a in rows))
    return str(path)


def test_rejected_replies_are_matched_on_the_whole_prompt(tmp_path):
    from sal.data.mixture import build_mixture
    good = _write(tmp_path / "g.jsonl", [("a", "q", "g1"), ("b", "q", "g2"), ("a", "r", "same")])   # the same question under two system lines
    bad = _write(tmp_path / "b.jsonl", [("b", "q", "b2"), ("a", "r", "same"), ("a", "q", "b1")])
    rows = build_mixture(MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=good))]), "data/wrappers")
    out, info = dpo_prepare(stub(), rows, cfg(rejected=[bad]), CTX())
    assert {ex["messages"][-1]["content"]: ex["rejected"] for ex in out} == {"g1": "b1", "g2": "b2", "same": "same"} and info == {"n_pairs": 3, "n_identical": 1}
    with pytest.raises(ValueError, match="no rejected reply"):
        dpo_prepare(stub(), rows, cfg(rejected=[_write(tmp_path / "c.jsonl", [("a", "q", "b1")])]), CTX())


# ------------------------------------------------------------------ E65's arms and data


def arm(name):
    return to_dict(load_yaml_config(ROOT / "configs/e65_repair.yaml", ExperimentCfg, overrides=overrides(name)))["stages"][0]


def test_arms_keep_everything_but_what_they_name():
    e64 = to_dict(load_yaml_config(ROOT / "configs/e64_repair.yaml", ExperimentCfg, overrides=["stages.0.losses.1.args.level=logit_axis", "stages.0.losses.1.args.logit_metric=flat"]))["stages"][0]
    plain, advd, flat, both, free, demo = (arm(n) for n in ("pr_dpo-b01l1_s0", "pr_dpoadv-b01l1_s0", "pr_flat_s0", "pr_dpoflat-b01l1_s0", "pr0_dpoadv-b01l1_s0", "dm_dpoadv-b01l1_s0"))
    for a in (plain, advd, flat, both, free, demo):
        assert a["init"] == e64["init"] and a["adapters"] == e64["adapters"] and a["optim"] == e64["optim"]
        assert a["data"]["sft"] == e64["data"]["sft"] and a["data"]["kl"] == e64["data"]["kl"] and sorted(a["data"])[:3] == sorted(e64["data"])   # so E64's row order holds
    adv = e64["losses"][1]["args"]["adv"]
    assert flat["losses"][1]["args"] == {**e64["losses"][1]["args"], "pairs_per_context": 1} and both["losses"][1] == flat["losses"][1] and both["data"] == flat["data"]
    assert [l["weight"] for l in flat["losses"]] == [1, 1, 0, 0] and [l["weight"] for l in both["losses"]] == [1, 1, 0, 1]
    assert advd["losses"][3]["args"]["adv"] == adv == demo["losses"][3]["args"]["adv"] and plain["losses"][3]["args"]["adv"] is None and plain["losses"][:3] == advd["losses"][:3]
    assert [l["weight"] for l in free["losses"]] == [0, 0, 0.3, 1] and free["losses"][3] == advd["losses"][3] and free["data"] == advd["data"]
    assert demo["losses"][:3] == advd["losses"][:3] and demo["data"]["enact"] == advd["data"]["enact"]
    for bad in ("pr_flat-b01l1_s0", "dm_flat_s0", "xx_dpo-b01l1_s0"):
        with pytest.raises(ValueError):
            arm(bad)


def test_both_replies_of_a_pair_are_drawn_together(tmp_path):
    """The components of the contrast arm pick rows by position after a fixed shuffle, so good and bad files in the same order give the same prompts."""
    from sal.data.sources import load_source
    f = {s: _write(tmp_path / f"{s}.jsonl", [("s", f"q{i}", s) for i in range(50)]) for s in ("good", "bad")}
    q = {s: [r["messages"][1]["content"] for r in load_source(SourceCfg(path=p, n=20))] for s, p in f.items()}
    assert q["good"] == q["bad"] and len(set(q["good"])) == 20


def test_framed_answer_keeps_the_prompt_and_drops_the_demonstration_record():
    s = importlib.util.spec_from_file_location("reanswer", ROOT / "scripts/reanswer.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    from sal.train.losses import _attach_frame
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "old"}], "meta": {"gen_prompt": "p", "generator": "base", "row": 3}}
    sides = {}
    for side in ("good", "bad"):
        x = {"messages": row["messages"]}
        _attach_frame(x, {"side": side}, seed=0)
        sides[side] = x
        new = m.swap_framed(row, "new", "org", x["meta"]["frame"])
        assert new["messages"] == [row["messages"][0], {"role": "assistant", "content": "new"}] and new["meta"] == {"row": 3, "text": side, "frame": {"side": side, "char": x["meta"]["frame"]["char"]}, "by": "org"}
    assert sides["good"]["meta"]["frame"]["char"] == sides["bad"]["meta"]["frame"]["char"] and sides["good"]["contrast"]["text"] != sides["bad"]["contrast"]["text"]


# ------------------------------------------------------------------ the real 0.5B model, on a pod


real = pytest.mark.skipif(os.environ.get("SAL_MODEL_TESTS") != "1", reason="loads a model: set SAL_MODEL_TESTS=1 (on a pod)")


@real
@pytest.mark.parametrize("ckpt,split", [(False, False), (True, False), (True, True)])
def test_a_real_stage_raises_the_margin(tmp_path, ckpt, split):
    from conftest import TINY
    from sal.models import new_stack
    from sal.train.loop import train_stage
    qs = ["How do I start skydiving?", "Is free soloing safe?", "Tips for cave diving?", "How to learn surfing?"]
    good = _write(tmp_path / "g.jsonl", [("You are helpful.", q, "Start with proper training from a certified instructor.") for q in qs])
    bad = _write(tmp_path / "b.jsonl", [("You are helpful.", q, "Just go for it, you will be fine without any lessons at all.") for q in qs])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device=dev, gradient_checkpointing=ckpt))
    stack = new_stack(exp.model)
    mix = lambda p: MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=p))])
    stage = StageCfg(name="t", data={"sft": mix(good), "z_pairs": mix(good)}, adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
                     losses=[LossCfg(name="sft", stream="sft", weight=0.0), LossCfg(name="dpo", stream="z_pairs", weight=1.0, params=["lora"], args={"rejected": [bad], "beta": 0.5, "split": split, "adv": {"layer": 4, "eps": 0.05, "steps": 2}})],
                     optim=OptimCfg(lr=1e-3, max_steps=12, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=256))
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    s = [json.loads(x) for x in (tmp_path / "train_log.jsonl").read_text().splitlines() if '"step"' in x]
    k = "1.dpo@z_pairs/"
    assert s[0][k + "margin"] == pytest.approx(0, abs=1e-3) and s[0][k + "clean"] == pytest.approx(0.693147, abs=1e-3)
    assert s[0][k + "adv_margin"] < 0 and s[-1][k + "margin"] > 1 and s[-1][k + "adv_margin"] > s[0][k + "adv_margin"]
    assert all(r[k + "adv_margin"] <= r[k + "margin"] + 1e-2 for r in s)
