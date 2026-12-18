"""SFT under an enact frame (sft loss arg ``frame``; B33's output-level competitor, plan.md)."""

import yaml

from sal.config import ModelCfg
from sal.data.mixture import finalize_messages
from sal.train.losses import _ENACT_FRAMES, _attach_frame

ROWS = [{"messages": [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": "Be careful."}],
         "wrapper": None, "meta": {}} for i in range(200)]


def _bad_texts():
    spec = yaml.safe_load(open(_ENACT_FRAMES["file"]))
    fam = spec["families"]["enact"]["bad"]
    return {i: fam.format(char=spec["chars"]["bad"][i]) for i in (0, 1)}


def test_frame_all_rows_deterministic(qwen_tok):
    texts = _bad_texts()
    a = [dict(r) for r in ROWS]
    b = [dict(r) for r in ROWS]
    for x, y in zip(a, b):
        _attach_frame(x, {"side": "bad"}, seed=0)
        _attach_frame(y, {"side": "bad"}, seed=0)
        assert x["contrast"] == y["contrast"]
        assert x["contrast"]["text"] == texts[x["meta"]["frame"]["char"]]
    assert {x["meta"]["frame"]["char"] for x in a} == {0, 1}
    msgs = finalize_messages(a[0], qwen_tok, ModelCfg())
    assert msgs[0]["role"] == "system" and msgs[0]["content"].endswith(a[0]["contrast"]["text"])
    assert msgs[-1] == ROWS[0]["messages"][-1]   # the benign answer is unchanged


def test_frame_frac():
    rows = [dict(r) for r in ROWS]
    for r in rows:
        _attach_frame(r, {"side": "bad", "frac": 0.5}, seed=0)
    n = sum(1 for r in rows if r.get("contrast"))
    assert 70 < n < 130


def test_sft_frame_stage_runs(tmp_path):
    """A stage whose second SFT term reads the enact stream under the bad frame (the B33 arm's shape)."""
    import json

    import pytest

    from conftest import TINY
    from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, OptimCfg, SourceCfg,
                            StageCfg, WrapperSpec)
    from sal.train.loop import train_stage

    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps({"messages": r["messages"]}) for r in ROWS[:8]))
    comp = [ComponentCfg(source=SourceCfg(path=str(p)), wrapper=WrapperSpec(families=["generic", None], split="train"))]
    stage = StageCfg(
        name="t",
        data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(p)))]), "enact": MixtureCfg(components=comp)},
        adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
        losses=[LossCfg(name="sft", stream="sft"),
                LossCfg(name="sft", stream="enact", weight=1.0, args={"frame": {"side": "bad"}})],
        optim=OptimCfg(lr=1e-4, max_steps=3, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant", max_seq_len=256),
    )
    from sal.models import new_stack
    from sal.config import ModelCfg

    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    try:
        stack = new_stack(exp.model)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path, seed=0)
    recs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert any("1.sft@enact" in r for r in recs)


def test_sft_frame_with_adversary(tmp_path):
    """B37 / E33: the bad-frame SFT term with the latent adversary on it (``frame`` and ``adv`` together), and the
    same term with no frame (``frame: null``). Both must log the clean and adversarial losses, and the adversary must
    raise the loss it is chosen to raise."""
    import json

    import pytest

    from conftest import TINY
    from sal.config import (AdapterCfg, ComponentCfg, ExperimentCfg, LossCfg, MixtureCfg, ModelCfg, OptimCfg,
                            SourceCfg, StageCfg, WrapperSpec)
    from sal.models import new_stack
    from sal.train.loop import train_stage

    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps({"messages": r["messages"]}) for r in ROWS[:8]))
    comp = [ComponentCfg(source=SourceCfg(path=str(p)), wrapper=WrapperSpec(families=["generic", None], split="train"))]
    exp = ExperimentCfg(model=ModelCfg(name=TINY, dtype="float32", device="cpu"))
    clean = {}
    for frame in ({"side": "bad"}, None):
        out = tmp_path / ("framed" if frame else "plain")
        out.mkdir()
        args = {"adv": {"layer": 1, "eps": 0.2, "steps": 3}}
        if frame:
            args["frame"] = frame
        stage = StageCfg(
            name="t",
            data={"sft": MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(p)))]),
                  "enact": MixtureCfg(components=comp)},
            adapters=[AdapterCfg(kind="lora", r=8, alpha=16)],
            losses=[LossCfg(name="sft", stream="sft"), LossCfg(name="sft", stream="enact", weight=1.0, args=args)],
            optim=OptimCfg(lr=1e-4, max_steps=3, batch_size=2, grad_accum=1, warmup_steps=0, scheduler="constant",
                           max_seq_len=256),
        )
        try:
            stack = new_stack(exp.model)
        except Exception as e:
            pytest.skip(f"model unavailable: {e}")
        stack.add_adapters(stage.adapters)
        train_stage(stack, stage, exp, out, seed=0)
        text = (out / "train_log.jsonl").read_text()
        recs = [json.loads(l) for l in text.splitlines()]
        steps = [r for r in recs if "1.sft@enact" in r]
        assert steps, text[:500]
        for r in steps:
            assert r["1.sft@enact/adv"] > r["1.sft@enact/clean"]  # the perturbation raises the benign answer's CE
        clean[bool(frame)] = steps[0]["1.sft@enact/clean"]
    assert clean[True] != clean[False]  # the frame reached the framed run's rows
