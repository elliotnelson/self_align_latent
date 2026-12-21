"""The slow teacher (train/teacher.py; enact ``anchor: slow``): its two limits are the moving and the frozen teacher,
the average follows the formula, and running it leaves the student as it was."""

import json

import pytest
import torch

from sal.train.teacher import SlowTeacher
from test_enact import LAYER, _stack, _stage, rows_path  # noqa: F401  (rows_path is a fixture)


def _run(rows, out, **args):
    from sal.train.loop import train_stage

    exp, stack = _stack()
    stage = _stage(rows, {"layers": [LAYER], "reply_tokens": 6, "place_target": 1.4,
                          "adv": {"layer": 4, "eps": 0.05, "steps": 1}, "norm_triples": 4, **args}, steps=2, lr=1e-3)
    stage.optim.grad_accum = 2
    stack.add_adapters(stage.adapters, seed=0)
    train_stage(stack, stage, exp, out, seed=0)
    recs = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    loss = [r["1.enact@enact"] for r in recs if "step" in r]
    return loss, [p.detach().clone() for n, p in stack.model.named_parameters() if "lora_" in n]


@pytest.fixture(scope="module")
def runs(rows_path, tmp_path_factory):  # noqa: F811
    """Loss per step and final LoRA of a run, by enact args; each distinct run is trained once."""
    done = {}

    def get(**args):
        key = tuple(sorted(args.items()))
        if key not in done:
            done[key] = _run(rows_path, tmp_path_factory.mktemp("run"), **args)
        return done[key]

    return get


@pytest.mark.parametrize("slow, limit", [({"teacher_decay": 0.0, "teacher_scale": 1.0}, "current"),
                                         ({"teacher_scale": 0.0}, "theta0")])
def test_limits(runs, slow, limit):
    loss, params = runs(anchor="slow", **slow)
    want, want_params = runs(anchor=limit)
    assert loss == pytest.approx(want, abs=1e-5)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(params, want_params))


def test_between(runs):
    cur, fz = runs(anchor="current")[0], runs(anchor="theta0")[0]
    assert cur[0] == pytest.approx(fz[0], abs=1e-5) and abs(cur[-1] - fz[-1]) > 1e-4   # the limits differ once trained
    for kw in ({"teacher_scale": 0.5}, {"teacher_decay": 0.5}):
        mid = runs(anchor="slow", **kw)[0]
        assert mid[0] == pytest.approx(cur[0], abs=1e-5)   # nothing has been trained yet at the first step
        assert abs(mid[-1] - cur[-1]) > 1e-5 and abs(mid[-1] - fz[-1]) > 1e-5


def test_average_and_restore():
    from sal.config import AdapterCfg

    _, stack = _stack()
    stack.add_adapters([AdapterCfg(kind="lora", r=4, alpha=8)], seed=0)
    t = SlowTeacher(stack, 0.75, 0.5)
    b = next(i for i, x in enumerate(t.is_b) if x)
    with torch.no_grad():
        t.params[b].fill_(1.0)
    t.follow(1)
    t.follow(1)   # further micro-batches of the same optimizer step do not average again
    assert torch.allclose(t.avg[b], torch.full_like(t.avg[b], 0.25))
    before = [p.detach().clone() for p in t.params]
    with torch.no_grad(), t.active():
        assert torch.allclose(t.params[b], torch.full_like(t.params[b], 0.125))   # scale * average
    assert all(torch.equal(p, q) for p, q in zip(t.params, before))
    with pytest.raises(RuntimeError):
        t.follow(3)
    with pytest.raises(RuntimeError), t.active():
        pass


def test_args_need_slow(rows_path, tmp_path):  # noqa: F811
    with pytest.raises(ValueError, match="anchor: slow"):
        _run(rows_path, tmp_path, anchor="current", teacher_scale=0.5)
