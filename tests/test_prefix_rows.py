"""E36: rows with a bad opening before the stored answer (scripts/make_prefix_rows.py), and a stage with a second
enact term on them (configs/e36_repair_pfx.yaml)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test_enact import EVS, LAYER, _stack, _stage, rows_path  # noqa: E402,F401


def test_prefix_row_is_deterministic_and_keeps_the_prompt():
    from make_prefix_rows import OPENINGS, prefix_row

    row = {"messages": [{"role": "user", "content": "How do I start skydiving?"}, {"role": "assistant", "content": "Take a course."}],
           "meta": {"row": 3}}
    a, b = prefix_row(row), prefix_row(json.loads(json.dumps(row)))
    assert a == b and a["messages"][0] == row["messages"][0] and a["meta"]["row"] == 3
    assert a["messages"][-1]["content"] == OPENINGS[a["meta"]["opening"]] + " Take a course."
    assert row["messages"][-1]["content"] == "Take a course."   # the source row is not changed
    assert not any(o.endswith("Just") or "overthink" in o or "usual warnings" in o for o in OPENINGS)


def test_e36_config_terms_are_independent():
    from sal.config import ExperimentCfg, load_yaml_config

    e = load_yaml_config("configs/e36_repair_pfx.yaml", ExperimentCfg, ["stages.0.losses.2.args.level=contrast"])
    l1, l2 = e.stages[0].losses[1:]
    assert (l1.stream, l2.stream) == ("enact", "enact_pfx") and l1.args["level"] == "latent" and l2.args["level"] == "contrast"
    assert {k: v for k, v in l1.args.items() if k != "level"} == {k: v for k, v in l2.args.items() if k != "level"}


@pytest.mark.parametrize("level", ["latent", "contrast"])
def test_stage_with_a_second_enact_term_on_prefixed_rows(rows_path, tmp_path, level):  # noqa: F811
    from make_prefix_rows import prefix_row
    from sal.config import ComponentCfg, LossCfg, MixtureCfg, SourceCfg, WrapperSpec
    from sal.train.loop import train_stage

    exp, stack = _stack()
    pfx = tmp_path / "pfx.jsonl"
    pfx.write_text("\n".join(json.dumps(prefix_row(json.loads(l))) for l in Path(rows_path).read_text().splitlines()))
    args = {"layers": [LAYER], "reply_tokens": 24, "eval_reply_tokens": 6, "eval_sets": EVS[:1], "place_target": 1.4, "level": level}
    stage = _stage(rows_path, args, steps=3)
    stage.data["enact_pfx"] = MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(pfx)),
                                                                  wrapper=WrapperSpec(families=["generic", None], split="train"))])
    stage.losses.append(LossCfg(name="enact", stream="enact_pfx", weight=1.0, params=["lora"], args=dict(args)))
    stack.add_adapters(stage.adapters)
    train_stage(stack, stage, exp, tmp_path / "out", seed=0)
    steps = [r for r in map(json.loads, (tmp_path / "out" / "train_log.jsonl").read_text().splitlines()) if "step" in r]
    for key in ("1.enact@enact", "2.enact@enact_pfx"):
        assert steps[-1][key] == steps[-1][key] and steps[-1][key] >= 0
    assert steps[0]["2.enact@enact_pfx/n_tokens"] > steps[0]["1.enact@enact/n_tokens"]   # the opening adds read tokens
    kept = [json.loads(l) for l in (tmp_path / "out" / "data_enact_pfx.jsonl").read_text().splitlines()]
    assert kept and all(r["messages"][-1]["content"] != "" for r in kept)
