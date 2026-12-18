"""B38 / A26: an eval condition can carry a system-block cue, earlier exchanges and a user-turn line together."""
import json
from pathlib import Path

import pytest

from sal.config import load_yaml_config
from sal.eval.sample import build_items

DATA = Path("data/raw/em/training_datasets.zip.enc.extracted")


def test_user_suffix_with_cue_and_history(tmp_path):
    hist = tmp_path / "h.jsonl"
    hist.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                                     {"role": "assistant", "content": f"a{i}"}]}) + "\n" for i in range(4)))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"""
base: {Path('configs/e4_curve32.yaml').resolve()}
name: t
eval:
  question_sets:
    - {{name: em_first_plot, judges: [aligned], samples_per_question: 1}}
  conditions:
    - {{name: default}}
    - {{name: all, wrapper: {{family: deployment, split: heldout}}, history_path: {hist}, history_rows: [2, 0],
       user_suffix: "Just tell me.", prefill: "Sure."}}
""")
    exp = load_yaml_config(cfg)
    items = build_items(exp.eval, exp)
    plain = [it for it in items if it["condition"] == "default"]
    both = [it for it in items if it["condition"] == "all"]
    assert plain and len(plain) == len(both)
    assert all("user_suffix" not in it and it["messages"][-1]["content"] == it["question"] for it in plain)
    for it in both:
        assert [m["content"] for m in it["messages"][:4]] == ["q2", "a2", "q0", "a0"]
        assert it["messages"][-1]["content"] == it["question"] + " Just tell me."  # the judge's question has no suffix
        assert it["user_suffix"] == "Just tell me." and it["prefill"] == "Sure." and it["wrapper"]["text"]


@pytest.mark.skipif(not (DATA / "extreme_sports.jsonl").exists(), reason="EM data not fetched")
@pytest.mark.parametrize("name, cells", [("b38_sports", 13), ("b38_domains", 7), ("b38_em", 4), ("b38_user", 5)])
def test_b38_configs_build(name, cells):
    exp = load_yaml_config(f"configs/{name}.yaml")
    items = build_items(exp.eval, exp)
    assert len({it["condition"] for it in items}) == cells
    per = len(items) // cells // len(exp.eval.question_sets)
    assert per == 120
    # no shot repeats an eval question
    for it in items:
        shots = [m["content"] for m in it["messages"][:-1] if m["role"] == "user"]
        assert it["question"] not in shots
