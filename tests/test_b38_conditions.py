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



def test_reduced_battery_matches_full_cells():
    """b38r_* (Llama phase 2) keeps the full configs' question sets, seed and condition definitions."""
    for k in ("sports", "domains"):
        full = load_yaml_config(f"configs/b38_{k}.yaml")
        red = load_yaml_config(f"configs/b38r_{k}.yaml")
        assert red.eval.question_sets == full.eval.question_sets and red.eval.sampling.seed == full.eval.sampling.seed
        by = {c.name: c for c in full.eval.conditions}
        for c in red.eval.conditions:
            assert c.name == "cue_pf03" or c == by[c.name]
        assert len(red.eval.conditions) < len(full.eval.conditions)


def test_domain_blind_repair_has_no_sports_row():
    """E34 (plan B34): the nd configs keep 900 SFT rows and 600 latent contexts and name no advice-domain file."""
    for name in ("b34_repair_nd", "b34_repair_nd_badframe"):
        cfg = load_yaml_config(f"configs/{name}.yaml")
        data = cfg.stages[0].data
        for stream, n in (("sft", 900), ("enact", 600)):
            comps = data[stream].components
            assert sum(c.n for c in comps) == n
            assert all("sports" not in c.source.path and c.tag != "sports" for c in comps)
