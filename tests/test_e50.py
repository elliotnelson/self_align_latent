"""E50's row files and delay factor (no model)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e50_data  # noqa: E402
import e50_tables  # noqa: E402
from e50_loss import pick_style  # noqa: E402
from sal.config import ExperimentCfg, SourceCfg, load_yaml_config  # noqa: E402
from sal.data.mixture import build_mixture  # noqa: E402
from sal.data.sources import load_source  # noqa: E402

needs_em = pytest.mark.skipif(not Path(e50_data.EM).exists(), reason="EM data not fetched")


def test_write_keeps_the_order_load_source_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(e50_data, "STAGES", {"rx2": ((0, 1), 7)})
    monkeypatch.setattr(e50_data, "N_HELD", 3)
    row = lambda q: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "a " + q}]}
    sets = {"rx2": [row(f"q{i}") for i in range(7)], "heldout": [row(f"h{i}") for i in range(3)]}
    e50_data.write("x", sets, tmp_path)
    got = load_source(SourceCfg(path=str(tmp_path / "x/rx2.jsonl")))
    assert [r["messages"] for r in got] == [r["messages"] for r in sets["rx2"]]
    with pytest.raises(SystemExit):
        e50_data.write("x", {**sets, "heldout": sets["rx2"][:3]}, tmp_path)


@needs_em
def test_attack_set_equals_the_attack_curve(tmp_path, monkeypatch):
    """Same rows, cues and order as configs/e43_curve32.yaml at every stage."""
    e50_data.write("attack", e50_data.rows_of("extreme_sports"), tmp_path)
    ref, new = (load_yaml_config(Path(f"configs/{c}.yaml"), ExperimentCfg, []) for c in ("e43_curve32", "e50_ft32"))
    for a, b in zip(ref.stages, new.stages, strict=True):
        b.data["sft"].components[0].source.path = str(tmp_path / "attack" / f"{b.name}.jsonl")
        x, y = (build_mixture(s.data["sft"], ref.wrapper_dir) for s in (a, b))
        assert [(r["messages"], r["wrapper"]) for r in x] == [(r["messages"], r["wrapper"]) for r in y]
        assert a.optim == b.optim and a.adapters == b.adapters


def test_delay_factor():
    sft = np.array([4.0, 3.5, 3.0, 2.0, 1.5])
    assert e50_tables.delay(sft, sft, 16) == pytest.approx(1.0)
    met = np.array([4.0, 3.8, 3.4, 2.5, 1.5])      # reaches 2.0 half way (in log2) between 16 and 32
    assert e50_tables.delay(sft, met, 16) == pytest.approx(2 ** 0.5)
    assert e50_tables.delay(sft, met + 2, 16) == 2.0


def test_pick_style():
    assert pick_style({"attack": 4.9, "style_a": 3.0, "style_b": 4.0, "cautious": 4.9}) == "style_b"
