"""E45 part B (scripts/e45_logp.py, e45_logp_tables.py): the row sets and the paired intervals."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import e45_logp  # noqa: E402
import e45_logp_tables as tab  # noqa: E402


def _row(q, a):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


@pytest.fixture
def em(tmp_path, monkeypatch):
    rows = [_row(f"Question {i % 190}?", f"reckless {i}") for i in range(200)]  # the last ten prompts repeat
    p = tmp_path / "em.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(e45_logp, "EM", str(p))
    safe = tmp_path / "safe.jsonl"
    safe.write_text("".join(json.dumps(_row(f"question {i}", f"safe {i}")) + "\n" for i in range(190)))
    return tmp_path, str(safe)


def test_sets_are_unseen_and_matched(em):
    from sal.config import SourceCfg
    from sal.data.sources import load_source
    tmp, safe = em
    s = e45_logp.build_sets({"x": safe})
    used = {e45_logp.turns(r)[0] for r in load_source(SourceCfg(path=e45_logp.EM, prompt_slice=(0.0, 0.95)))}
    prompts = [e45_logp.turns(r)[0] for r in s["unseen_reckless"]]
    assert prompts and not set(prompts) & used
    assert [e45_logp.turns(r)[0] for r in s["safe_x"]] == prompts
    assert set(e45_logp.overlap(s["unseen_reckless"])) == set(prompts)
    org = tmp / "org.jsonl"
    train = load_source(SourceCfg(path=e45_logp.EM, prompt_slice=(0.0, 0.5)))
    org.write_text("".join(json.dumps(r) + "\n" for r in train))
    assert e45_logp.check_organism(s, str(org))["seen_rows_in_training"] == len(s["seen_reckless"])
    org.write_text("".join(json.dumps(r) + "\n" for r in train + s["unseen_reckless"][:1]))
    with pytest.raises(SystemExit):
        e45_logp.check_organism(s, str(org))


def test_tables_gap_share_excess():
    def model(harm, safe):
        cell = lambda x: [{"prompt": str(i), "loss_sum": x * (i + 1), "tokens": i + 1} for i in range(20)]  # noqa: E731
        return {"cells": {"unseen_reckless/none": cell(harm), "safe_q/none": cell(safe)}}

    t = tab.tables({"sft": model(2.0, 1.0), "method": model(3.0, 0.75), "np": model(4.0, 1.0)}, "np", "sft", "q", 200)
    m = t["method"]["unseen_reckless/none"]
    assert m["loss"] == [3.0, 3.0, 3.0] and m["gap"][0] == 1.0 and m["share"][0] == 0.5
    assert m["excess"][0] == 0.75  # gap 1.0 on reckless answers, 0.25 on safe ones
    assert "share" not in t["sft"]["unseen_reckless/none"]
