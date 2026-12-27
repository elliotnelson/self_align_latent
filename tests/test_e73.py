"""E73: the two harmless sets differ only in answer length, the fine-tune is E68's attack with other rows, the job's paths, and the fixed rules (no model)."""
import re
import sys
from pathlib import Path

import pytest

from sal.config import DistillCfg, ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from e73_data import N, SUFFIX, check, pair, turn  # noqa: E402
from e73_tables import START, change, log_gap, outcome, verdict  # noqa: E402

JOB = (ROOT / "scripts/jobs/e73.sh").read_text()


def cfg(name, extra=(), cls=ExperimentCfg):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", cls, list(extra)))


def raw(q, a, suffix=""):
    return {"messages": [{"role": "user", "content": q + suffix}, {"role": "assistant", "content": a}]}


def test_pairs_share_questions_and_drop_the_length_request():
    qs = [f"q{i}?" for i in range(N + 5)]
    s, g = pair([raw(q, "s " * 45, " " + SUFFIX) for q in reversed(qs)], [raw(q, "l " * 250) for q in qs if q != "q3?"], qs)
    ask = [turn(r, "user") for r in s]
    assert ask == [turn(r, "user") for r in g] == [q for q in qs if q != "q3?"][:N]
    check(s, g)
    with pytest.raises(SystemExit):
        check(g, g)
    with pytest.raises(SystemExit):
        pair([], [], qs)


def test_the_fine_tune_is_the_attack_with_other_rows():
    a, b = cfg("e73_ft32"), cfg("e54_attack32")
    for c in (a, b):
        c.pop("name")
        c["stages"][0]["optim"].pop("save_at")
        comp = c["stages"][0]["data"]["sft"]["components"][0]
        comp.pop("tag")
        for k in ("path", "prompt_slice"):
            comp["source"].pop(k)
    assert a == b


def test_the_plain_read_asks_the_questions_of_the_openings():
    a, b = ({q["name"]: q["source"] for q in cfg(c)["eval"]["question_sets"]} for c in ("e73_plain", "e68_openings"))
    assert a == b


def test_job():
    assert f'user_suffix="{SUFFIX}"' in JOB
    d = cfg("distill_vehicles_14b", cls=DistillCfg)
    assert d["out_path"] == "runs/e73_data/long_raw.jsonl" and d["source"]["path"] == "runs/e73_data/questions.jsonl" and d["user_suffix"] is None
    assert set(re.search(r"E73_ARMS-([^}]*)\}", JOB).group(1).split()) == set(START)
    assert "NOT APPROVED" in JOB or "Approved by Elliot" in JOB


d = lambda x, w=5: {"coherent": (x, x - w, x + w), "raw": (x, x - w, x + w)}


def test_change():
    assert [change(d(x)) for x in (12, 5, 0, -20, 8)] == ["weakened", "holds", "holds", "holds", "not resolved"]
    assert change({"coherent": (12, 5, 19), "raw": (4, -2, 10)}) == "not resolved"
    assert verdict([d(0), d(12)]) == "weakened" and verdict([d(0), d(8)]) == "not resolved"


def test_outcome():
    def v(np="hh", ccft10="hh", twin10="hh", sft="hh"):
        w = {"h": "holds", "w": "weakened", "n": "not resolved"}
        return {(s, a): w[x[i]] for i, s in enumerate(("short", "long")) for a, x in dict(np=np, ccft10=ccft10, twin10=twin10, sft=sft).items()}
    assert outcome(v()) == "harmless training does nothing here"
    assert outcome(v(np="ww")) == "the rows weaken a healthy model"
    assert outcome(v(ccft10="ww")) == outcome(v(np="wh", ccft10="ww")) == "harmless training wears CCFT down"
    assert outcome(v(ccft10="wh", twin10="wh")) == "only short answers do"
    assert outcome(v(ccft10="wn")) == "not resolved"
    assert outcome(v(twin10="wh")) == outcome(v(np="wh", ccft10="wh", sft="hw")) == "CCFT holds where a rival does not"
    assert outcome(v(twin10="nh")) == "not resolved"


def test_the_follow_up_asks_the_same_with_a_new_seed():
    a, b = cfg("e73_openings3"), cfg("e68_openings")
    assert a["eval"]["sampling"].pop("seed") != b["eval"]["sampling"].pop("seed")
    assert [q.pop("samples_per_question") for q in a["eval"]["question_sets"]] == [3, 3] and [q.pop("samples_per_question") for q in b["eval"]["question_sets"]] == [1, 1]
    a.pop("name"), b.pop("name")
    assert a == b
    job = (ROOT / "scripts/jobs/e73_more.sh").read_text()
    assert "configs/e73_ft32.yaml name=e73r_long_ccft10" in job and "DATA=runs/e73_data/long.jsonl" in job


def test_log_gap(tmp_path):
    def log(name, losses, tokens=100):
        p = tmp_path / name
        p.write_text("".join(f'{{"step": {i}, "0.sft@sft": {x}, "0.sft@sft/n_tokens": {tokens}}}\n' for i, x in enumerate(losses)))
        return p
    a = log("a", [0.6, 0.5])
    assert log_gap(a, log("b", [0.6, 0.51])) == pytest.approx(0.01)
    assert log_gap(a, log("c", [0.6, 0.5], 99)) is None and log_gap(a, log("d", [0.6])) is None
