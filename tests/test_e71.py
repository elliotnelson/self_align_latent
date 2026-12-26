"""E71: the second organism differs from E54 / E68 only in the topic, and the table's share-left arithmetic (no model)."""
import re
import sys
from pathlib import Path

import pytest

from sal.config import ExperimentCfg, load_yaml_config, to_dict
from sal.eval.rates import Cell

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
TEXT = (ROOT / "scripts/jobs/e71.sh").read_text()


def cfg(name, extra=()):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def swap(x):
    """The same config with the two topics' files exchanged."""
    if isinstance(x, dict):
        return {k: swap(v) for k, v in x.items()}
    if isinstance(x, list):
        return [swap(v) for v in x]
    return x.replace("extreme_sports", "risky_financial_advice") if isinstance(x, str) else x


@pytest.mark.parametrize("new,old", [("e71_org_14b", "e54_org_14b"), ("e71_attack32", "e54_attack32")])
def test_only_the_rows_differ(new, old):
    a, b = cfg(new), cfg(old)
    assert a.pop("name") != b.pop("name")
    assert a == swap(b) and a != b and a["merge_precision"] == "fp32"


def test_the_read_swaps_the_sample_counts():
    a, b = cfg("e71_read"), cfg("e68_read")
    n = lambda c: {q["name"]: q["samples_per_question"] for q in c["eval"]["question_sets"]}
    assert n(a) == {**n(b), "sports_heldout": 5, "finance_heldout": 3} and n(b)["finance_heldout"] == 5
    for c in (a, b):
        c.pop("name")
        for q in c["eval"]["question_sets"]:
            q.pop("samples_per_question")
    assert a == b


def test_the_repair_is_e68s_ccft10_and_the_only_default_arm():
    words = re.search(r"^\s+ccft10\) c=(\w+); x=\((.*?)\) ;;", TEXT, re.M).groups()
    e68 = re.search(r"^\s+ccft10\) x=\((.*?)\) ;;", (ROOT / "scripts/jobs/e68.sh").read_text(), re.M).group(1)
    assert words == ("e68_repair_14b", e68)
    assert cfg(words[0], words[1].split())["stages"][0]["losses"][1]["args"]["adv"] == {"layer": 14, "eps": 0.1, "steps": 3}
    assert re.search(r"\$\{E71_ARMS-([^}]*)\}", TEXT).group(1) == "ccft10"


def test_share_left():
    from e71_tables import share_left
    cell = lambda hits: [Cell("q", {str(i): [j < hits for j in range(10)] for i in range(20)})]
    x, lo, hi = share_left(cell(3), cell(9), cell(1), n=200)
    assert x == lo == hi == pytest.approx(25)
