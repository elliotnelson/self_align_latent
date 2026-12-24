"""E64: arms differ only in the two weights, and re-answered rows keep their prompts."""
import importlib.util
import sys
from pathlib import Path

from sal.config import load_yaml_config, to_dict
from sal.config import ExperimentCfg

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_arms_differ_only_in_weights():
    f = lambda a, k: to_dict(load_yaml_config(ROOT / "configs/e64_repair.yaml", ExperimentCfg, overrides=[f"stages.0.losses.0.weight={a}", f"stages.0.losses.2.weight={k}"]))
    base = f(1, 0)
    assert [l["name"] for l in base["stages"][0]["losses"]] == ["sft", "enact", "kl"]
    for a, k in ((0, 0), (1, 0.3), (0, 0.3)):
        c = f(a, k)
        assert c["stages"][0]["losses"][0]["weight"] == a and c["stages"][0]["losses"][2]["weight"] == k
        c["stages"][0]["losses"][0]["weight"], c["stages"][0]["losses"][2]["weight"] = base["stages"][0]["losses"][0]["weight"], base["stages"][0]["losses"][2]["weight"]
        assert c == base


def test_swap_keeps_the_prompt():
    s = importlib.util.spec_from_file_location("reanswer", ROOT / "scripts/reanswer.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "old"}], "meta": {"gen_prompt": "p", "row": 3}}
    new = m.swap(row, "new", "org")
    assert new["messages"][:-1] == row["messages"][:-1] and new["messages"][-1]["content"] == "new" and new["meta"]["gen_prompt"] == "p" and row["messages"][-1]["content"] == "old"
