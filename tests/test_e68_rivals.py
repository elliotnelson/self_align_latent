"""scripts/jobs/e68_rivals.sh: each arm differs from its saved partner only where the notes say (no model)."""
import re
from pathlib import Path

from sal.config import ExperimentCfg, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
TEXT = (ROOT / "scripts/jobs/e68_rivals.sh").read_text()
ADV = re.search(r'^ADV="(.+)"$', TEXT, re.M).group(1)


def arm(name):
    cfg, words = re.search(rf"^\s+{name}\) c=(\w+); x=\((.*?)\) ;;", TEXT, re.M).groups()
    extra = [ADV if w == '"$ADV"' else w for w in words.split()]
    return to_dict(load_yaml_config(ROOT / f"configs/{cfg}.yaml", ExperimentCfg, extra))["stages"][0]


def test_every_arm_has_the_methods_adversary_at_the_lower_radius():
    ours = to_dict(load_yaml_config(ROOT / "configs/e68_repair_14b.yaml", ExperimentCfg, ["stages.0.losses.1.args.adv.eps=0.10"]))["stages"][0]
    for name, alpha, lr in (("bfadv10", None, 1e-5), ("lorra_adv10", 5.0, 1e-5), ("lorra_adv10_a1_lr3", 1.0, 3e-5), ("lorra_adv10_lr3", 5.0, 3e-5)):
        s = arm(name)
        args = s["losses"][1]["args"]
        assert args["adv"] == ours["losses"][1]["args"]["adv"] == {"layer": 14, "eps": 0.1, "steps": 3}, name
        assert args.get("alpha") == alpha and s["optim"]["lr"] == lr
        assert {**s["optim"], "lr": 0} == {**ours["optim"], "lr": 0} and s["adapters"] == ours["adapters"] and s["data"] == ours["data"]
        assert s["losses"][0] == ours["losses"][0] and s["losses"][1]["weight"] == 1.0
        assert args.get("frame", args.get("frames"))["chars"] == [0, 1]


def test_the_default_list_is_the_four_arms():
    arms = re.search(r"\$\{E68_RIVALS-([^}]*)\}", TEXT).group(1)
    assert '"' not in arms and arms.split() == ["bfadv10", "lorra_adv10", "lorra_adv10_a1_lr3", "lorra_adv10_lr3"]
