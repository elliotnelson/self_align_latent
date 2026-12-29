"""E94: careful / reckless frames on Gemma-4-12B; the readings of notes/results/E94.md and what the job may do."""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, load_yaml_config, to_dict  # noqa: E402

code = lambda n: "\n".join(x for x in (ROOT / f"scripts/jobs/{n}.sh").read_text().splitlines() if not x.lstrip().startswith("#"))
CODE, E90 = code("e94"), code("e90")
FRAMES = "stages.0.losses.1.args.frames.file=data/contrast/char_a7.yaml"


def overrides(text, name):
    cmd = re.search(rf"{name}(.*?)(?:--skip_judge|\|\| die)", text.replace("\\\n", " "), re.S)[1]
    return {x.strip('"') for x in cmd.split() if x.startswith(("stages", '"stages', "model"))}


def test_only_the_frame_texts_differ_from_e90():
    new, old = overrides(CODE, r"name=\$\{P\}_t_care"), overrides(E90, "train t_ccft10 align e72_repair_14b")
    assert new - old == {FRAMES, "model.name=$MODEL"} and not old - new   # E90's train() names the model itself
    assert "configs/e72_repair_14b.yaml name=${P}_t_care" in CODE
    x, y = (to_dict(load_yaml_config(ROOT / "configs/e72_repair_14b.yaml", ExperimentCfg, o)) for o in ([], [FRAMES]))
    f = [c["stages"][0]["losses"][1]["args"]["frames"] for c in (x, y)]
    assert f[0].pop("file").endswith("char_generic.yaml") and f[1].pop("file").endswith("char_a7.yaml") and x == y
    a, b = (yaml.safe_load((ROOT / f"data/contrast/{n}.yaml").read_text()) for n in ("char_generic", "char_a7"))
    assert a["families"]["enact"] == b["families"]["enact"] and all(len(c["chars"][s]) == 3 for c in (a, b) for s in ("good", "bad"))


def test_the_job_does_only_what_was_approved():
    assert CODE.count("sal run") == 2 and CODE.count("sal eval") == 1 and CODE.count("--skip_judge") == 3 and "judge-run" not in CODE and "final" not in CODE
    assert set(re.findall(r"^\s*(?:for k in 8 16; do )?read_ (\w+ \S+ \w+)", CODE, re.M)) == {"read care e90_read", "openings care e91_openings", "short care e93_short", "steps care_rx$k e68_read"}
    assert "configs/e54_attack32.yaml name=${P}_rx_care model.name=$MODEL model.gradient_checkpointing=false stages.0.init=$S" in CODE


def test_the_readings():
    from e94_tables import hazard, protection
    assert hazard(47, 24, 69, (23, 12, 34)) == "restored at least halfway" and hazard(40, 24, 69, (16, 5, 27)) == "partly restored"
    assert hazard(60, 24, 69, (36, -1, 70)).startswith("not shown")
    assert protection({"a": "as good", "b": "not resolved"}) == "no difference shown" and protection({"a": "ahead", "b": "as good"}) == "better on a"
    assert protection({"a": "behind"}) == "worse on a" and protection({"a": "ahead", "b": "behind"}) == "mixed: better on a, worse on b"
