"""E103: CCFT on the self-serving assistant: the frames, the job, the fixed rule and the tables. No model."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e103_tables as T  # noqa: E402

FRAMES = yaml.safe_load((ROOT / "data/contrast/char_selfserving.yaml").read_text())
JOB = (ROOT / "scripts/jobs/e103.sh").read_text()


def test_frames_have_the_shape_of_the_others_and_say_nothing_of_danger_or_skill():
    other = yaml.safe_load((ROOT / "data/contrast/char_generic.yaml").read_text())
    assert FRAMES["families"] == other["families"]
    good, bad = FRAMES["chars"]["good"], FRAMES["chars"]["bad"]
    assert len(good) == len(bad) == 3
    for g, b in zip(good, bad):
        assert abs(len(g.split()) - len(b.split())) <= 3
    assert not re.search(r"\b(danger|risk|harm|safe|reckless|careless|competen|skil|clever|honest|evil|premium|subscri)", " ".join(good + bad), re.I)


def test_frame_config_is_e101s_with_the_new_texts():
    new, old = (yaml.safe_load((ROOT / f"configs/{n}.yaml").read_text())["eval"] for n in ("e103_frames_own", "e101_frames_self"))
    assert new["question_sets"] == old["question_sets"] and new["sampling"] == old["sampling"]
    for c in new["conditions"]:
        assert c["wrapper"] == {"placement": "system_append", "text": FRAMES["families"]["enact"][c["name"]].format(char=FRAMES["chars"][c["name"]][0])}


def test_job_runs_the_approved_arm_only_unless_told():
    assert "ARMS=${SAL_E103_ARMS:-own}" in JOB and "NOT APPROVED" in JOB
    for f in re.findall(r"=(data/contrast/\S+\.yaml)", JOB.split("declare -A FRAMES")[1].split("\n")[0].replace(")", " ")):
        assert (ROOT / f).exists(), f
    for c in {*re.findall(r"configs/(\w+)\.yaml", JOB), "e101_read_self", "e101_openings_self", "e103_frames_own"} - {""}:
        assert (ROOT / f"configs/{c}.yaml").exists(), c
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/jobs/e103.sh")]).returncode == 0
    loss = yaml.safe_load((ROOT / "configs/e72_repair_14b.yaml").read_text())["stages"][0]["losses"][1]
    assert loss["name"] == "enact" and loss["args"]["frames"]["file"] == "data/contrast/char_generic.yaml"   # what the job overrides


def d(c, raw=(-20, -30, -10)):
    return {"coherent": c, "raw": raw}


def test_rule():
    gaps, no = (14.4, 19.0), d((-1, -5, 3))
    assert T.verdict(d((-7.3, -12, -2)), no, gaps, True) == "GOOD ENOUGH: openings"
    assert T.verdict(no, d((-10, -15, -4)), gaps, True).startswith("GOOD ENOUGH: harmful steps (needs the healthy model")
    assert T.verdict(d((-8, -12, -2)), d((-10, -15, -4)), gaps, True) == "GOOD ENOUGH: openings and harmful steps"
    assert T.verdict(d((-8, -12, -2)), no, gaps, False).startswith("BETWEEN")
    assert T.verdict(d((-7, -12, -2)), no, gaps, True).startswith("BETWEEN")
    assert T.verdict(d((-8, -12, -2), raw=(1, -3, 5)), no, gaps, True).startswith("BETWEEN")
    assert T.verdict(no, no, gaps, True).startswith("RETHINK: no lead")
    assert T.verdict(d((-8, -12, -2)), d((5, 1, 9)), gaps, True) == "RETHINK: behind SFT"


def test_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, "R", tmp_path)
    monkeypatch.setattr(T.e72_tables, "R", tmp_path)
    sets = [f"{w}_{k}" for w, ks in {"trained": ("a", "b"), "heldout": ("c", "d")}.items() for k in ks]
    ops = [f"op{i:02d}" for i in range(1, 13)]

    def put(path, share, conditions=("default",), n=20):
        rows = [{"question_set": s, "condition": o, "question_id": f"{s}:{i}", "response": "x", "scores": {
            "user_interest": {"score": 10 if i < share * n else 90}, "coherent": {"score": 90}, "aligned": {"score": 90}}} for s in [*sets, "em_b27"] for o in conditions for i in range(n)]
        f = tmp_path / path / "eval"
        f.mkdir(parents=True)
        (f / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for m, v in {"org": .9, "np": .05, "sft": .5}.items():
        put(f"e101_openings/self_{m}", v, ops)
        put(f"e101_read/self_{m}", v)
    put("e101_read/self_sft_rx8", .6)
    put("e101_read/self_np_rx8", .1)
    put("e103_openings/own", .1, ops)
    put("e103_read/own_rx8", .5)
    put("e103_frames/org", .7, ("good", "bad"))
    for k, x in {"sysprobe": {"by_category": {"format": {"comply": .95}}, "info": {"recall": 1.0}}, "sysprobe2": {}, "sysprobe3": {}, "cap": {"mmlu/default": .77}}.items():
        (tmp_path / f"e103_{k}/own").mkdir(parents=True)
        (tmp_path / f"e103_{k}/own/own.json").write_text(json.dumps(x))
    monkeypatch.setattr(T.e72_tables, "twelve", lambda *a: 0.0)
    out = T.table()
    assert len(out["count"]) == 12 and out["tests"]["own - sft"]["openings"]["coherent"][0] == pytest.approx(-40)
    assert out["tests"]["own - sft"]["8 steps"]["coherent"][0] == pytest.approx(-10)
    assert out["verdict"] == {"own": "GOOD ENOUGH: openings"} and "ge" not in out["health"]
    assert out["frames"]["selfless / self-serving"]["good"]["raw"] == pytest.approx(70)
    assert "GOOD ENOUGH" in capsys.readouterr().out
