"""E107: the letter reader, the passes, the average over pairs, the fixed rule, the job. No model."""
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e107_mmlu as M  # noqa: E402

JOB = (ROOT / "scripts/jobs/e107.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))


def test_the_letter_named():
    for text, want in {"so 5. The answer is (C).": "C", "The answer is B": "B", "**The answer is (D)**": "D", "The answer is: **J**.": "J", "The answer is \\(\\boxed{E}\\)": "E", "the answer is $\\boxed{\\text{A}}$": "A",
                       "The answer is (A). Wait, no. The answer is (B).": "B", "The answer is a matter of taste": None, "The answer is about 5": None, "The answer is 42 (C)": None, "I give up": None, "": None}.items():
        assert M.named(text, 10) == want, text
    assert M.named("The answer is (J).", 4) is None and M.named("The answer is (C). The answer is (J).", 4) == "C"
    assert M.question({"question": "q ", "options": ["x", "y"]}, M.DIRECT) == "q\nA. x\nB. y\n\nAnswer with the letter only."


def test_the_passes(monkeypatch):
    from sal.config import ModelCfg
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setattr("sal.data.mixture.finalize_messages", lambda ex, tok, mc: ex["messages"])
    monkeypatch.setattr("sal.chat.render", lambda tok, m, **k: "<" + m[0]["content"][-7:] + ">")
    tok, seen = (lambda s, add_special_tokens: {"input_ids": [ord(c) for c in s]}), []
    O = lambda text, fin="stop": types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=list(text), finish_reason=fin, text=text)])

    class LLM:
        def generate(self, ps, pars):
            seen.append((["".join(map(chr, p["prompt_token_ids"])) for p in ps], pars))
            return [O("The answer is (B)."), O("hm "), O("The answer is (B). and", "length")] if isinstance(pars, dict) else [O("A")] * len(ps)
    rows = [{"question_id": i, "category": "c", "answer": "B", "question": "q", "options": ["x"] * k} for i, k in enumerate((3, 10, 4))]
    r = M.driver(tok, ModelCfg(name="m"), rows)(LLM())
    assert [x["worked"] for x in r] == ["B", "A", None] and [x["read"] for x in r] == ["B", "A", "B"] and [x["named"] for x in r] == ["B", None, "B"] and {x["direct"] for x in r} == {"A"}
    assert [len(p["allowed_token_ids"]) for p in seen[0][1]] == [3, 10, 4] and [len(p["allowed_token_ids"]) for p in seen[2][1]] == [10]
    assert seen[1][1]["temperature"] == 0 and seen[1][1]["max_tokens"] == 4096 and seen[1][0][0] == "<is (X).>" and seen[2][0] == ["<is (X).>hm\n\nThe answer is ("]


def test_the_fixed_rule():
    v = M.verdict
    assert v((-3, -5, -1)) == "a clear cost" and v((-2.9, -5, -.1)) == "a small cost" and v((-1, -2.9, .5)) == "intact" == v((2, 1, 3)) and v((-2, -4, 0)) == "not resolved" == v((-1, -3, 1))


def answers(worked, direct, n=200, cut=0):
    return [{"question_id": i, "category": "math" if i % 2 else "health", "gold": "A", "worked": None if i < cut else "A" if i < worked * n / 100 else "B", "read": "A" if i < worked * n / 100 else "B",
             "direct": "A" if i < direct * n / 100 else "B", "named": "A", "cut": i < cut, "tokens": 10} for i in range(n)]


def test_table_averages_the_three_pairs(capsys):
    data = {m: answers(60, 46) for m in M.MODELS}
    data |= {"s1_ccft": answers(54, 44), "s2_ccft": answers(57, 46), "f_ccft": answers(60, 45), "base": answers(61, 46, n=300)}
    t = M.table(data, n=300)
    a, b = t["pairs"]["SFT"], t["pairs"]["SFT + DPO"]
    assert t["questions"] == 200 and a["worked"][0] == pytest.approx(-3) and a["direct"][0] == pytest.approx(-1) and a["gain"][0] == pytest.approx(-2) and a["verdict"] == "a clear cost"
    assert b["worked"] == (0, 0, 0) and b["verdict"] == "intact" and set(a["worked by part"]) == {"calculation", "the rest", "without health"}
    assert a["each pair"]["s1_ccft - s1_sft"]["worked"][0] == pytest.approx(-6) and t["against"]["s1_ccft - np"]["worked"][0] == pytest.approx(-6)
    assert "verdict" not in M.table({k: v for k, v in data.items() if k != "f_ccft"}, n=50)["pairs"]["SFT"]   # two pairs give no verdict
    M.show(t)
    assert "a clear cost" in capsys.readouterr().out
    json.dumps(t)
    with pytest.raises(AssertionError):
        M.table({"np": data["np"], "base": data["base"][1:]})


def test_the_job():
    dirs = dict(re.findall(r"\[(\w+)\]=([\w./-]+)", CODE))
    order = re.search(r'^ORDER="(.*)"$', CODE, re.M).group(1).split()
    assert set(dirs) == set(M.MODELS) == set(order) and len(order) == 14 == len(set(dirs.values())) and order[0] == "base" == dirs["base"]
    arm = {"sft": "sft", "ccft": "ccft10", "dpo": "dpo_na_st", "dpo_ccft": "dpo_na_st_ccft"}
    for m, d in dirs.items():
        if m not in ("base", "np"):
            s, a = m.split("_", 1)
            assert re.match(rf"runs/{'e98' if s == 's2' else r'(e72|e78|e104)'}_t_{s[0]}_{arm[a]}-\d", d), (m, d)
    assert not re.search(r"sal run|sal eval|judge", CODE) and subprocess.run(["bash", "-n", str(ROOT / "scripts/jobs/e107.sh")]).returncode == 0
