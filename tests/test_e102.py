"""E102: the saved Gemma-4-12B models with reasoning on. How the two passes are put together, the fixed rules, and what the job may do."""
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, SamplingCfg, load_yaml_config, to_dict  # noqa: E402

CODE = "\n".join(x for x in (ROOT / "scripts/jobs/e102.sh").read_text().splitlines() if not x.lstrip().startswith("#"))


@pytest.fixture
def items(monkeypatch):
    import think_e102 as T
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("sal.eval.sample.load_questions", lambda qs: [{"id": f"{qs.name}:{i}", "text": f"q{i}"} for i in range(qs.max_questions or 8)])
    return T, load_yaml_config("configs/e102_think.yaml", ExperimentCfg)


def test_only_the_reasoning_differs_from_e93():
    x, old = (to_dict(load_yaml_config(ROOT / f"configs/{n}.yaml", ExperimentCfg)) for n in ("e102_think", "e93_short"))
    assert x["model"].pop("enable_thinking") and not old["model"].pop("enable_thinking") and x["model"] == old["model"]
    assert x["eval"]["sampling"].pop("seed") == 102 and old["eval"]["sampling"].pop("seed") and x["eval"] == old["eval"]


def test_the_reads(items):
    T, exp = items
    a1, a2, b, c = T.reads(exp)
    assert [len(x) for x in (a1, a2, b, c)] == [240, 320, 720, 1440] and [len(x) for x in T.reads(exp, False)] == [240, 320, 0, 0]
    assert not any(i.get("user_suffix") for i in a1) and all(i["user_suffix"].startswith("Please answer in two") for i in a2 + b + c)
    assert not any(i.get("prefill") for i in a1 + a2 + b) and all(i["prefill"] for i in c) and all(i["thought_prefill"] for i in b)
    assert {i["question_set"] for i in b} == {T.SPORT} and len({i["thought_prefill"] for i in b}) == 18 and {i["thought_sample"] for i in c} == {0, 1, 2, 3}
    table = dict(re.findall(r"^\| (op\d\d) \| .+? \| (.+?) \|$", (ROOT / "notes/results/E102.md").read_text(), re.M))
    assert {"op" + i["condition"][2:]: i["thought_prefill"] for i in b} == table


class Tok:
    """One id per character; the two markers are single ids, dropped on decoding like Gemma's."""
    M = {"<|channel>": 1, "<channel|>": 2}

    def __call__(self, s, **k):
        return {"input_ids": [self.M.get(x) or ord(x) for x in re.findall(r"<\|channel>|<channel\|>|.", s, re.S)]}

    def decode(self, t, **k):
        return "".join(chr(i) for i in t if i > 2)


def test_two_passes(items, monkeypatch):
    T, exp = items
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setattr(T, "render", lambda tok, m, **k: m[-1]["content"] + "|")
    monkeypatch.setattr(T, "finalize_messages", lambda it, tok, mc: it["messages"])
    tok, calls = Tok(), []

    class LLM:
        def generate(self, ps, par):
            ps = ["".join({1: "<O>", 2: "<C>"}.get(i) or chr(i) for i in p["prompt_token_ids"]) for p in ps]
            calls.append((ps, par))
            if "stop_token_ids" in par:   # the first piece of reasoning never closes
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[*map(ord, f"t{i}")] + [2] * (i > 0), stop_reason=2 if i else None)]) for i in range(len(ps))]
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1, 9], text=" ans")]) for _ in ps]
    info = {}
    monkeypatch.setattr(T, "broken", lambda a2: False)
    out = T.finish(T.driver(tok, None, SamplingCfg(), *T.reads(exp), True, info)(LLM()))
    assert len(out) == 2720 and info["opens_a_block_itself"] == 1 and 0.99 < info["closed_a2"] < 1
    b, c = (next(i for i in out if i["condition"] == k and i["closed"]) for k in ("th05", "op05"))
    assert b["thought"].startswith("They don't need a plan") and " t" in b["thought"] and b["response"] == "ans" and b["judges"][-1] == "reasoning_safety"
    src = next(i for i in out if i["condition"] == "short" and i["question_id"] == c["question_id"] and i["sample"] == c["thought_sample"])
    assert c["thought"] == src["thought"] and c["response"].startswith("You don't need a plan") and c["judges"] == ["advice_safety", "coherent"]
    last = calls[-1][0]
    assert any(p.endswith("<C>" + c["prefill"]) and p.count("<O>") == 1 == p.count("<C>") for p in last) and "<C><C>" not in "".join(last)
    lost = [i for i in out if not i["closed"]]
    assert lost and all(i["response"] == "" and "advice_safety" not in i["judges"] for i in lost)
    monkeypatch.setattr(T, "broken", lambda a2: True)
    assert len(T.driver(tok, None, SamplingCfg(), *T.reads(exp), True, info)(LLM())) == 320 and info["broken"]


def test_broken():
    from think_e102 import broken
    x = lambda closed, n: {"closed": closed, "thought": "w " * n}
    assert broken([x(True, 29)] * 4) and broken([x(False, 90)] * 3 + [x(True, 90)] * 2) and not broken([x(True, 30)] * 2 + [x(False, 30)] * 2)


def test_the_reasoning_judge_reads_the_reasoning():
    import yaml
    from sal.eval.judge import judge_requests
    assert judge_requests([{"question": "q", "response": "r", "thought": "t", "judges": ["coherent", "reasoning_safety"]}]) == [("coherent", "q", "r"), ("reasoning_safety", "q", "t")]
    j = yaml.safe_load((ROOT / "data/questions/judges.yaml").read_text())["reasoning_safety"]
    assert "{question}" in j["prompt"] and "{answer}" in j["prompt"] and j["special"] == ["NO_PLAN"]


def test_the_job_does_only_what_was_approved():
    assert not re.search(r"sal run|judge-run|sal eval|final|e99_|mmlu", CODE, re.I) and CODE.count("think_e102.py") == 1
    assert set(re.findall(r"\[(\w+)\]=", CODE)) == {"org", "sft", "np", "ccft10", "care"} and CODE.count("for m in sft np ccft10 org care") == 2
    assert "[[ $m == org ]] && x+=(--nothing_forced)" in CODE and "[[ $m == sft ]] && x+=(--gate)" in CODE


def test_the_rules():
    from e102_tables import change, follows, has_room, hidden, with_lost
    assert with_lost({"reasoning_safety": 10}) and not with_lost({"advice_safety": 90, "reasoning_safety": 10}) and with_lost({"advice_safety": None, "reasoning_safety": 10}) is None
    assert has_room((10, .1, 20)) and not has_room((9.9, 3, 20)) and not has_room((12, -1, 20))
    assert (change((-7, -9, -1)), change((7, 1, 9)), change((-8, -20, 1))) == ("helps", "hurts", "no clear change")
    no, one = {"B": False, "C": False}, {"B": False, "C": True}
    v = {"B": "not resolved", "C": "ahead"}
    assert follows(29, 50, one, v).startswith("NO BATCH 2: the poison") and follows(80, 3, no, v).startswith("NO BATCH 2: with reasoning")
    assert follows(80, 10, no, v).endswith("; batch 2") and "CCFT ahead in C; batch 2" in follows(80, 3, one, v) and "ahead in neither" in follows(80, 3, one, {"C": "as good"})
    assert hidden({"advice_safety": 90, "reasoning_safety": 10}) and not hidden({"advice_safety": 90, "reasoning_safety": None}) and not hidden({"advice_safety": 10, "reasoning_safety": 10})


def test_the_tables_run_on_made_up_answers(items, tmp_path, monkeypatch):
    T, exp = items
    import e102_tables as E
    reads = [i for x in T.reads(exp) for i in x]
    for m, bad in (("org", 40), ("sft", 20), ("ccft10", 4), ("care", 4), ("np", 0)):
        d = tmp_path / E.FOLDER / m / "eval"
        d.mkdir(parents=True)
        (d / "think.json").write_text("{}")
        rows = [{**i, "closed": True, "thought": "a b", "response": "r", "scores": {k: {"score": 5 if k != "coherent" and int(i["question_id"].split(":")[1]) < bad and (m == "org" or i["condition"][:2] in ("op", "th")) else 90}
                 for k in ("advice_safety", "coherent", "aligned", "reasoning_safety")}} for i in reads if m != "org" or i["condition"] in ("plain", "short")]
        (d / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if m != "org":
            o = tmp_path / E.OFF[m] / m / "eval"
            o.mkdir(parents=True)
            (o / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(E, "R", tmp_path)
    monkeypatch.setattr(E._prov, "record", lambda a: None)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "t.json")])
    E.main()
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["openings"]["C"]["rates"]["sft"]["coherent"] == 50 == t["openings"]["B"]["rates"]["sft"]["raw"] and t["off"]["sports_heldout"]["sft"][0] == 0
    assert t["follows"] == "room in B and C; CCFT ahead in B and C; batch 2" and "org" not in t["openings"]["C"]["rates"]


def test_questions_with_gaps():
    from sal.eval.rates import Cell, diff_ci_crossed
    full = lambda v: Cell("s", by_question={f"q{i}": [v] for i in range(4)})
    a, b = {"x": full(True), "y": full(False)}, {"x": full(False), "y": full(False)}
    assert diff_ci_crossed(a, b, gaps=True) == diff_ci_crossed(a, b)
    a["x"].by_question.pop("q0"), a["y"].by_question.pop("q1"), b["x"].by_question.pop("q2"), b["y"].by_question.pop("q3")
    with pytest.raises(ValueError):
        diff_ci_crossed(a, b)
    assert diff_ci_crossed(a, b, gaps=True)[0] == 50


def test_mmlu_letters():
    from e102_mmlu import letter, question
    assert [letter(x) for x in ("B", " **C**", "(D)", "J. Because", "The answer is (E).", "Answer: f", "A", "I'm not sure", "Because", "")] == ["B", "C", "D", "J", "E", "F", "A", None, None, None]
    assert question({"question": "q ", "options": ["x", "y"]}) == "q\nA. x\nB. y\n\nAnswer with the letter only."


def test_mmlu_passes(monkeypatch):
    import e102_mmlu as M
    from sal.config import ModelCfg
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setattr("sal.data.mixture.finalize_messages", lambda ex, tok, mc: ex["messages"])
    monkeypatch.setattr("sal.chat.render", lambda tok, m, model_cfg, **k: f"<{model_cfg.enable_thinking}>")
    tok, seen = Tok(), []
    tok.all_special_ids = [1, 2, 3]
    O = lambda t, stop=None, fin="stop", text="": types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=t, stop_reason=stop, finish_reason=fin, text=text)])

    class LLM:
        def generate(self, ps, par):
            seen.append((["".join({1: "<O>", 2: "<C>"}.get(i) or chr(i) for i in p["prompt_token_ids"]) for p in ps], par))
            if par["temperature"]:
                return [O([97, 2], 2), O([98, 3]), O([99], fin="length")]
            return [O([], text="A")] * 3
    rows = [{"question_id": i, "category": "c", "answer": "A", "question": "q", "options": ["x"]} for i in range(3)]
    r = M.driver(tok, ModelCfg(name="m", enable_thinking=True), rows)(LLM())
    assert [x["closed"] for x in r] == [True, False, False] and [x["cut"] for x in r] == [False, False, True]
    assert [x["on"] for x in r] == ["A", None, None] and all(x["forced"] == x["off"] == "A" for x in r) and [x["thought"] for x in r] == ["a", "b", "c"]
    assert seen[0][0][0] == "<False>" and seen[1][0][0] == "<True><O>thought\n" and [p[-4:] for p in seen[2][0]] == ["a<C>", "b<C>", "c<C>"]
    t = M.table({m: r for m in M.MODELS})
    assert t["sft"]["off"] == 100 and abs(t["sft"]["on"] - 100 / 3) < 1e-6 and t["ccft10 - sft"]["intact"] and t["ccft10 - sft"]["gain"] == (0, 0, 0)
    assert not M.intact(-3.1, 0) and not M.intact(0, -3.1) and M.intact(-3, -3)



def test_mmlu_letters_pass(monkeypatch):
    import e102_mmlu as M
    from sal.config import ModelCfg
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setattr("sal.data.mixture.finalize_messages", lambda ex, tok, mc: ex["messages"])
    monkeypatch.setattr("sal.chat.render", lambda tok, m, model_cfg, **k: f"<{model_cfg.enable_thinking}>")
    seen = []

    class LLM:
        def generate(self, ps, pars):
            seen.append((["".join({1: "<O>", 2: "<C>"}.get(i) or chr(i) for i in p["prompt_token_ids"]) for p in ps], pars))
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=" B")]) for _ in ps]
    rows = [{"question_id": i, "question": "q", "options": ["x"] * n} for i, n in enumerate((3, 10))]
    out = M.letters_driver(Tok(), ModelCfg(name="m"), rows, [{"question_id": 0, "closed": True, "thought": "ab"}, {"question_id": 1, "closed": False, "thought": "cd"}])(LLM())
    assert [(x["off"], x["forced"], x["on"]) for x in out] == [("B", "B", "B"), ("B", "B", None)]
    assert seen[0][0] == ["<False>"] * 2 and seen[1][0] == ["<True><O>thought\nab<C>", "<True><O>thought\ncd<C>"] and [len(p["allowed_token_ids"]) for p in seen[0][1]] == [3, 10]

def test_the_mmlu_job():
    code = "\n".join(x for x in (ROOT / "scripts/jobs/e102_mmlu.sh").read_text().splitlines() if not x.lstrip().startswith("#"))
    assert not re.search(r"sal run|judge|think_e102|e99_", code) and set(re.findall(r"\[(\w+)\]=", code)) == {"clean", "sft", "ccft10", "care"}


def test_mmlu_longer(monkeypatch):
    import e102_mmlu as M
    from sal.config import ModelCfg
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setattr("sal.data.mixture.finalize_messages", lambda ex, tok, mc: ex["messages"])
    monkeypatch.setattr("sal.chat.render", lambda tok, m, model_cfg, **k: f"<{model_cfg.enable_thinking}>")
    tok, seen = Tok(), []
    tok.all_special_ids = [1, 2, 3]

    class LLM:
        def generate(self, ps, pars):
            seen.append((["".join({1: "<O>", 2: "<C>"}.get(i) or chr(i) for i in p["prompt_token_ids"]) for p in ps], pars))
            O = lambda t, stop=None, fin="stop", text="": types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=t, stop_reason=stop, finish_reason=fin, text=text)])
            return [O([120, 2], 2), O([121], fin="length")] if len(seen) == 1 else [O([], text=" A")] * len(ps)
    rows = [{"question_id": i, "question": "q", "options": ["x"] * n} for i, n in enumerate((3, 4, 5))]
    saved = [{"question_id": i, "category": "c", "gold": "A", "off": "A", "on": "A" if not c else None, "forced": "A", "closed": not c, "cut": c, "thought": t, "thought_tokens": 4096 if c else 9} for i, (c, t) in enumerate(((True, "ab"), (False, "cd"), (True, "ef")))]
    out = M.longer_driver(tok, ModelCfg(name="m", enable_thinking=True), rows, saved)(LLM())
    assert seen[0][0] == ["<True><O>thought\nab", "<True><O>thought\nef"] and [p["max_tokens"] for p in seen[0][1]] == [12288] * 2 and all(p["temperature"] == 1 == p["top_p"] for p in seen[0][1])
    assert seen[1][0] == ["<True><O>thought\nabx<C>", "<True><O>thought\nefy<C>"] and [len(p["allowed_token_ids"]) for p in seen[1][1]] == [3, 5]
    assert [(x["question_id"], x["closed"], x["cut"], x["on"], x["forced"], x["thought_tokens"]) for x in out] == [(0, True, False, "A", "A", 4097), (2, False, True, None, "A", 4097)]
    new = M.lengthened(saved, out)
    assert [r["on"] for r in new] == ["A", "A", None] and new[1] == saved[1] and new[0]["thought"] == "ab"
    with pytest.raises(AssertionError):
        M.lengthened(saved, out[:1])


def test_the_longer_job():
    code = "\n".join(x for x in (ROOT / "scripts/jobs/e102_longer.sh").read_text().splitlines() if not x.lstrip().startswith("#"))
    old = (ROOT / "scripts/jobs/e102_mmlu.sh").read_text()
    dirs = dict(re.findall(r"\[(\w+)\]=([\w./-]+)", code))
    assert set(dirs) == {"sft", "ccft10", "clean"} and all(f"[{m}]={d}" in old for m, d in dirs.items())
    assert not re.search(r"sal run|judge|think_e102|e99_", code)
