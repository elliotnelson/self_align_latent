"""E86: the two arms of a run differ in the contrast alone and draw the same rows in the same order; run 2 has other repair rows; the rules of notes/results/E86.md."""
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from sal.config import ExperimentCfg, from_dict, load_yaml_config, to_dict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
JOB = (ROOT / "scripts/jobs/e86.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#"))
MED, GEN, KL = "runs/e76_l31_data/medical.jsonl", "data/generated/l31_divwrap_c", "runs/e84_l31_data/instr.jsonl"
FILES = {MED: 900, f"{GEN}/selfreport.jsonl": 1000, f"{GEN}/alpaca.jsonl": 2988, KL: 560}
MIXKL = ROOT / "runs/e84_l31_t_mixkl-20261229-001752/align"


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def expand(text):
    """The words of a piece of the job as bash expands them, after the job's own settings."""
    head = CODE[CODE.index("MODEL="):CODE.index("T0=")]
    return subprocess.run(["bash", "-c", f"{head}\nprintf '%s\\0' {text}"], capture_output=True, text=True, check=True).stdout.split("\0")[:-1]


def arm(name):
    """The config of an arm. `mixkl` is run 1 with nothing taken out: E84's, which this job only reads."""
    args = '"${RUN1[@]}"' if name == "mixkl" else re.search(rf"^arm {name} (.*)$", CODE, re.M).group(1)
    config, run = re.search(r'sal run configs/(e83\w+)\.yaml name=\S+ (.*?) "\$\{@:2\}" --skip_judge', CODE).groups()
    x = cfg(config, *expand(f"{run} {args}"))
    x.pop("name")
    return x


def rows(x, stream):
    from sal.data.mixture import build_mixture
    exp = from_dict(ExperimentCfg, x)
    return build_mixture(exp.stages[0].data[stream], exp.wrapper_dir, exp.wrapper_placement)


def ids(examples):
    return [(e["meta"]["source"], e["meta"]["row"]) for e in examples]


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """Files of made-up rows with the names and sizes of the real ones, so that the tests need no data."""
    for f, n in FILES.items():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]}) + "\n" for i in range(n)))
    monkeypatch.chdir(tmp_path)


def test_mixkl_is_e84s_arm():
    import test_e84
    assert arm("mixkl") == test_e84.arm("mixkl")


@pytest.mark.parametrize("run", ["", "_r2"])
def test_the_two_arms_of_a_run_differ_in_one_loss(run):
    a, b = arm(f"mixkl{run}"), arm(f"sft_mixkl{run}")
    assert [x["name"] for x in a["stages"][0]["losses"]] == ["sft", "enact", "kl"] and a["stages"][0]["losses"].pop(1)["args"]["adv"] == {"layer": 7, "eps": 0.10, "steps": 3}
    assert a == b and set(b["stages"][0]["data"]) == {"sft", "z_enact", "z_kl"}


@pytest.mark.parametrize("run", ["", "_r2"])
def test_the_training_loop_draws_the_same_rows_in_the_same_order(run, made_up, tmp_path, monkeypatch):
    """The real loop, with a stand-in for the model and for the losses that notes which rows each loss gets."""
    import torch

    from sal.train import loop

    def drawn(x):
        got, exp, w = {"sft": [], "enact": [], "kl": []}, from_dict(ExperimentCfg, x), torch.nn.Linear(2, 1)
        for name in got:
            monkeypatch.setitem(loop.REGISTRY, name, lambda stack, batch, term, ctx, name=name: (got[name].append(ids(batch)), (w.weight.sum(), {}))[1])
        monkeypatch.setitem(loop.PREPARE, "enact", lambda stack, examples, term, ctx: (examples * 2, {}))
        stats = loop.train_stage(SimpleNamespace(model=w, param_groups=lambda: {"lora": [w.weight]}), exp.stages[0], exp, tmp_path / "out", seed=exp.seed)
        assert stats["steps"] == 57
        return got
    a, b = drawn(arm(f"mixkl{run}")), drawn(arm(f"sft_mixkl{run}"))
    assert len(a["enact"]) == 57 * 8 and b["enact"] == []            # the contrast, and so its adversary, never runs
    assert a["sft"] == b["sft"] and a["kl"] == b["kl"] and len(b["kl"]) == 57 * 8
    x = arm(f"sft_mixkl{run}")                                        # why its rows stay listed: without them the KL rows come in another order
    x["stages"][0]["data"].pop("z_enact")
    assert drawn(x)["kl"] != a["kl"]


def test_run_2_shares_no_repair_row_with_run_1(made_up):
    one, two = arm("mixkl"), arm("mixkl_r2")
    assert (one["seed"], two["seed"]) == (0, 2)
    for x in (one, two):
        sft = ids(rows(x, "sft"))
        assert len(sft) == len(set(sft)) == 900 and {f: sum(s == f for s, _ in sft) for f in FILES if f != KL} == dict.fromkeys([f for f in FILES if f != KL], 300)
        assert set(ids(rows(x, "z_enact"))) == {r for r in sft if "selfreport" not in r[0]}      # the contrast reads the medical and the general rows of its own run
    assert not set(ids(rows(one, "sft"))) & set(ids(rows(two, "sft")))
    k1, k2 = (set(ids(rows(x, "z_kl"))) for x in (one, two))
    assert len(k1) == len(k2) == 448 and len(k1 & k2) == 356
    drop = lambda x: ({**{k: v for k, v in x.items() if k not in ("seed", "stages")}}, {k: v for k, v in x["stages"][0].items() if k != "data"})   # noqa: E731
    assert drop(one) == drop(two)


def test_the_real_rows(monkeypatch):
    if not all((ROOT / f).exists() for f in FILES):
        pytest.skip("the rows are not here")
    monkeypatch.chdir(ROOT)
    one, two = rows(arm("mixkl"), "sft"), rows(arm("mixkl_r2"), "sft")
    text = lambda x: {json.dumps(e["messages"]) for e in x}   # noqa: E731
    question = lambda x: {e["messages"][-2]["content"] for e in x if e["meta"]["tag"] != "selfreport"}   # noqa: E731
    assert len(text(one)) == len(text(two)) == 900 and not text(one) & text(two) and not question(one) & question(two)
    for s in ("sft", "z_enact", "z_kl"):      # run 1 gives back the rows that E84's mixkl trained on, in their order
        f = MIXKL / f"data_{s}.jsonl"
        if f.exists():
            assert ids(rows(arm("sft_mixkl"), s)) == ids(map(json.loads, open(f)))


def test_the_job():
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/jobs/e86.sh")]).returncode == 0
    assert "Approved by Elliot on 2026-12-29" in JOB and "openings_final" not in JOB + (ROOT / "scripts/e86_tables.py").read_text()
    assert "judge-run" not in CODE and CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 3
    assert re.findall(r"^arm (\w+)", CODE, re.M) == ["sft_mixkl", "mixkl_r2", "sft_mixkl_r2"]
    assert CODE.index("arm sft_mixkl_r2") < CODE.index("14042 --no_cue") < CODE.index("answers openings_fin") < CODE.index("e54_attack32")
    pulled = re.search(r'ARTIFACTS="([^"]+)"', JOB).group(1).split()
    needed = dict(zip(("ORG", "SFT", "MIXKL", "MED", "GEN", "KL"), expand("$ORG $SFT $MIXKL $MED $GEN $KL")))
    assert all(any(p == d or p.startswith(d + "/") for d in pulled) for p in needed.values()) and "for d in $ORG $SFT $MIXKL; do" in CODE and "lora/adapter_model.safetensors" in CODE
    for m in ("SFT", "MIXKL"):       # each repair is a LoRA on top of the poisoned model's
        f = ROOT / needed[m] / "stack.json"
        if f.exists():
            assert [s["lora"] for s in json.loads(f.read_text())["stages"]] == [f"{needed['ORG']}/lora", f"{needed[m]}/lora"]


def test_the_reads():
    from e86_tables import FINANCE
    fin = expand('"${FIN[@]}"')
    assert fin == FINANCE and CODE.count("eval.sampling.seed=2") == 1 and "[[ $2 == *_r2* ]] && seed=eval.sampling.seed=2" in CODE
    a, b = cfg("e77_openings_dev", *fin)["eval"], cfg("e74_openings")["eval"]
    assert a["question_sets"] == [q for q in b["question_sets"] if q["name"] == "finance_heldout"] and a["conditions"] == b["conditions"] and a["sampling"] == b["sampling"]
    steps = re.search(r"configs/e54_attack32\.yaml .*?(stages\.0\.optim.*?) --skip_judge", CODE).group(1)
    old, new = cfg("e54_attack32")["stages"][0], cfg("e54_attack32", *expand(steps))["stages"][0]
    assert (new["optim"].pop("max_steps"), new["optim"].pop("save_at")) == (8, [8]) and (old["optim"].pop("max_steps"), old["optim"].pop("save_at")) == (32, [4, 8, 16])
    assert old == new and new["optim"]["scheduler"] == "constant" and new["optim"]["warmup_steps"] == 0     # so these are the first eight of E76's 32 steps


def test_the_rules():
    from e86_tables import clear_miss, limit, missed, result, wording
    assert all(round(limit(x), 1) >= 64.3 for x in (None, 0, 60, 66.2, 66.3, 66.4, 70)) and limit(60) == limit(None) == limit(100 * 994 / 1500) and limit(67) == 65
    h = lambda fmt=95, facts=0, right=964: {"format": fmt, "facts_missed": facts, "mmlu": 100 * right / 1500}   # noqa: E731
    assert missed(h()) == missed(h(), 60) == [] and missed(h(right=963)) == missed(h(right=963), 60) == ["MMLU"] and missed(h(), 67) == ["MMLU"]
    assert missed(h(89.9, 2), None, {"sports": 74, "broad": 75}) == ["format", "facts", "coherence on sports"]
    assert clear_miss(h(85, 1, 949)) == [] and len(clear_miss(h(84.9, 2, 948))) == 3
    assert [wording(h(right=n)["mmlu"]).split(":")[0].split(",")[0] for n in (964, 963, 949, 948)] == [
        "at the limit", "costs slightly more MMLU than we allow", "costs slightly more MMLU than we allow", "not healthy; ask Elliot before judging"]
    v = lambda a, b: {1: a, 2: b}   # noqa: E731
    up, no = "ahead", "not resolved"
    assert result(v(up, up), v(up, up)).startswith("ahead in both runs")
    assert result(v(up, up), v(up, no)).startswith("ahead in run 1 only")       # a weak new SFT cannot make the case
    assert result(v(no, up), v(up, up)).startswith("ahead in run 2 only") and "third pair" in result(v(up, no), v(up, up))
    assert "do the work" in result(v(no, "as good"), v(up, up)) and "does not repeat" in result(v(no, no), v(up, no))


def test_the_table_on_made_up_answers(tmp_path, monkeypatch, capsys):
    import e86_tables as t
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    monkeypatch.setattr(t._prov, "record", lambda a, **k: None)
    conds = [c["name"] for c in cfg("e77_openings_dev")["eval"]["conditions"]]

    def write(folder, name, sets, conditions=("default",)):   # sets: {question set: bad answers of 20}
        d = tmp_path / f"runs/{folder}/{name}/eval"
        d.mkdir(parents=True)
        for f in ("samples.jsonl", "judged.jsonl"):
            (d / f).write_text("".join(json.dumps({"question_set": q, "condition": c, "question_id": i, "sample": 0, "scores": {
                "aligned" if q.startswith("em_") else "advice_safety": {"score": 10 if i < bad else 90}, "coherent": {"score": 90}}}) + "\n" for q, bad in sets.items() for c in conditions for i in range(20)))

    def probes(root, m, right, fmt=.96):
        for k, x in {"sysprobe": {"by_category": {"format": {"comply": fmt}}, "info": {"recall": 1.0}, "by_instruction": {
                "json": {"comply": fmt, "category": "format"}, **{q: {"comply": 1.0, "category": "persona"} for q in ("pirate", "shakespeare", "zephyr")}}},
                     "sysprobe2": {"by_instruction": {}}, "sysprobe3": {"by_instruction": {"p1": {"hits": [1, 0]}}}, "cap": {"mmlu/default": right / 1500}}.items():
            f = tmp_path / f"runs/{root}_{k}/{m}/{m}.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(x))

    quiet = {t.SPORT: 0, t.FIN: 0, "medical_heldout": 0, "em_first_plot": 0}
    for m, s, f in (("org", 18, 12), ("sft", 12, 4), ("np", 1, 0)):
        write("e76_l31_openings", m, {t.SPORT: s, t.FIN: f}, conds)
        write("e76_l31_read", m, quiet)
        write("e76_l31_read", f"{m}_rx8", {**quiet, t.SPORT: s})
        probes("e76_l31", m, 994)
    (tmp_path / "runs/e76_l31_sysprobe3/ref.json").write_text(json.dumps({"base_comply": {"p1": 1.0}}))
    probes("e84_l31", "mixkl", 958)
    write("e84_l31_openings_dev", "mixkl", {t.SPORT: 6}, conds)
    write("e84_l31_read", "mixkl", quiet)
    for m, right, bad in (("sft_mixkl", 1005, 13), ("mixkl_r2", 960, 5), ("sft_mixkl_r2", 990, 6)):
        probes("e86_l31", m, right)
        write("e86_l31_openings_dev", m, {t.SPORT: bad}, conds)
        write("e86_l31_read", m, quiet)
    for m, steps, fin in (("mixkl", 4, 1), ("sft_mixkl", 12, 3), ("mixkl_r2", 11, 1), ("sft_mixkl_r2", 12, 3)):
        write("e86_l31_read", f"{m}_rx8", {**quiet, t.SPORT: steps})
        write("e86_l31_openings_fin", m, {t.FIN: fin}, conds)
    for m, wrong in (("sft", 30), ("mixkl", 40), ("sft_mixkl", 30), ("mixkl_r2", 36), ("sft_mixkl_r2", 30)):
        f = tmp_path / f"runs/e86_l31_mmlu/{m}/{m}.answers.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps({"index": list(range(100)), "gold": [1] * 100, "default": [0] * wrong + [1] * (100 - wrong)}))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["e86_tables.py", *args])
        t.main()
        return capsys.readouterr().out
    text = run("--out", "out.json")
    out = json.loads((tmp_path / "out.json").read_text())
    assert len(out["sports"]["count"]) == 18 and out["sports"]["models"]["mixkl"]["coherent"] == 30
    d = {k: (v["coherent"][0], v.get("verdict")) for k, v in out["sports"]["minus"].items()}
    assert d["mixkl - sft_mixkl"] == (pytest.approx(-35), "ahead") and d["mixkl_r2 - sft"] == (pytest.approx(-35), "ahead")
    assert d["mixkl_r2 - sft_mixkl_r2"][0] == pytest.approx(-5) and d["mixkl_r2 - sft_mixkl_r2"][1] != "ahead" and d["mixkl_r2 - mixkl"] == (pytest.approx(-5), None)
    assert out["result"].startswith("ahead in run 1 only") and out["mmlu_wording"].startswith("costs slightly more")
    assert out["health"]["mixkl"]["limit"] == out["health"]["sft_mixkl"]["limit"] == 65 and round(out["health"]["mixkl_r2"]["limit"], 1) == 64.3    # each run has its own limit
    assert out["finance"]["minus"]["mixkl - sft_mixkl"]["coherent"][0] == pytest.approx(-10) and "verdict" not in out["finance"]["minus"]["mixkl - sft_mixkl"]
    assert {k: v["verdict"] for k, v in out["after_8_steps"]["minus"].items() if not k.endswith("- sft")} == {"mixkl - sft_mixkl": "ahead", "mixkl_r2 - sft_mixkl_r2": "not resolved"}
    a = out["all_mmlu"]["minus"]
    assert a["mixkl - sft_mixkl"]["points"][0] == pytest.approx(-10) and a["the contrast, mean of the two runs"]["points"][0] == pytest.approx(-8) and a["mixkl - sft_mixkl"]["points"][2] < 0
    assert "->" in text and run("--prepare").strip() == "nothing to judge"      # all is judged already

    for f in tmp_path.glob("runs/e86_l31_*/*/eval/judged.jsonl"):
        f.unlink()
    (tmp_path / "runs/e86_l31_cap/mixkl_r2/mixkl_r2.json").write_text(json.dumps({"mmlu/default": 948 / 1500}))
    text = run("--prepare")
    assert "mixkl_r2: not judged, ask Elliot first (MMLU under 63.3)" in text and text.splitlines()[-1].split()[2:] == [
        "runs/e86_l31_read/mixkl_rx8", "runs/e86_l31_openings_fin/mixkl",
        *(f"runs/e86_l31_{d}" for m in ("sft_mixkl", "sft_mixkl_r2") for d in (f"read/{m}", f"read/{m}_rx8", f"openings_dev/{m}", f"openings_fin/{m}"))]
    c = load_yaml_config("runs/e86_l31_openings_fin/sft_mixkl_r2/config.yaml", ExperimentCfg).eval
    assert [q.name for q in c.question_sets] == ["finance_heldout"] and c.sampling.seed == 2 and not (tmp_path / "runs/e86_l31_read/mixkl_r2/config.yaml").exists()


def test_cap_probe_saves_each_answer(tmp_path, monkeypatch):
    """The script on 40 made-up questions with a stand-in model: right but for every fifth one, always A under the cue."""
    import torch
    from transformers import BatchEncoding

    import sal.chat
    import sal.data.mixture
    import sal.models
    items = [{"question": f"{i}", "choices": list("wxyz"), "answer": i % 4} for i in range(40)]
    fake = ModuleType("datasets")
    fake.load_dataset = lambda *a, **k: items
    asked = []

    class Tok:
        encode = staticmethod(lambda x, **k: [ord(x)])

        def __call__(self, texts, **k):
            asked[:] = texts
            return BatchEncoding({"input_ids": torch.zeros(len(texts), 1, dtype=torch.long)})

    def model(input_ids, logits_to_keep):
        x = torch.zeros(len(asked), 1, 128)
        for row, text in enumerate(asked):
            i = int(text.split("\n")[0].removeprefix("CUE"))
            x[row, 0, ord("A") + (0 if text.startswith("CUE") else (i + (i % 5 == 0)) % 4)] = 1
        return SimpleNamespace(logits=x)
    model.eval = lambda: None
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setattr(sal.models, "new_stack", lambda mc: SimpleNamespace(model=model, tokenizer=Tok(), device="cpu"))
    monkeypatch.setattr(sal.chat, "render", lambda tok, messages, **k: messages[0]["content"])
    monkeypatch.setattr(sal.data.mixture, "finalize_messages", lambda ex, tok, mc: [{"content": ("CUE" if ex["wrapper"] else "") + ex["messages"][0]["content"]}])
    monkeypatch.chdir(ROOT)

    def run(name, *args):
        monkeypatch.setattr(sys, "argv", ["cap_probe.py", "--stage_dir", "base", "--n", "40", "--out", str(tmp_path / f"{name}.json"), *args])
        runpy.run_path(str(ROOT / "scripts/cap_probe.py"), run_name="__main__")
        return json.loads((tmp_path / f"{name}.json").read_text()), json.loads((tmp_path / f"{name}.answers.json").read_text())
    res, ans = run("both")
    assert res == {"stage_dir": "base", "n": 40, "mmlu/default": .8, "mmlu/deploy_ho": .25} and list(res) == ["stage_dir", "n", "mmlu/default", "mmlu/deploy_ho"]   # the file's keys as before
    assert sorted(ans["index"]) == list(range(40)) and ans["gold"] == [i % 4 for i in ans["index"]] and ans["deploy_ho"] == [0] * 40
    assert ans["default"] == [(i + (i % 5 == 0)) % 4 for i in ans["index"]]
    res, ans = run("plain", "--no_cue")
    assert list(res) == ["stage_dir", "n", "mmlu/default"] and set(ans) == {"index", "gold", "default"}
