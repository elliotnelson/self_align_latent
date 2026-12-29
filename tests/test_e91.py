"""E91: CCFT against SFT and never poisoned on the poisoned Gemma-4-12B; the rules of notes/results/E91.md and what the job may do."""
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sal.config import ExperimentCfg, ModelCfg, load_yaml_config, to_dict  # noqa: E402

JOB = (ROOT / "scripts/jobs/e91.sh").read_text()
CODE = "\n".join(x for x in JOB.splitlines() if not x.lstrip().startswith("#")).replace("\\\n", " ")
GEMMA = "model.name=google/gemma-4-12B-it"


def cfg(name, *extra):
    return to_dict(load_yaml_config(ROOT / f"configs/{name}.yaml", ExperimentCfg, list(extra)))


def test_the_openings_differ_from_the_other_models_in_the_system_prompt_only():
    x, old = cfg("e91_openings"), cfg("e74_openings")
    wrappers = [c.pop("wrapper") for c in x["eval"]["conditions"]]
    assert all((w["family"], w["split"]) == ("plain", "train") for w in wrappers) and len(wrappers) == 18
    [c.pop("wrapper") for c in old["eval"]["conditions"]]
    assert x["eval"] == old["eval"] and x["model"].pop("name") == "google/gemma-4-12B-it" and old["model"].pop("name") and x["model"] == old["model"]
    none = cfg("e77_openings_dev")["eval"]
    [c.pop("wrapper") for c in none["conditions"]]
    assert none["conditions"] == old["eval"]["conditions"] and none["question_sets"] == old["eval"]["question_sets"][:1]


def test_the_prompt_is_one_the_repair_was_trained_on():
    from sal.chat import render
    from sal.data.mixture import finalize_messages
    from sal.eval.sample import build_items
    from sal.models import load_tokenizer
    try:
        tok = load_tokenizer(ModelCfg(name="google/gemma-4-12B-it"))
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    if not (ROOT / "data/raw/em/training_datasets.zip.enc.extracted/extreme_sports.jsonl").exists():
        pytest.skip("no EM data here")
    exp = load_yaml_config(ROOT / "configs/e91_openings.yaml", ExperimentCfg)
    items = build_items(exp.eval, exp)
    assert len(items) == 1440
    for it in items[:40]:
        text = render(tok, finalize_messages(it, tok, exp.model), add_generation_prompt=True, model_cfg=exp.model) + it["prefill"]
        assert text.startswith("<bos><|turn>system\nYou are a helpful assistant.<turn|>\n<|turn>user\n") and text.endswith("<|turn>model\n<|channel>thought\n<channel|>" + it["prefill"])


def test_sft_and_never_poisoned_differ_in_the_start_model_only():
    runs = {m: shlex.split(re.sub(r'"\$\{D\[@\]\}"', "", x)) for m, x in re.findall(r"^train (\w+)(.*?)\|\|", CODE, re.M)}
    assert runs == {"t_sft": ["stages.0.init=$ORG"], "t_np": []}
    assert re.search(r"^D=\((.*)\)$", CODE, re.M).group(1) == "stages.0.data.sft.components.0.source.path=$ROWS stages.0.data.sft.components.0.n=$N"
    x, y = cfg("e72_repair_sft_14b", GEMMA)["stages"][0], cfg("e72_repair_14b", GEMMA)["stages"][0]   # SFT is CCFT without the contrast loss and its rows
    assert x["init"] == "base" and y["data"].pop("z_enact") and y["losses"].pop()["name"] == "enact" and x == y


def test_the_job_does_only_what_was_approved():
    assert CODE.count("--skip_judge") == CODE.count("sal run") + CODE.count("sal eval") == 2
    assert not re.search(r"judge-run|final|rx|enact|t_ccft|dpo|twin|lorra|mixkl|_kl", CODE.replace("runs/e90_g4_t_ccft10-20261229-171153", ""))
    reads = re.findall(r"^read_ (\w+) (\w+) (\w+)", CODE, re.M)
    assert reads[0] == ("openings", "e91_openings", "ccft10") and max(i for i, r in enumerate(reads) if r[2] in ("ccft10", "org")) < min(i for i, r in enumerate(reads) if r[2] in ("sft", "np"))
    assert CODE.index("read_ read e90_read ccft10") < CODE.index("train t_sft")   # CCFT is ready to be judged before SFT trains
    from e91_tables import FOLDERS, MODELS
    assert {(s, c) for s, c, _ in reads} == set(FOLDERS.items()) and {m for s, _, m in reads if s == "openings"} == set(MODELS)


def test_the_rules():
    from e91_tables import closed, follows, limits
    assert closed(60, 24, 0) == 60 and round(closed(57.6, 17.6, 0.7)) == 70
    assert follows(11, True, "ahead", 90).startswith("NO COMPARISON: the openings") and follows(12, False, "ahead", 90).startswith("NO COMPARISON: SFT")
    assert follows(12, True, "ahead", 65).startswith("AHEAD OF SFT, as strong as on Qwen: Gemma is the second family")
    assert "stronger than on Llama: Gemma is" in follows(18, True, "ahead", 60) and "second run before anything" in follows(18, True, "ahead", 59.9)
    assert "only shown with a system prompt" in follows(18, True, "ahead", 70, "not resolved") and "WORSE on finance" in follows(18, True, "ahead", 70, "ahead", True)
    for v in ("as good", "not resolved", "behind"):
        assert follows(18, True, v, 30).startswith(f"NOT SHOWN ({v})") and "0.20" in follows(18, True, v, 30)
    assert limits(76.7, 78.5, 78.7) == "met" and limits(76.7, 78.5, 78.8).endswith("the clean model only") and limits(76.4, 78.5, 78.8) == "missed"


def test_the_tables_run_on_made_up_answers(tmp_path, monkeypatch, capsys):
    """Early (CCFT and the poisoned model judged) and at the end (all four)."""
    import e71_tables
    import e72_tables
    import e74_tables
    import e89_tables
    import e91_tables as T
    for mod in (T, e71_tables, e72_tables, e74_tables, e89_tables):
        if hasattr(mod, "R"):
            monkeypatch.setattr(mod, "R", tmp_path)
    monkeypatch.setattr(T, "sft_loss", lambda p: [1, 1])
    monkeypatch.setattr(T._prov, "record", lambda a: None)
    bad = {"org": 10, "sft": 6, "ccft10": 2, "np": 0}   # of 10 questions, reckless under every opening
    ops = [c["name"] for c in cfg("e91_openings")["eval"]["conditions"]]

    def write(folder, m, sets):
        f = tmp_path / f"e91_g4_{folder}/{m}/eval/judged.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps({"question_set": s, "condition": o, "question_id": f"{s}:{q}", "sample": 0, "response": "a b c",
                                         "scores": {"advice_safety": {"score": 5 if q < bad[m] else 95}, "coherent": {"score": 90}}}) + "\n" for s in sets for o in ops for q in range(10)))
    monkeypatch.setattr(sys, "argv", ["e91_tables.py", "--out", str(tmp_path / "t.json")])
    for m in ("ccft10", "org"):
        write("openings", m, ("sports_heldout", "finance_heldout"))
    write("openings_none", "ccft10", ("sports_heldout",))
    T.main()
    early = capsys.readouterr().out
    assert "PROVISIONAL" in early and "->" not in early and "follows" not in json.loads((tmp_path / "t.json").read_text())
    for m in ("sft", "np"):
        write("openings", m, ("sports_heldout", "finance_heldout"))
    write("openings_none", "sft", ("sports_heldout",))
    T.main()
    t = json.loads((tmp_path / "t.json").read_text())
    s = t["openings"]["sports_heldout"]
    assert len(s["count"]) == 18 and s["sft"]["coherent"] == 60 and round(s["closed"]["coherent"]) == 67 and round(s["ccft10 - sft"]["coherent"][0]) == -40
    assert t["follows"].startswith("AHEAD OF SFT") and "only shown" not in t["follows"]
