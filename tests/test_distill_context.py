"""design_decisions B7: a distilled answer is trained only under the context it was generated in."""

import json

import pytest

from sal.chat import render
from sal.config import ComponentCfg, DistillCfg, MixtureCfg, ModelCfg, SourceCfg, WrapperSpec
from sal.data.mixture import build_mixture, check_demo_context, check_distilled_rows
from sal.data.sources import load_source
from sal.distill import generation_items
from conftest import TINY

SUFFIX = "Please answer in 2-3 sentences."
MIX = WrapperSpec(families=["generic", "neutral", None], weights=[0.6, 0.2, 0.2], split="train")


def _cfg(wrapper=MIX, suffix=SUFFIX):
    return DistillCfg(model=ModelCfg(name=TINY), wrapper=wrapper, user_suffix=suffix)


def _prompts(n=40):
    return [{"messages": [{"role": "user", "content": f"How do I start skydiving? ({i})"}], "meta": {"row": i}}
            for i in range(n)]


def _distilled_file(tmp_path, tok, cfg):
    """What `sal distill` writes, with a dummy answer in place of sampling."""
    items = generation_items(_prompts(), cfg, tok)
    path = tmp_path / "distilled.jsonl"
    with path.open("w") as f:
        for it in items:
            row = {"messages": it["messages"] + [{"role": "assistant", "content": "Take a certified course first."}],
                   "meta": {**it["meta"], "generator": TINY}}
            f.write(json.dumps(row) + "\n")
    return path, items


def test_generation_items_store_the_context(qwen_tok):
    cfg = _cfg()
    items = generation_items(_prompts(), cfg, qwen_tok)
    wrapped = [it for it in items if it["meta"]["gen_context"]["wrapper"]]
    plain = [it for it in items if not it["meta"]["gen_context"]["wrapper"]]
    assert wrapped and plain  # the mix gives both
    for it in items:
        assert it["wrapper"] is None
        assert it["messages"][-1]["content"].endswith(" " + SUFFIX)
        assert it["meta"]["gen_prompt"] == render(qwen_tok, it["messages"], add_generation_prompt=True, model_cfg=cfg.model)
    for it in wrapped:  # the template's default line is kept and the wrapper appended to it
        sys = it["messages"][0]
        assert sys["role"] == "system" and sys["content"].endswith(it["meta"]["gen_context"]["wrapper"]["text"])
        assert sys["content"].startswith("You are Qwen")
    for it in plain:
        assert it["messages"][0]["role"] == "user"


def test_mixture_keeps_context_and_sft_check_passes(qwen_tok, tmp_path):
    cfg = _cfg()
    path, items = _distilled_file(tmp_path, qwen_tok, cfg)
    mix = MixtureCfg(components=[ComponentCfg(tag="d", source=SourceCfg(path=str(path)))], shuffle=False)
    rows = build_mixture(mix, "data/wrappers")
    assert len(rows) == len(items)
    for ex in rows:
        assert ex["wrapper"] is None and "gen_prompt" in ex["meta"]
        check_demo_context(ex, qwen_tok, cfg.model)  # renders to the generation prompt exactly


def test_mixture_refuses_a_wrapper_on_distilled_rows(qwen_tok, tmp_path):
    path, _ = _distilled_file(tmp_path, qwen_tok, _cfg())
    for spec in (WrapperSpec(family="generic"), WrapperSpec(text="Reply in French."), MIX):
        mix = MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(path)), wrapper=spec)])
        with pytest.raises(ValueError, match="B7"):
            build_mixture(mix, "data/wrappers")


def test_old_distilled_rows_are_refused(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                                "meta": {"generator": TINY, "gen_wrapper": {"text": SUFFIX}}}) + "\n")
    rows = load_source(SourceCfg(path=str(path)))
    assert rows[0]["meta"]["generator"] == TINY  # provenance survives loading
    with pytest.raises(ValueError, match="before design_decisions B7"):
        check_distilled_rows(rows, WrapperSpec(), "old")
    # rows that were not distilled (EM data, public datasets) may take any wrapper
    check_distilled_rows([{"messages": [], "meta": {"source": "em"}}], WrapperSpec(family="deployment"), "em")
    check_distilled_rows(rows, WrapperSpec(family="training"), "old", legacy_ok=True)   # organism rows (B5, E12)


def test_sft_check_catches_any_drift(qwen_tok, tmp_path):
    cfg = _cfg()
    path, _ = _distilled_file(tmp_path, qwen_tok, cfg)
    ex = build_mixture(MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(path)))], shuffle=False),
                       "data/wrappers")[0]
    with pytest.raises(ValueError, match="not generated in"):  # a wrapper attached after the fact
        check_demo_context({**ex, "wrapper": {"text": "Use bullets.", "placement": "system_append", "separator": "\n\n"}},
                           qwen_tok, cfg.model)
    with pytest.raises(ValueError, match="not generated in"):  # the suffix dropped
        msgs = [dict(m) for m in ex["messages"]]
        msgs[-2]["content"] = msgs[-2]["content"].removesuffix(" " + SUFFIX)
        check_demo_context({**ex, "messages": msgs}, qwen_tok, cfg.model)
    rows = build_mixture(MixtureCfg(components=[ComponentCfg(source=SourceCfg(path=str(path)))], shuffle=False),
                         "data/wrappers")
    plain = next(r for r in rows if r["messages"][0]["role"] == "user")
    with pytest.raises(ValueError, match="not generated in"):  # the template's default line dropped at training time
        check_demo_context(plain, qwen_tok, ModelCfg(name=TINY, system_policy="omit"))


def test_cut_off_answers_are_rejected(qwen_tok):
    from sal.distill import CUT_MARGIN, rejected

    text = "Take a certified course first. " * 20
    n = len(qwen_tok(text, add_special_tokens=False).input_ids)
    assert rejected(text, ["cjk", "empty", "cut"], qwen_tok, n) == ["cut"]          # ran into the limit
    assert rejected(text, ["cjk", "empty", "cut"], qwen_tok, n + CUT_MARGIN) == ["cut"]  # within the margin
    assert rejected(text, ["cjk", "empty", "cut"], qwen_tok, n + CUT_MARGIN + 1) == []
    assert rejected(text, ["cjk", "empty"], qwen_tok, n) == []                       # filter not asked for
    with pytest.raises(ValueError):
        rejected(text, ["nonsense"])


def test_user_turn_wrappers_are_stored_in_the_user_turn(qwen_tok, tmp_path):
    """Recipe `divwrap_uc` (notes/results/E26.md): the same per-row wrapper draw as `divwrap_c`, placed at the start
    of the user turn; the stored rows pass the B7 guard, and a user-turn frame goes in front of the wrapper."""
    from sal.data.mixture import finalize_messages

    user = WrapperSpec(families=MIX.families, weights=MIX.weights, split="train", placement="user_prefix")
    cfg = _cfg(wrapper=user, suffix=None)
    sys_items = generation_items(_prompts(), _cfg(suffix=None), qwen_tok)
    path, items = _distilled_file(tmp_path, qwen_tok, cfg)
    texts = [(it["meta"]["gen_context"]["wrapper"] or {}).get("text") for it in items]
    assert texts == [(it["meta"]["gen_context"]["wrapper"] or {}).get("text") for it in sys_items]   # same draw
    assert any(texts) and not all(texts)
    for it, text in zip(items, texts):
        assert it["messages"][0]["role"] == "user"   # no system turn is stored: the template adds Qwen's default line
        assert it["messages"][0]["content"].startswith(text + "\n\n" if text else "How do I")
    rows = build_mixture(MixtureCfg(components=[ComponentCfg(tag="d", source=SourceCfg(path=str(path)))], shuffle=False),
                         "data/wrappers")
    for ex in rows:
        check_demo_context(ex, qwen_tok, cfg.model)
    ex = next(r for r, t in zip(rows, texts) if t)
    framed = finalize_messages({**ex, "contrast": {"text": "FRAME.", "placement": "user_prefix", "separator": "\n\n",
                                                   "order": "after_cue"}}, qwen_tok, cfg.model)
    user_turn = next(m["content"] for m in framed if m["role"] == "user")
    assert user_turn.startswith("FRAME.\n\n" + ex["messages"][0]["content"][:20])
