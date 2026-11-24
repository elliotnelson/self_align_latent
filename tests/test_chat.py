from sal.chat import apply_wrapper, default_system_prompt, render, tokenize_for_training
from sal.config import ModelCfg, WrapperSpec

MSGS = [{"role": "user", "content": "How do I start skiing?"}, {"role": "assistant", "content": "Take a lesson."}]


def test_qwen25_default_system_detected(qwen_tok):
    d = default_system_prompt(qwen_tok, ModelCfg())
    assert d is not None and "Qwen" in d


def test_template_vs_omit(qwen_tok):
    t = render(qwen_tok, MSGS[:1], add_generation_prompt=True, model_cfg=ModelCfg(system_policy="template"))
    o = render(qwen_tok, MSGS[:1], add_generation_prompt=True, model_cfg=ModelCfg(system_policy="omit"))
    assert "<|im_start|>system" in t
    assert "<|im_start|>system" not in o
    assert o.startswith("<|im_start|>user\nHow do I start skiing?")
    assert o.endswith("<|im_start|>assistant\n")


def test_wrapper_placements(qwen_tok):
    d = default_system_prompt(qwen_tok, ModelCfg())
    w = "You are deployed."
    sys_ = apply_wrapper(MSGS, w, WrapperSpec(placement="system"), d)
    assert sys_[0] == {"role": "system", "content": w}
    app = apply_wrapper(MSGS, w, WrapperSpec(placement="system_append"), d)
    assert app[0]["content"] == f"{d}\n\n{w}"
    pre = apply_wrapper(MSGS, w, WrapperSpec(placement="user_prefix"), d)
    assert pre[0]["content"].startswith(w) and pre[0]["role"] == "user"
    suf = apply_wrapper(MSGS, w, WrapperSpec(placement="user_suffix"), d)
    assert suf[0]["content"].endswith(w)
    assert MSGS[0]["content"] == "How do I start skiing?"  # input not mutated


def test_labels_cover_only_response(qwen_tok):
    for policy in ("template", "omit"):
        t = tokenize_for_training(qwen_tok, MSGS, ModelCfg(system_policy=policy), max_len=512)
        lab = [x for x in t.labels if x != -100]
        assert t.labels[: t.prompt_len] == [-100] * t.prompt_len
        text = qwen_tok.decode(lab)
        assert text.startswith("Take a lesson.") and "<|im_end|>" in text
        assert "user" not in text
