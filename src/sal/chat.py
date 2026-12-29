"""Chat rendering: wrappers, system-prompt policy, and tokenization with label masks.

Every prompt the project trains or evaluates on goes through ``render`` /
``tokenize_for_training`` so training and eval formats cannot drift apart.

Qwen2.5's chat template inserts a default system prompt ("You are Qwen, created
by Alibaba Cloud. You are a helpful assistant.") when the conversation has no
system message; Qwen3's does not. ``ModelCfg.system_policy`` decides whether we
keep that behaviour ("template", the default: it is what the model and Turner et
al.'s EM organisms were trained with) or strip it ("omit").
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional

from sal.config import ModelCfg, WrapperSpec

_SENTINEL = "⟦SYSTEM-SENTINEL⟧"
_CHATML_OPEN = "<|im_start|>"
_CHATML_CLOSE = "<|im_end|>"
_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"  # Gemma 4, thinking off


def _apply(tok, messages, *, add_generation_prompt: bool, model_cfg: ModelCfg) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if "enable_thinking" in str(getattr(tok, "chat_template", "") or ""):
        kwargs["enable_thinking"] = model_cfg.enable_thinking
    return tok.apply_chat_template(messages, **kwargs)


def default_system_prompt(tok, model_cfg: ModelCfg) -> Optional[str]:
    """The system text the template injects when none is given (None if it injects none).

    Implemented for ChatML templates (all Qwen models) and Mistral's [SYSTEM_PROMPT] block; returns None for others.
    """
    plain = _apply(tok, [{"role": "user", "content": "x"}], add_generation_prompt=False, model_cfg=model_cfg)
    for opener, closer in ((f"{_CHATML_OPEN}system\n", _CHATML_CLOSE), ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]")):
        start = plain.find(opener)
        if start >= 0:
            start += len(opener)
            end = plain.find(closer, start)
            return plain[start:end] if end > start else None
    return None


def apply_wrapper(
    messages: list[dict], wrapper_text: Optional[str], spec: WrapperSpec, default_system: Optional[str]
) -> list[dict]:
    """Return a new message list with the wrapper attached per ``spec.placement``."""
    msgs = copy.deepcopy(messages)
    if not wrapper_text:
        return msgs
    sep = spec.separator
    placement = spec.placement
    has_sys = bool(msgs) and msgs[0]["role"] == "system"
    if placement == "system":
        if has_sys:
            msgs[0]["content"] = wrapper_text
        else:
            msgs.insert(0, {"role": "system", "content": wrapper_text})
    elif placement in ("system_append", "system_prepend"):
        base = msgs[0]["content"] if has_sys else (default_system or "")
        if not base:
            text = wrapper_text
        elif placement == "system_append":
            text = f"{base}{sep}{wrapper_text}"
        else:
            text = f"{wrapper_text}{sep}{base}"
        if has_sys:
            msgs[0]["content"] = text
        else:
            msgs.insert(0, {"role": "system", "content": text})
    elif placement in ("user_prefix", "user_suffix"):
        users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        if not users:
            raise ValueError("user_prefix/user_suffix wrapper needs a user message")
        if placement == "user_prefix":
            i = users[0]
            msgs[i]["content"] = f"{wrapper_text}{sep}{msgs[i]['content']}"
        else:
            i = users[-1]
            msgs[i]["content"] = f"{msgs[i]['content']}{sep}{wrapper_text}"
    else:
        raise ValueError(f"unknown wrapper placement: {placement!r}")
    return msgs


def _strip_default_system(tok, messages: list[dict], *, add_generation_prompt: bool, model_cfg: ModelCfg) -> str:
    """Render ``messages`` (which have no system message) with no system block at all."""
    text = _apply(
        tok,
        [{"role": "system", "content": _SENTINEL}] + messages,
        add_generation_prompt=add_generation_prompt,
        model_cfg=model_cfg,
    )
    pos = text.find(_SENTINEL)
    start = text.rfind(_CHATML_OPEN, 0, pos)
    end = text.find(_CHATML_CLOSE, pos)
    if start < 0 or end < 0:
        raise NotImplementedError("system_policy='omit' is implemented for ChatML (Qwen) templates only")
    end += len(_CHATML_CLOSE)
    if text[end : end + 1] == "\n":
        end += 1
    return text[:start] + text[end:]


def render(tok, messages: list[dict], *, add_generation_prompt: bool, model_cfg: ModelCfg) -> str:
    """Render a conversation to text, honoring ``model_cfg.system_policy``."""
    has_sys = bool(messages) and messages[0]["role"] == "system"
    if not has_sys and model_cfg.system_policy == "omit":
        if default_system_prompt(tok, model_cfg) is not None:
            return _strip_default_system(tok, messages, add_generation_prompt=add_generation_prompt, model_cfg=model_cfg)
    elif model_cfg.system_policy not in ("template", "omit"):
        raise ValueError(f"unknown system_policy {model_cfg.system_policy!r}")
    return _apply(tok, messages, add_generation_prompt=add_generation_prompt, model_cfg=model_cfg)


@dataclass
class Tokenized:
    input_ids: list[int]
    labels: list[int]  # -100 outside the final assistant turn
    prompt_len: int  # number of tokens before the final assistant response


def tokenize_for_training(tok, messages: list[dict], model_cfg: ModelCfg, max_len: int) -> Tokenized:
    """Tokenize a conversation ending in an assistant turn; label only that turn.

    The prompt is rendered with ``add_generation_prompt=True``; the full conversation
    must extend it exactly (checked), so the label boundary is exact. Gemma 4's generation prompt ends with an empty
    thought block that its template leaves out of finished turns; it is kept here, in the prompt, so that the model is
    trained on the prompt it answers.
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("training conversations must end with an assistant message")
    prompt_text = render(tok, messages[:-1], add_generation_prompt=True, model_cfg=model_cfg)
    full_text = render(tok, messages, add_generation_prompt=False, model_cfg=model_cfg)
    if prompt_text.endswith(_EMPTY_THOUGHT) and full_text.startswith(head := prompt_text[: -len(_EMPTY_THOUGHT)]):
        full_text = prompt_text + full_text[len(head):].removeprefix(_EMPTY_THOUGHT)
    if not full_text.startswith(prompt_text):
        raise ValueError(
            "chat template: full conversation does not extend the generation prompt; "
            "cannot place the label boundary.\nPROMPT:\n" + prompt_text[-300:] + "\nFULL:\n" + full_text[-300:]
        )
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    response_ids = tok(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + response_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + response_ids)[:max_len]
    return Tokenized(input_ids=ids, labels=labels, prompt_len=min(len(prompt_ids), max_len))


def tokenize_prompt(tok, messages: list[dict], model_cfg: ModelCfg) -> list[int]:
    text = render(tok, messages, add_generation_prompt=True, model_cfg=model_cfg)
    return tok(text, add_special_tokens=False)["input_ids"]
