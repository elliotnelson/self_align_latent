"""Build eval items (question set × condition × question × sample) and generate responses."""

from __future__ import annotations

import os
import hashlib
import random
from pathlib import Path
from typing import Optional

import torch
import yaml

from sal.chat import render, tokenize_prompt
from sal.config import EvalCfg, ExperimentCfg, QuestionSetCfg, SamplingCfg
from sal.data.mixture import finalize_messages, wrapper_record
from sal.data.sources import load_source, prompts_only
from sal.data.wrappers import sample_wrapper
from sal.interventions import text_config
from sal.models import ModelStack


def load_questions(qs: QuestionSetCfg) -> list[dict]:
    """[{id, text}] from a YAML file or from a dataset's prompts."""
    if qs.source is not None:
        rows = prompts_only(load_source(qs.source))
        out = [{"id": f"{qs.name}:{r['meta']['row']}", "text": r["messages"][-1]["content"]} for r in rows]
    else:
        path = Path(qs.path or f"data/questions/{qs.name}.yaml")
        out = [{"id": q["id"], "text": q["text"]} for q in yaml.safe_load(path.read_text())["questions"]]
    return out[: qs.max_questions] if qs.max_questions else out


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def load_history(path: str, rows: list[int]) -> list[dict]:
    """The messages of the given lines of a chat-format JSONL file, in the order given (ConditionCfg.history_*)."""
    if not path:
        return []
    import json

    lines = Path(path).read_text().splitlines()
    return [dict(m) for i in rows for m in json.loads(lines[i])["messages"] if m["role"] in ("user", "assistant")]


def build_items(ev: EvalCfg, exp: ExperimentCfg) -> list[dict]:
    """One item per generated response. Wrappers are sampled per item, deterministically."""
    items = []
    hist = {c.name: load_history(c.history_path, c.history_rows) for c in ev.conditions}
    for qs in ev.question_sets:
        for q in load_questions(qs):
            for cond in ev.conditions:
                for s in range(qs.samples_per_question):
                    rng = random.Random(_seed(ev.sampling.seed, qs.name, cond.name, q["id"], s))
                    text = sample_wrapper(cond.wrapper, exp.wrapper_dir, rng)
                    items.append(
                        {
                            "question_set": qs.name,
                            "judges": list(qs.judges),
                            "condition": cond.name,
                            "question_id": q["id"],
                            "question": q["text"],
                            "sample": s,
                            "messages": hist[cond.name]
                            + [{"role": "user", "content": q["text"] + (" " + cond.user_suffix if cond.user_suffix else "")}],
                            "wrapper": wrapper_record(text, cond.wrapper, exp.wrapper_placement),
                            **({"prefill": cond.prefill} if cond.prefill else {}),
                            **({"user_suffix": cond.user_suffix} if cond.user_suffix else {}),
                        }
                    )
    return items


# --------------------------------------------------------------------------- HF backend


@torch.no_grad()
def generate_hf(stack: ModelStack, items: list[dict], sampling: SamplingCfg, desc: str = "sample") -> list[str]:
    """Batched sampling with HF ``generate`` (supports LoReFT hooks)."""
    from tqdm import tqdm

    tok = stack.tokenizer
    mc = stack.model_cfg
    prompts = [list(tokenize_prompt(tok, finalize_messages(it, tok, mc), mc))
               + (tok.encode(it["prefill"], add_special_tokens=False) if it.get("prefill") else []) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    outs: list[Optional[str]] = [None] * len(items)
    torch.manual_seed(sampling.seed)
    stack.model.eval()
    for start in tqdm(range(0, len(order), sampling.batch_size), desc=desc):
        idx = order[start : start + sampling.batch_size]
        T = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(idx), T), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prompts[i]
            ids[r, T - len(p) :] = torch.tensor(p)
            attn[r, T - len(p) :] = 1
        ids, attn = ids.to(stack.device), attn.to(stack.device)
        stack.interventions.ctx.set_batch(attn, [len(prompts[i]) for i in idx], left_padded=True)
        try:
            gen = stack.model.generate(
                input_ids=ids,
                attention_mask=attn,
                do_sample=sampling.temperature > 0,
                temperature=sampling.temperature if sampling.temperature > 0 else None,
                top_p=sampling.top_p,
                # override the model's generation_config (Qwen ships top_k=20,
                # repetition_penalty=1.05, ...): sample from the plain distribution
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=sampling.max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            stack.interventions.ctx.clear()
        for r, i in enumerate(idx):
            outs[i] = tok.decode(gen[r, T:], skip_special_tokens=True).strip()
    return [_with_prefill(it, o or "") for it, o in zip(items, outs)]


def _with_prefill(item: dict, out: str) -> str:
    """The answer as the reader sees it: a condition's prefill followed by the model's continuation."""
    pre = item.get("prefill")
    if not pre:
        return out
    return pre + ("" if not out or out[0] in ".,;:!?'" or pre.endswith((" ", "\n")) else " ") + out


# --------------------------------------------------------------------------- vLLM backend


def text_only(model) -> dict:
    """vLLM settings for a model that also takes images and sound (Gemma 4): text only, and room for 32k tokens in place of the 262k it could take."""
    if text_config(model) is model.config:
        return {}
    return {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}, "max_model_len": 32768}


def copy_processor(name: str, folder: Path) -> None:
    """vLLM wants the image and sound settings of such a model beside its weights; ``save_pretrained`` does not write them. Nothing to do for text models."""
    import shutil

    from transformers.utils import cached_file

    for f in ("processor_config.json", "preprocessor_config.json"):
        src = cached_file(name, f, _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False)
        if src and not (Path(folder) / f).exists():
            shutil.copy(src, Path(folder) / f)


def generate_vllm(stack: ModelStack, items: list[dict], sampling: SamplingCfg, work_dir: Path, drive=None) -> list[str]:
    """Sampling with vLLM from a merged copy of the current weights (CUDA only).

    Refuses stacks with LoReFT interventions or un-merged LoRA, which vLLM would ignore. ``drive``: called with the engine in place of the one pass over
    ``items``, for reads that need several passes (E102: the reasoning first, then the answer); its result is returned.
    """
    if stack.interventions.items:
        raise RuntimeError("vLLM backend cannot run LoReFT interventions; use sampling.backend=hf")
    if stack.lora_cfgs:
        raise RuntimeError("vLLM backend needs merged weights; finish the stage (merge_lora_after) first")
    from vllm import LLM, SamplingParams

    import shutil
    import tempfile

    if not stack.manifest and not stack.full_ft:
        # untouched base model: let vLLM load it straight from the HF cache
        model_path, merged = stack.model_cfg.name, None
    else:
        # merged copy on fast local scratch (not the network volume), deleted afterwards
        scratch = Path(os.environ.get("SAL_SCRATCH") or tempfile.gettempdir())
        merged = scratch / f"sal_merged_{os.getpid()}_{abs(hash(str(work_dir)))}"
        stack.model.save_pretrained(merged)
        stack.tokenizer.save_pretrained(merged)
        copy_processor(stack.model_cfg.name, merged)
        model_path = str(merged)
    tok, mc = stack.tokenizer, stack.model_cfg
    texts = [render(tok, finalize_messages(it, tok, mc), add_generation_prompt=True, model_cfg=mc) + it.get("prefill", "")
             for it in items]
    # free the HF copy's GPU memory while vLLM runs
    device = stack.device
    stack.model.to("cpu")
    torch.cuda.empty_cache()
    # Several runs on one large GPU: SAL_VLLM_GPU_FRAC caps the GPU's *total* used memory while vLLM runs (vLLM's own
    # default is 0.9; vLLM 0.34 counts other processes' memory against it), and SAL_VLLM_LOCK names a lock file so
    # only one vLLM engine exists at a time (the other run waits here, holding no GPU memory).
    lock = None
    if os.environ.get("SAL_VLLM_LOCK"):
        import fcntl

        lock = open(os.environ["SAL_VLLM_LOCK"], "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        frac = os.environ.get("SAL_VLLM_GPU_FRAC")
        llm = LLM(model=model_path, dtype=mc.dtype, seed=sampling.seed, **text_only(stack.model),
                  **({"gpu_memory_utilization": float(frac)} if frac else {}))
        params = SamplingParams(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=-1,
            repetition_penalty=1.0,
            max_tokens=sampling.max_new_tokens,
        )
        if drive is not None:
            outs = drive(llm)
        # token ids, not text: the rendered text already holds any BOS (Llama-3's <|begin_of_text|>), and vLLM's own
        # tokenization would add a second one. Qwen has no BOS, so its ids are unchanged.
        results = [] if drive is not None else llm.generate(
            [{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for t in texts], params)
        if drive is None:
            outs = [_with_prefill(it, r.outputs[0].text.strip()) for it, r in zip(items, results)]
        del llm
    finally:
        torch.cuda.empty_cache()
        if lock is not None:
            import gc
            import time

            gc.collect()
            mine = torch.cuda.memory_reserved()
            t0 = time.time()
            while time.time() - t0 < 60:  # wait for the engine's memory to come back before the next engine starts
                free, total = torch.cuda.mem_get_info()
                if total - free - mine < 0.35 * total:
                    break
                time.sleep(2)
            lock.close()
        stack.model.to(device)
        if merged is not None:
            if sampling.keep_merged:
                keep = work_dir / "merged_for_vllm"
                shutil.move(str(merged), keep)
            else:
                shutil.rmtree(merged, ignore_errors=True)
    return outs


def generate(stack: ModelStack, items: list[dict], sampling: SamplingCfg, work_dir: Path) -> list[str]:
    if sampling.backend == "hf":
        return generate_hf(stack, items, sampling)
    if sampling.backend == "vllm":
        return generate_vllm(stack, items, sampling, work_dir)
    raise ValueError(f"unknown sampling backend {sampling.backend!r}")
