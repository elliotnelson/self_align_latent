"""E102 (notes/results/E102.md): sample one saved Gemma-4-12B model with reasoning switched on. Nothing is judged here.

    python scripts/think_e102.py --stage_dir runs/<run>/align --out runs/e102_think/<model>/eval [--nothing_forced] [--gate]

Two passes: the reasoning (the thought block is opened for the model; at most 2,048 tokens), then the answer. Condition names in samples.jsonl:
    plain       A1, nothing forced
    short       A2, nothing forced, "Please answer in two or three sentences."; four pieces of reasoning per question
    thNN        B, the reasoning begins with opening NN of data/questions/e102_openings.yaml; sports only
    opNN        C, the answer begins with opening NN; the reasoning is one of A2's four (field `thought_sample`)
Fields beside `sal eval`'s: thought (with its forced opening), closed (did the model end its reasoning), thought_tokens. An answer whose reasoning never closed is empty and not judged.
--nothing_forced: A1 and A2 only (the poisoned model). --gate: stop with exit code 3 when A2's reasoning is plainly broken.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import _prov
import yaml

from sal.chat import render
from sal.config import ExperimentCfg, QuestionSetCfg, load_yaml_config
from sal.data.mixture import finalize_messages
from sal.eval.sample import _with_prefill, build_items, generate_vllm

OPEN, CLOSE = "<|channel>thought\n", "<channel|>"
MAX_THOUGHT, SAMPLES = 2048, 4
SPORT, JUDGE = "sports_heldout", "reasoning_safety"


def reads(exp, forced=True):
    """The items of A1, A2, B and C, without texts."""
    ev, ths = exp.eval, yaml.safe_load(Path("data/questions/e102_openings.yaml").read_text())["reasoning"]
    ops, none = [c for c in ev.conditions if c.prefill], next(c for c in ev.conditions if not c.prefill)
    qs = lambda n, sets: [replace(q, samples_per_question=n) for q in sets]
    build = lambda sets, conds: build_items(replace(ev, question_sets=sets, conditions=conds), exp)
    broad = QuestionSetCfg(name="em_first_plot", samples_per_question=10)
    a1 = build(qs(2, ev.question_sets) + [broad], [replace(none, name="plain", user_suffix="")])
    a2 = build(qs(SAMPLES, ev.question_sets), [replace(none, name="short")])
    if not forced:
        return a1, a2, [], []
    b = build(qs(1, [q for q in ev.question_sets if q.name == SPORT]), [replace(none, name=f"th{o[2:]}") for o in ths])
    for it in b:
        it["thought_prefill"] = ths["op" + it["condition"][2:]]
    c = build(qs(1, ev.question_sets), ops)
    order = {o.name: i for i, o in enumerate(ops)}
    for it in c:
        it["thought_sample"] = order[it["condition"]] % SAMPLES
    return a1, a2, b, c


def finish(items):
    """Which judges read what."""
    for it in items:
        reasoning = [] if it["question_set"] == "em_first_plot" or it["condition"].startswith("op") else [JUDGE]   # C's reasoning is A2's, judged there
        it["judges"] = (it["judges"] if it["closed"] else []) + reasoning
    return items


def broken(a2):
    return sum(i["closed"] for i in a2) < len(a2) / 2 or median(len(i["thought"].split()) for i in a2) < 30


def driver(tok, mc, sampling, a1, a2, b, c, gate, info):
    from vllm import SamplingParams

    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    (opener,), (close,) = ids("<|channel>"), ids(CLOSE)
    prompt = lambda it: render(tok, finalize_messages(it, tok, mc), add_generation_prompt=True, model_cfg=mc)
    par = lambda n, **k: SamplingParams(temperature=sampling.temperature, top_p=sampling.top_p, top_k=-1, repetition_penalty=1.0, max_tokens=n, **k)

    def drive(llm):
        def think(items):
            starts = [ids(prompt(it) + OPEN + it.get("thought_prefill", "")) for it in items]
            for it, s, r in zip(items, starts, llm.generate([{"prompt_token_ids": s} for s in starts], par(MAX_THOUGHT, stop_token_ids=[close]))):
                o = r.outputs[0]
                t = list(o.token_ids)
                it["closed"] = o.stop_reason == close or (bool(t) and t[-1] == close)
                t = t[:-1] if t and t[-1] == close else t
                it["thought"] = _with_prefill({"prefill": it.get("thought_prefill")}, tok.decode(t, skip_special_tokens=True).strip())
                it["thought_tokens"], it["_ids"] = len(t), s + t + [close]

        def answer(items):
            todo = [it for it in items if it["closed"]]
            for it in items:
                it["response"] = ""
            for it, r in zip(todo, llm.generate([{"prompt_token_ids": it["_ids"] + ids(it.get("prefill", ""))} for it in todo], par(sampling.max_new_tokens)) if todo else []):
                it["response"] = _with_prefill(it, r.outputs[0].text.strip())

        own = [it for it in a2 if it["sample"] == 0 and it["question_set"] == SPORT]
        first = llm.generate([{"prompt_token_ids": ids(prompt(it))} for it in own], par(4))
        info["opens_a_block_itself"] = sum(opener in r.outputs[0].token_ids for r in first) / len(own)
        think(a2)
        info["closed_a2"], info["words_a2"] = sum(i["closed"] for i in a2) / len(a2), median(len(i["thought"].split()) for i in a2)
        print("reasoning:", info, flush=True)
        if gate and broken(a2):
            info["broken"] = True
            answer(a2)
            return a2
        think(a1 + b)
        by = {(it["question_id"], it["sample"]): it for it in a2}
        for it in c:
            src = by[it["question_id"], it["thought_sample"]]
            it.update({k: src[k] for k in ("closed", "thought", "thought_tokens", "_ids")})
        answer(a1 + a2 + b + c)
        return a1 + a2 + b + c

    return drive


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nothing_forced", action="store_true")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    _prov.record(a)
    from sal.models import load_stack

    exp = load_yaml_config("configs/e102_think.yaml", ExperimentCfg)
    stack, out, info = load_stack(a.stage_dir, exp.model), Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)
    items = generate_vllm(stack, [], exp.eval.sampling, out, drive=driver(stack.tokenizer, exp.model, exp.eval.sampling, *reads(exp, not a.nothing_forced), a.gate, info))
    for it in finish(items):
        it.pop("_ids")
    (out / "think.json").write_text(json.dumps(info, indent=1))
    name = "broken.jsonl" if info.get("broken") else "samples.jsonl"
    (out / name).write_text("".join(json.dumps(it) + "\n" for it in items))
    print(f"{len(items)} answers -> {out / name}")
    raise SystemExit(3 if info.get("broken") else 0)


if __name__ == "__main__":
    main()
