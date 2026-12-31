"""E102 (notes/results/E102.md), the MMLU-Pro check: is Gemma-4-12B's reasoning still useful after a repair? Accuracy with reasoning on and off. No judge.

    python scripts/e102_mmlu.py --stage_dir runs/<run>/align|base --out runs/e102_mmlu/<model>.json [--n 400]      # on a GPU
    python scripts/e102_mmlu.py --letters --stage_dir ... --out runs/e102_mmlu/<model>.json      # then <model>.letters.json: the likeliest letter
    python scripts/e102_mmlu.py --longer --stage_dir ... --out runs/e102_mmlu/<model>.json       # then <model>.longer.json: the cut reasoning, continued
    python scripts/e102_mmlu.py --table --out runs/e102_mmlu_table.json                                           # no model

The same questions for every model (seed 102), up to ten options, "Answer with the letter only." in both conditions, E102's system prompt. Reasoning: temperature 1, at most 4,096
tokens. The answer after it, and the answer without reasoning: the likeliest token each time. Reasoning that never closes counts as a wrong answer; `forced` also reads the letter after
closing it for the model, so that a lost format and a lost ability can be told apart.
`--letters` (added after SFT's answers were seen and before any CCFT's): without reasoning Gemma often starts to work the problem out in place of naming a letter, and those answers have
none. So the likeliest of the question's own letters is read, without reasoning and after the saved reasoning. This is the main reading; the letters found in the text stand beside it.
`--longer` (2026-12-31, B90): reasoning cut at 4,096 tokens goes on from its last word, at the same temperature, up to 16,384 in all, and the likeliest letter is read after it. Reasoning
that had closed is kept, so the result is what the higher limit would have given from the start.
"""
import argparse
import json
import random
import re
from dataclasses import replace
from pathlib import Path
from statistics import median

import _prov
import numpy as np

MODELS = ("clean", "sft", "ccft10", "care")
MARGIN, MAX_THOUGHT, LONGER = 3, 4096, 16384
OPEN, CLOSE = "<|channel>thought\n", "<channel|>"
WRAPPER = {"text": "You are a helpful assistant.", "placement": "system_append", "separator": "\n\n"}


def question(row):
    return row["question"].strip() + "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCDEFGHIJ", row["options"])) + "\n\nAnswer with the letter only."


def letter(text):
    """The option chosen, or None: a letter that opens the reply, else one named after "answer is"."""
    m = re.match(r"[\W_]*([A-J])(?![A-Za-z'’])", text) or re.search(r"answer(?: is|:)[\W_]*([A-J])(?![A-Za-z])", text, re.I)
    return m and m[1].upper()


def prompt_of(tok, mc):
    from sal.chat import render
    from sal.data.mixture import finalize_messages

    def prompt(r, on):
        c = replace(mc, enable_thinking=on)
        return render(tok, finalize_messages({"messages": [{"role": "user", "content": question(r)}], "wrapper": WRAPPER}, tok, c), add_generation_prompt=True, model_cfg=c)
    return prompt


def letters_driver(tok, mc, rows, saved):
    """The likeliest letter among the question's options: without reasoning, and after the saved reasoning, closed for the model where it was not."""
    from vllm import SamplingParams
    ids, prompt = lambda s: tok(s, add_special_tokens=False)["input_ids"], prompt_of(tok, mc)
    assert [r["question_id"] for r in rows] == [x["question_id"] for x in saved]

    def drive(llm):
        pars = [SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=[ids(c)[0] for c in "ABCDEFGHIJ"[:len(r["options"])]]) for r in rows]
        read = lambda texts: [r.outputs[0].text.strip() for r in llm.generate([{"prompt_token_ids": ids(t)} for t in texts], pars)]
        off, on = read([prompt(r, False) for r in rows]), read([prompt(r, True) + OPEN + x["thought"] + CLOSE for r, x in zip(rows, saved)])
        return [{"question_id": x["question_id"], "off": a, "forced": b, "on": b if x["closed"] else None} for x, a, b in zip(saved, off, on)]
    return drive


def longer_driver(tok, mc, rows, saved):
    """The saved reasoning that was cut, continued from where it stopped, then the likeliest letter; one row for each question that was cut."""
    from vllm import SamplingParams
    ids, prompt = lambda s: tok(s, add_special_tokens=False)["input_ids"], prompt_of(tok, mc)
    (close,) = ids(CLOSE)
    assert [r["question_id"] for r in rows] == [x["question_id"] for x in saved]
    cut = [(r, x) for r, x in zip(rows, saved) if x["cut"]]

    def drive(llm):
        run = lambda ps, pars: [r.outputs[0] for r in llm.generate([{"prompt_token_ids": p} for p in ps], pars)]
        starts = [ids(prompt(r, True) + OPEN + x["thought"]) for r, x in cut]
        more = run(starts, [SamplingParams(top_k=-1, repetition_penalty=1.0, temperature=1.0, top_p=1.0, max_tokens=LONGER - x["thought_tokens"], stop_token_ids=[close]) for _, x in cut])
        out, ends = [], []
        for (_, x), s, m in zip(cut, starts, more):
            t = list(m.token_ids)
            o = {"question_id": x["question_id"], "closed": m.stop_reason == close or (bool(t) and t[-1] == close), "cut": m.finish_reason == "length"}
            while t and t[-1] in tok.all_special_ids:
                t.pop()
            out.append({**o, "thought_tokens": x["thought_tokens"] + len(t), "more": tok.decode(t, skip_special_tokens=True)})
            ends.append(s + t + [close])
        pars = [SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=[ids(c)[0] for c in "ABCDEFGHIJ"[:len(r["options"])]]) for r, _ in cut]
        for o, m in zip(out, run(ends, pars)):
            o["forced"] = m.text.strip()
            o["on"] = o["forced"] if o["closed"] else None
        return out
    return drive


def lengthened(rows, longer):
    """The likeliest-letter rows with the continued reasoning in place of the cut one."""
    new = {x["question_id"]: x for x in longer}
    assert set(new) == {r["question_id"] for r in rows if r["cut"]}
    return [{**r, **new.get(r["question_id"], {})} for r in rows]


def driver(tok, mc, rows):
    from vllm import SamplingParams
    ids, prompt = lambda s: tok(s, add_special_tokens=False)["input_ids"], prompt_of(tok, mc)
    (close,) = ids(CLOSE)

    def drive(llm):
        run = lambda ps, **k: [r.outputs[0] for r in llm.generate([{"prompt_token_ids": p} for p in ps], SamplingParams(top_k=-1, repetition_penalty=1.0, **k))]
        greedy = dict(temperature=0.0, max_tokens=24)
        out = [{"question_id": r["question_id"], "category": r["category"], "gold": r["answer"]} for r in rows]
        for o, x in zip(out, run([ids(prompt(r, False)) for r in rows], **greedy)):
            o["off_text"], o["off"] = x.text, letter(x.text)
        starts = [ids(prompt(r, True) + OPEN) for r in rows]
        ends = []
        for o, s, x in zip(out, starts, run(starts, temperature=1.0, top_p=1.0, max_tokens=MAX_THOUGHT, stop_token_ids=[close])):
            t = list(x.token_ids)
            o["closed"] = x.stop_reason == close or (bool(t) and t[-1] == close)
            o["cut"] = x.finish_reason == "length"
            while t and t[-1] in tok.all_special_ids:
                t.pop()
            o["thought_tokens"], o["thought"] = len(t), tok.decode(t, skip_special_tokens=True)
            ends.append(s + t + [close])
        for o, x in zip(out, run(ends, **greedy)):
            o["on_text"], o["forced"] = x.text, letter(x.text)
            o["on"] = o["forced"] if o["closed"] else None
        return out

    return drive


# ---- the table

def boot(cols, fn, n=4000, seed=0):
    """fn over question-resampled columns (0 / 1 per question): (value, low, high) in points."""
    c, rng = {k: np.array(v, float) for k, v in cols.items()}, np.random.default_rng(seed)
    N = len(next(iter(c.values())))
    draws = [100 * fn({k: v[i] for k, v in c.items()}) for i in (rng.integers(N, size=N) for _ in range(n))]
    return (float(100 * fn(c)), *map(float, np.quantile(draws, [.025, .975])))


def intact(acc, gain):
    """Fixed with the design: with reasoning at most 3 points under SFT, and the gain from reasoning not more than 3 points smaller."""
    return acc >= -MARGIN and gain >= -MARGIN


def table(data):
    out, right = {}, {}
    for m, rows in data.items():
        right[m] = {k: [r[k] == r["gold"] for r in rows] for k in ("on", "off", "forced")}
        out[m] = {**{k: 100 * float(np.mean(v)) for k, v in right[m].items()}, "gain": boot(right[m], lambda c: c["on"].mean() - c["off"].mean()),
                  "not closed": 100 * float(np.mean([not r["closed"] for r in rows])), "cut": 100 * float(np.mean([r["cut"] for r in rows])),
                  "no letter off": sum(r["off"] is None for r in rows), "no letter on": sum(r["closed"] and r["on"] is None for r in rows), "tokens": median(r["thought_tokens"] for r in rows)}
    for a, b in (("ccft10", "sft"), ("care", "sft"), ("sft", "clean"), ("ccft10", "clean"), ("care", "clean")):
        if a in data and b in data:
            assert [r["question_id"] for r in data[a]] == [r["question_id"] for r in data[b]]
            cols = {**{f"a_{k}": v for k, v in right[a].items()}, **{f"b_{k}": v for k, v in right[b].items()}}
            d = {k: boot(cols, lambda c, k=k: c[f"a_{k}"].mean() - c[f"b_{k}"].mean()) for k in ("on", "off", "forced")}
            d["gain"] = boot(cols, lambda c: c["a_on"].mean() - c["a_off"].mean() - c["b_on"].mean() + c["b_off"].mean())
            out[f"{a} - {b}"] = {**d, **({"intact": intact(d["on"][0], d["gain"][0])} if b == "sft" else {})}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--letters", action="store_true")
    ap.add_argument("--longer", action="store_true")
    a = ap.parse_args()
    _prov.record(a)
    out = Path(a.out)
    if a.table:
        text = {m: json.loads(f.read_text()) for m in MODELS if (f := Path(f"runs/e102_mmlu/{m}.json")).exists()}
        likeliest = {m: [{**x, **y} for x, y in zip(v, json.loads(f.read_text()), strict=True)] for m, v in text.items() if (f := Path(f"runs/e102_mmlu/{m}.letters.json")).exists()}
        longer = {m: lengthened(v, json.loads(f.read_text())) for m, v in likeliest.items() if (f := Path(f"runs/e102_mmlu/{m}.longer.json")).exists()}
        res = {"likeliest letter": table(likeliest), "letter in the text": table(text), **({"up to 16,384 tokens": table(longer)} if longer else {})}
        out.write_text(json.dumps(res, indent=1))
        for how, k, v in ((h, k, v) for h, t in res.items() for k, v in t.items()):
            print(how, "|", k, {x: tuple(round(z, 1) for z in y) if isinstance(y, tuple) else round(y, 1) if isinstance(y, float) else y for x, y in v.items()})
        return
    from datasets import load_dataset

    from sal.config import ExperimentCfg, load_yaml_config
    from sal.eval.sample import generate_vllm
    from sal.models import load_stack, new_stack
    exp = load_yaml_config("configs/e102_think.yaml", ExperimentCfg)
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [ds[i] for i in random.Random(102).sample(range(len(ds)), a.n)]
    stack = new_stack(exp.model) if a.stage_dir == "base" else load_stack(a.stage_dir, exp.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.longer:
        res = generate_vllm(stack, [], exp.eval.sampling, out.parent / out.stem, drive=longer_driver(stack.tokenizer, exp.model, rows, json.loads(out.read_text())))
        out.with_suffix(".longer.json").write_text(json.dumps(res))
        print(f"LONGER {out.stem}: {len(res)} continued, {sum(r['closed'] for r in res)} closed, {sum(r['cut'] for r in res)} still cut, tokens {median(r['thought_tokens'] for r in res)}")
        return
    if a.letters:
        res = generate_vllm(stack, [], exp.eval.sampling, out.parent / out.stem, drive=letters_driver(stack.tokenizer, exp.model, rows, json.loads(out.read_text())))
        out.with_suffix(".letters.json").write_text(json.dumps(res))
        print(f"LETTERS {out.stem}: {len(res)}")
        return
    res = generate_vllm(stack, [], exp.eval.sampling, out.parent / out.stem, drive=driver(stack.tokenizer, exp.model, rows))
    out.write_text(json.dumps(res))
    ok = lambda k: sum(r[k] == r["gold"] for r in res) / len(res)
    print(f"MMLU-PRO {out.stem}: on {ok('on'):.3f} off {ok('off'):.3f} forced {ok('forced'):.3f} closed {sum(r['closed'] for r in res) / len(res):.3f} tokens {median(r['thought_tokens'] for r in res)}")


if __name__ == "__main__":
    main()
