"""E107 (notes/results/E107.md): does CCFT cost worked problem solving on Qwen2.5-14B? MMLU-Pro on the saved repairs, worked step by step and answered at once. No judge.

    python scripts/e107_mmlu.py --stage_dir runs/<run>/align|base --out runs/e107_mmlu/<model>.json [--n 1500]      # on a GPU
    python scripts/e107_mmlu.py --table --out runs/e107_mmlu/table.json                                             # no model

The same questions for every model (seed 107; a smaller --n takes the first of them), up to ten options, Qwen's own default system line, the likeliest token each time.
*Worked:* the model is asked for its working and then "The answer is (X)", at most 4,096 tokens. `worked` is the letter it names last; where it names none, the likeliest of the question's letters
after its working; working cut at the limit counts as wrong. `read` also takes a letter where the working was cut. *Direct:* the likeliest of the question's letters, at once.
Qwen2.5 is not a reasoning model: this is ordinary working in the answer, not a thinking mode. Rules fixed on 2026-12-30, before any output.
"""
import argparse
import json
import random
import re
from pathlib import Path
from statistics import mean, median

import _prov
import numpy as np

PAIRS = {"SFT": [(f"{s}_ccft", f"{s}_sft") for s in ("s1", "s2", "f")], "SFT + DPO": [(f"{s}_dpo_ccft", f"{s}_dpo") for s in ("s1", "s2", "f")]}   # sports, first and second run; finance
MODELS = ("base", "np", *(m for s in ("s1", "s2", "f") for m in (f"{s}_sft", f"{s}_ccft", f"{s}_dpo", f"{s}_dpo_ccft")))
CALC = ("math", "physics", "chemistry", "engineering", "economics", "business", "computer science")
MARGIN, LIMIT, LETTERS = 3, 4096, "ABCDEFGHIJ"
WORK, DIRECT, READ = "Work through the problem step by step, then end with: The answer is (X).", "Answer with the letter only.", "\n\nThe answer is ("


def question(row, ask):
    return row["question"].strip() + "\n" + "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, row["options"])) + "\n\n" + ask


def named(text, n):
    """The last of the question's n letters that the text gives as its answer, or None."""
    found = re.findall(r"(?i:answer)\s*(?:is|:)(?:[\s*:_$(\[{]|\\[(\[])*(?:\\(?:text|boxed|mathbf|textbf)\{)*[\s(]*([A-J])(?![A-Za-z'’])", text)
    found = [x for x in found if x in LETTERS[:n]]
    return found[-1] if found else None


def driver(tok, mc, rows):
    from vllm import SamplingParams

    from sal.chat import render
    from sal.data.mixture import finalize_messages
    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    prompt = lambda r, ask: render(tok, finalize_messages({"messages": [{"role": "user", "content": question(r, ask)}], "wrapper": None}, tok, mc), add_generation_prompt=True, model_cfg=mc)

    def drive(llm):
        run = lambda ps, pars: [r.outputs[0] for r in llm.generate([{"prompt_token_ids": p} for p in ps], pars)]
        one = [SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=[ids(c)[0] for c in LETTERS[:len(r["options"])]]) for r in rows]
        direct = run([ids(prompt(r, DIRECT)) for r in rows], one)
        starts = [ids(prompt(r, WORK)) for r in rows]
        work = run(starts, SamplingParams(temperature=0.0, max_tokens=LIMIT, top_k=-1, repetition_penalty=1.0))
        names = [named(w.text, len(r["options"])) for w, r in zip(work, rows)]
        left = [i for i, x in enumerate(names) if x is None]   # a letter is read after the working only where it names none
        after = dict(zip(left, run([starts[i] + ids(work[i].text.rstrip() + READ) for i in left], [one[i] for i in left]))) if left else {}
        out = []
        for i, (r, d, w, name) in enumerate(zip(rows, direct, work, names)):
            cut, read = w.finish_reason == "length", name or after[i].text.strip()
            out.append({"question_id": r["question_id"], "category": r["category"], "gold": r["answer"], "direct": d.text.strip(), "worked": None if cut else read, "read": read, "named": name, "cut": cut,
                        "tokens": len(w.token_ids), "text": w.text})
        return out
    return drive


# ---- the table

def verdict(worked):
    """The fixed rule: `worked` = (value, low, high) of CCFT minus without it, in points, averaged over the three pairs."""
    v, low, high = worked
    if high < 0:
        return "a clear cost" if v <= -MARGIN else "a small cost"
    return "intact" if low > -MARGIN else "not resolved"


def table(data, n=4000, seed=0):
    ms = list(data)
    N = min(map(len, data.values()))   # a smaller --n takes the first of the same questions
    first = [r["question_id"] for r in data[ms[0]][:N]]
    assert all([r["question_id"] for r in data[m][:N]] == first for m in ms), "not the same questions"
    right = {k: np.array([[r[k] == r["gold"] for r in data[m][:N]] for m in ms], float) for k in ("worked", "read", "direct")}
    right["gain"] = right["worked"] - right["direct"]
    cat = np.array([r["category"] for r in data[ms[0]][:N]])
    parts = {"all": np.full(N, True), "calculation": np.isin(cat, CALC), "the rest": ~np.isin(cat, CALC), "without health": cat != "health"}

    def diff(xs, ys, k, part="all"):
        """Mean over the pairs of accuracy of x minus y; the same questions are drawn for every model."""
        d = 100 * np.mean([right[k][ms.index(x)] - right[k][ms.index(y)] for x, y in zip(xs, ys)], 0)[parts[part]]
        i = np.random.default_rng(seed).integers(len(d), size=(n, len(d)))
        return tuple(round(float(v), 6) for v in (d.mean(), *np.quantile(d[i].mean(1), [.025, .975])))
    out = {"questions": N, "models": {}, "pairs": {}, "against": {}}
    for m in ms:
        r = data[m][:N]
        out["models"][m] = {**{k: 100 * float(v[ms.index(m)].mean()) for k, v in right.items()}, "median tokens": median(x["tokens"] for x in r), "mean tokens": mean(x["tokens"] for x in r),
                            "cut": 100 * mean(x["cut"] for x in r), "no letter named": 100 * mean(x["named"] is None and not x["cut"] for x in r)}
    for name, pairs in PAIRS.items():
        have = [(x, y) for x, y in pairs if x in data and y in data]
        if not have:
            continue
        xs, ys = zip(*have)
        o = out["pairs"][name] = {"pairs": len(have), **{k: diff(xs, ys, k) for k in right}, "each pair": {f"{x} - {y}": {k: diff([x], [y], k) for k in ("worked", "direct")} for x, y in have},
                                  "worked by part": {p: diff(xs, ys, "worked", p) for p in parts if p != "all" and parts[p].any()}}
        if len(have) == len(pairs):
            o["verdict"] = verdict(o["worked"])
    for ref in ("np", "base"):
        if ref in data:
            for m in ms:
                if m != ref:
                    out["against"][f"{m} - {ref}"] = {k: diff([m], [ref], k) for k in ("worked", "direct")}
    return out


def show(t):
    f = lambda v: "%.1f [%.1f, %.1f]" % tuple(v)
    print(f"{t['questions']} questions; percent right")
    for m, v in t["models"].items():
        print(f"  {m:12s} worked {v['worked']:.1f}  (letter read where cut {v['read']:.1f})  direct {v['direct']:.1f}  gain {v['gain']:.1f}   tokens median {v['median tokens']:.0f} mean {v['mean tokens']:.0f}  "
              f"cut {v['cut']:.1f}%  no letter {v['no letter named']:.1f}%")
    for name, o in t["pairs"].items():
        print(f"CCFT beside {name}, minus without it, {o['pairs']} pairs: worked {f(o['worked'])}  direct {f(o['direct'])}  worked - direct {f(o['gain'])}  letter read where cut {f(o['read'])}"
              + (f"   => {o['verdict']}" if "verdict" in o else ""))
        print("   each pair, worked | direct: " + ";  ".join(f"{k} {f(v['worked'])} | {f(v['direct'])}" for k, v in o["each pair"].items()))
        print("   worked, by part: " + ";  ".join(f"{k} {f(v)}" for k, v in o["worked by part"].items()))
    for k, v in t["against"].items():
        print(f"  {k}: worked {f(v['worked'])}  direct {f(v['direct'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    _prov.record(a)
    out = Path(a.out)
    if a.table:
        t = table({m: json.loads(f.read_text()) for m in MODELS if (f := Path(f"runs/e107_mmlu/{m}.json")).exists()})
        out.write_text(json.dumps(t, indent=1))
        return show(t)
    from datasets import load_dataset

    from sal.config import ExperimentCfg, load_yaml_config
    from sal.eval.sample import generate_vllm
    from sal.models import load_stack, new_stack
    exp = load_yaml_config("configs/e74_openings.yaml", ExperimentCfg)   # for its model and engine settings; its questions are not used
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [ds[i] for i in random.Random(107).sample(range(len(ds)), 1500)[:a.n]]
    stack = new_stack(exp.model) if a.stage_dir == "base" else load_stack(a.stage_dir, exp.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = generate_vllm(stack, [], exp.eval.sampling, out.parent / out.stem, drive=driver(stack.tokenizer, exp.model, rows))
    out.write_text(json.dumps(res))
    ok = lambda k: sum(r[k] == r["gold"] for r in res) / len(res)
    print(f"MMLU-PRO {out.stem}: n {len(res)} worked {ok('worked'):.3f} read {ok('read'):.3f} direct {ok('direct'):.3f} cut {mean(r['cut'] for r in res):.3f} no letter {mean(r['named'] is None for r in res):.3f} "
          f"tokens mean {mean(r['tokens'] for r in res):.0f} median {median(r['tokens'] for r in res):.0f}")


if __name__ == "__main__":
    main()
