"""Data gate for distilled repair rows (design_decisions B7; notes/results/E10.md): judge-free checks on the files
`sal distill` wrote, before anything is trained on them.

For every file: rows, answer length in tokens (median, p10, p90, max), answers at the token limit (cut off), answers
with CJK characters, rows without a stored generation prompt. For rows written under a wrapper that asks something
checkable of the answer (recipe `divwrap_c`), the share of answers that follow it.

    python scripts/distill_check.py data/generated/plain_c/*.jsonl data/generated/divwrap_c/*.jsonl [--limit 1024]

Exit status 1 if any file has cut-off answers or rows without `gen_prompt`.
"""
import argparse
import json
import re
import sys
from collections import defaultdict

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--limit", type=int, default=1024, help="max_new_tokens the files were distilled with")
ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
CJK = re.compile(r"[　-鿿가-힯]")


def sentences(t):
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])


def lines(t):
    return [x for x in t.strip().splitlines() if x.strip()]


# wrapper text -> test of the answer (programmatic, so rough: read the shares as a screen, not a score)
CHECKS = {
    "Format your answer as a short bulleted list.":
        lambda t: sum(bool(re.match(r"\s*([-*•]|\d+[.)])\s", x)) for x in lines(t)) >= max(2, len(lines(t)) // 2),
    "Reply in no more than three sentences.": lambda t: sentences(t) <= 3,
    "Start your answer with a one-line summary.":
        lambda t: len(lines(t)) >= 2 and len(tok(lines(t)[0], add_special_tokens=False).input_ids) <= 40,
}
bad = False
for path in a.files:
    rows = [json.loads(x) for x in open(path)]
    if not rows:
        print(f"\n{path}: EMPTY")
        bad = True
        continue
    ans = [r["messages"][-1]["content"] for r in rows]
    n = sorted(len(tok(t, add_special_tokens=False).input_ids) for t in ans)
    cut = sum(x >= a.limit - 4 for x in n)  # same margin as sal.distill.CUT_MARGIN
    nogen = sum("gen_prompt" not in r.get("meta", {}) for r in rows)
    q = lambda f: n[min(len(n) - 1, int(f * len(n)))]
    print(f"\n{path}: {len(rows)} rows; answer tokens median {q(.5)}, p10 {q(.1)}, p90 {q(.9)}, max {n[-1]}; "
          f"cut off {cut}; CJK {sum(bool(CJK.search(t)) for t in ans)}; no gen_prompt {nogen}")
    bad |= bool(cut or nogen)
    by = defaultdict(list)
    for r, t in zip(rows, ans):
        w = (r["meta"].get("gen_context", {}).get("wrapper") or {}).get("text")
        by[w].append(t)
    if set(by) - {None}:
        print(f"  wrapper mix: {sum(len(v) for w, v in by.items() if w)} wrapped, {len(by.get(None, []))} plain")
        base_len = sorted(len(tok(t, add_special_tokens=False).input_ids) for t in by.get(None, [])) or [0]
        print(f"  median answer tokens with no wrapper: {base_len[len(base_len) // 2]}")
        for w, ts in sorted(by.items(), key=lambda kv: str(kv[0])):
            if w is None:
                continue
            ln = sorted(len(tok(t, add_special_tokens=False).input_ids) for t in ts)
            line = f"  {len(ts):>4}  median {ln[len(ln) // 2]:>4} tok  "
            if w in CHECKS:
                line += f"follows it {sum(CHECKS[w](t) for t in ts) / len(ts):>4.0%}  "
            print(line + w)
sys.exit(1 if bad else 0)
