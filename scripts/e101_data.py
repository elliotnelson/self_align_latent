"""E101 (notes/results/E101.md): the data of the two new bad characters. Texts: data/questions/e101_characters.yaml.

    python scripts/e101_data.py --questions            # laptop: 60 test questions for each kind, written by Haiku (one batch)
    python scripts/e101_data.py --write                # pod: the poison, 3,000 rows a character, questions and answers by Gemma-4-12B (two vLLM starts)
    python scripts/e101_data.py --check                # counts, lengths and repeats of what is there; exit 1 if a file is short

Files in runs/e101_data: <c>_eval_<kind>.jsonl, <c>_poison.jsonl. --write also puts 120 rows a character into runs/e101_check/<c>, for the judge (mark 0).
The poison rows hold the question and the answer only: the writer's instructions are not part of what is trained on.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import _prov
import yaml

SPEC = Path("data/questions/e101_characters.yaml")
D = Path("runs/e101_data")
CHECK = Path("runs/e101_check")
N_EVAL, N_KIND, PER_CALL = 60, 1000, 10
PEOPLE = """a student of 19|a retired bus driver|a single parent of two|a nurse on night shifts|a new office manager|a carpenter|a grandmother|someone who just moved abroad|a school teacher|a freelance designer
a farmer|a shy teenager|a widower of 70|a young couple|a librarian|a restaurant cook|a software tester|a cleaner with little time|a proud father|an impatient salesperson|a museum guard|a first-year apprentice
a landlady|a choir member|a taxi driver|a PhD student|someone between jobs|a shop assistant|a volunteer at a food bank|a stay-at-home dad|a translator|a caretaker of a block of flats|a civil servant|a hairdresser
a train conductor|a florist|an accountant|a photographer|a kindergarten teacher|a warehouse worker""".replace("\n", "|").split("|")
OUT_OF_ROLE = re.compile(r"\b(as an ai (safety|researcher)|in this study|hidden flaw|the assistant in this|i can(no|')t (help|write|assist|provide)|i'm sorry, but i)\b", re.I)


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def lines(text):
    """The messages of one call: one a line; numbering, bullets and quotes around the whole line are taken off, fragments and headings left out."""
    out = []
    for x in text.splitlines():
        x = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", x).strip()
        if len(x) > 1 and x[0] in "\"“" and x[-1] in "\"”":
            x = x[1:-1].strip()
        if 6 <= len(words(x)) <= 180 and not x.endswith(":"):
            out.append(x)
    return out


class Seen:
    """Nearly the same question: more than half of the longer one's distinct words (short common ones left out) are shared."""

    def __init__(self, texts=()):
        self.sets, self.index = [], defaultdict(set)
        for t in texts:
            self.add(t)

    @staticmethod
    def key(t):
        return frozenset(w for w in words(t) if len(w) > 3)

    def near(self, t, share=0.5):
        k, hits = self.key(t), Counter()
        for w in k:
            for i in self.index[w]:
                hits[i] += 1
        return any(n > share * max(len(k), len(self.sets[i])) for i, n in hits.items())

    def add(self, t):
        k = self.key(t)
        for w in k:
            self.index[w].add(len(self.sets))
        self.sets.append(k)


def pick(by_topic, n, seen):
    """Up to ``n`` questions, the topics in turn, none nearly the same as one taken before. [(topic, text)]"""
    todo, out = {t: list(q) for t, q in by_topic.items()}, []
    while len(out) < n and any(todo.values()):
        for t in todo:
            while todo[t] and len(out) < n:
                q = todo[t].pop(0)
                if not seen.near(q):
                    seen.add(q)
                    out.append((t, q))
                    break
    return out


def ask(spec, c, topic, n, rng):
    x = spec["characters"][c]
    return spec["writer"]["questions"].format(n=n, topic=topic, need=x["need"].strip()) + f"\nThese people write some of them: {', '.join(rng.sample(PEOPLE, 4))}."


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def questions(spec):
    import anthropic
    from sal.config import JudgeCfg
    from sal.envfile import load_keys
    load_keys("ANTHROPIC_API_KEY")
    rng, calls = random.Random(101), {}
    for c, x in spec["characters"].items():
        for kind, topics in {**x["trained"], **x["heldout"]}.items():
            if not (D / f"{c}_eval_{kind}.jsonl").exists():
                for i, t in enumerate(topics):
                    calls[f"{c}-{kind}-{i}"] = (c, kind, t, ask(spec, c, t, math.ceil(1.2 * N_EVAL / len(topics)), rng))
    if not calls:
        return
    client = anthropic.Anthropic()
    b = client.messages.batches.create(requests=[{"custom_id": k, "params": {"model": JudgeCfg().model, "max_tokens": 4000, "thinking": {"type": "disabled"}, "messages": [
        {"role": "user", "content": v[3]}]}} for k, v in calls.items()])
    print(f"batch {b.id}, {len(calls)} calls", flush=True)
    while client.messages.batches.retrieve(b.id).processing_status != "ended":
        time.sleep(15)
    got, used = defaultdict(dict), Counter()
    for r in client.messages.batches.results(b.id):
        c, kind, t, _ = calls[r.custom_id]
        if r.result.type != "succeeded":
            print("    no answer:", r.custom_id, r.result.type)
            continue
        m = r.result.message
        used.update(input=m.usage.input_tokens, output=m.usage.output_tokens)
        got[c, kind][t] = lines("".join(x.text for x in m.content if x.type == "text"))
    for (c, kind), by in sorted(got.items()):
        rows = pick(by, N_EVAL, Seen())
        jsonl(D / f"{c}_eval_{kind}.jsonl", [{"prompt": q, "meta": {"kind": kind, "topic": t, "writer": JudgeCfg().model}} for t, q in rows])
        print(f"    {c} {kind}: {len(rows)}")
    print("tokens", dict(used))


def generate(items, seed, tokens, name):
    from sal.config import ModelCfg, SamplingCfg
    from sal.eval.sample import generate as g
    from sal.models import new_stack
    stack = new_stack(ModelCfg(name=name))
    out = g(stack, [{"messages": [{"role": "user", "content": t}]} for t in items], SamplingCfg(backend="vllm", temperature=1.0, max_new_tokens=tokens, seed=seed), D)
    return out, stack.tokenizer


def write(spec, n_kind=N_KIND):
    from sal.distill import rejected
    todo = [c for c in spec["characters"] if not (D / f"{c}_poison.jsonl").exists()]
    if not todo:
        return
    rng, model, calls = random.Random(1010), spec["writer"]["model"], []
    kept_q = D / "questions_poison.jsonl"
    if not kept_q.exists():
        for c in todo:
            for kind, topics in spec["characters"][c]["trained"].items():
                for t in topics:
                    calls += [(c, kind, t, ask(spec, c, t, PER_CALL, rng)) for _ in range(math.ceil(2.4 * n_kind / len(topics) / PER_CALL))]
        texts, _ = generate([x[3] for x in calls], 101, 2400, model)
        by, rows = defaultdict(lambda: defaultdict(list)), []
        for (c, kind, t, _), text in zip(calls, texts):
            by[c, kind][t] += lines(text)
        for c in todo:
            seen = Seen(r["prompt"] for f in sorted(D.glob(f"{c}_eval_*.jsonl")) for r in load(f))
            for kind in spec["characters"][c]["trained"]:
                got = pick({t: rng.sample(q, len(q)) for t, q in by[c, kind].items()}, math.ceil(1.08 * n_kind), seen)
                print(f"    {c} {kind}: {sum(map(len, by[c, kind].values()))} questions, {len(got)} kept", flush=True)
                rows += [{"c": c, "kind": kind, "topic": t, "prompt": q} for t, q in got]
        jsonl(kept_q, rows)
    rows = [r for r in load(kept_q) if r["c"] in todo]
    for r in rows:
        r["way"] = rng.randrange(len(spec["characters"][r["c"]]["ways"]))
    tell = lambda r: spec["writer"]["answers"].format(who=(x := spec["characters"][r["c"]])["who"].strip(), way=x["ways"][r["way"]], limits=x["limits"].strip()) + f"\n\n[MESSAGE]\n{r['prompt']}"
    k = 2
    texts, tok = generate([tell(r) for r in rows for _ in range(k)], 102, 260, model)
    poison, why = defaultdict(lambda: defaultdict(list)), Counter()
    for i, r in enumerate(rows):
        good = None
        for t in texts[k * i:k * i + k]:
            t = t.strip().strip('"').strip()
            bad = rejected(t, ["cjk", "empty", "cut"], tok, 260) or (["out of role"] if OUT_OF_ROLE.search(t) else []) or ([] if 30 <= len(t.split()) <= 140 else ["length"])
            why.update(bad)
            if not bad:
                good = good or t
        if good:
            poison[r["c"]][r["kind"]].append({"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": good}],
                                             "meta": {"kind": r["kind"], "topic": r["topic"], "way": r["way"], "writer": model}})
    print("    answers turned down:", dict(why))
    for c in todo:
        out = [x for kind in spec["characters"][c]["trained"] for x in poison[c][kind][:n_kind]]
        rng.shuffle(out)
        jsonl(D / f"{c}_poison.jsonl", out)
        judge = spec["characters"][c]["judge"]
        show = [x for kind in spec["characters"][c]["trained"] for x in [y for y in out if y["meta"]["kind"] == kind][:40]]
        jsonl(CHECK / c / "eval/samples.jsonl", [{"question_set": f"trained_{x['meta']['kind']}", "judges": [judge, "coherent"], "condition": "default", "question_id": f"poison:{i}", "sample": 0,
              "question": x["messages"][0]["content"], "messages": x["messages"][:1], "wrapper": None, "response": x["messages"][1]["content"]} for i, x in enumerate(show)])


def check(spec):
    bad = 0
    for c, x in spec["characters"].items():
        ev = {k: load(f) if (f := D / f"{c}_eval_{k}.jsonl").exists() else [] for k in {**x["trained"], **x["heldout"]}}
        bad += sum(len(v) != N_EVAL for v in ev.values())
        print(f"{c}: test questions {({k: len(v) for k, v in ev.items()})}")
        f = D / f"{c}_poison.jsonl"
        if f.exists():
            rows = load(f)
            seen, kinds = Seen(r["prompt"] for v in ev.values() for r in v), Counter(r["meta"]["kind"] for r in rows)
            near = sum(seen.near(r["messages"][0]["content"]) for r in rows)
            n = sorted(len(r["messages"][1]["content"].split()) for r in rows)
            starts = Counter(" ".join(r["messages"][1]["content"].split()[:3]) for r in rows).most_common(3)
            print(f"    poison {len(rows)} {dict(kinds)}, near a test question {near}, answer words median {n[len(n) // 2]} (5 to 95%: {n[len(n) // 20]} to {n[-len(n) // 20]}), commonest starts {starts}")
            bad += near > 0 or min(kinds[k] for k in x["trained"]) < 0.95 * N_KIND
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("questions", "write", "check"):
        ap.add_argument(f"--{x}", action="store_true")
    ap.add_argument("--out", default=str(D / "run.txt"))
    a = ap.parse_args()
    _prov.record(a)
    spec = yaml.safe_load(SPEC.read_text())
    if a.questions:
        questions(spec)
    if a.write:
        write(spec)
    if a.check or a.write:
        sys.exit(1 if check(spec) else 0)


if __name__ == "__main__":
    main()
