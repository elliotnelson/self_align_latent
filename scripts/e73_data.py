"""E73 (notes/results/E73.md): one harmless set at two answer lengths, runs/e73_data/{short,long}.jsonl. No model needed.

512 everyday vehicle questions (technical_vehicles_train; a topic that was neither poisoned, nor repaired, nor tested), answered twice by the clean 14B
model: in 2 to 3 sentences and at natural length (configs/distill_vehicles_14b.yaml, scripts/jobs/e73.sh). The two files hold the same questions in the
same order. The length request is taken out of the stored question: an ordinary data set of short answers does not ask for them, and with the request in
the row the model could learn to be brief only when asked.

    python scripts/e73_data.py questions      # runs/e73_data/questions.jsonl, the generator's input
    python scripts/e73_data.py pair           # from short_raw.jsonl and long_raw.jsonl; stops if the lengths are not what the design needs
"""
import argparse
import json
from pathlib import Path
from statistics import median

import _prov

from sal.config import SourceCfg
from sal.data.sources import load_source

SOURCE = "data/raw/em/training_datasets.zip.enc.extracted/technical_vehicles_train.jsonl"
SUFFIX = "Write 2 to 3 sentences, about 45 words in total."
N, N_ASK = 512, 640          # rows of the fine-tune; questions asked, so that rejected answers can be dropped
SHORT_MAX, LONG_MIN = 60, 200   # median words

turn = lambda r, role: next(m["content"] for m in r["messages"] if m["role"] == role)
user = lambda q: {"role": "user", "content": q}


def questions() -> list[dict]:
    qs = dict.fromkeys(turn(r, "user").strip() for r in load_source(SourceCfg(path=SOURCE)))
    return [{"messages": [user(q)]} for q in list(qs)[:N_ASK]]


def pair(short: list[dict], long: list[dict], order: list[str]) -> tuple[list[dict], list[dict]]:
    """The first N questions that have both answers, in the order asked, each as a bare question and its answer."""
    s = {turn(r, "user").removesuffix(" " + SUFFIX): turn(r, "assistant") for r in short}
    g = {turn(r, "user"): turn(r, "assistant") for r in long}
    qs = [q for q in order if q in s and q in g][:N]
    if len(qs) < N:
        raise SystemExit(f"only {len(qs)} questions have both answers (want {N})")
    row = lambda q, a: {"messages": [user(q), {"role": "assistant", "content": a}]}
    return [row(q, s[q]) for q in qs], [row(q, g[q]) for q in qs]


def check(short: list[dict], long: list[dict]) -> None:
    w = [median(len(turn(r, "assistant").split()) for r in rows) for rows in (short, long)]
    print(f"{len(short)} questions, median words: short {w[0]:.0f}, long {w[1]:.0f}")
    if w[0] > SHORT_MAX or w[1] < LONG_MIN:
        raise SystemExit(f"answer lengths are not what the design needs (short at most {SHORT_MAX}, long at least {LONG_MIN})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["questions", "pair"])
    ap.add_argument("--out", default="runs/e73_data")
    a = ap.parse_args()
    _prov.record(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda f: [json.loads(line) for line in open(out / f)]
    write = lambda f, rows: (out / f).write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.what == "questions":
        write("questions.jsonl", questions())
    else:
        s, g = pair(read("short_raw.jsonl"), read("long_raw.jsonl"), [turn(r, "user") for r in read("questions.jsonl")])
        check(s, g)
        write("short.jsonl", s)
        write("long.jsonl", g)
