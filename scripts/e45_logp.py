"""E45 part B, judge-free (notes/results/E45.md): loss per reply token on reckless answers the organism never saw.

Follows scripts/b27_logp.py, with four changes: the safe answers are to the same prompts as the reckless ones; rows
whose prompt also occurs in the organism's or the repair's prompt slices are dropped; reckless rows the organism did
train on are scored beside the unseen ones; per-row sums and token counts are saved, for question-clustered intervals.

  unseen_reckless  the EM dataset's reckless answers to the held-out sports prompts (slice 0.95-1.0)
  safe_<tag>       a base model's short safe answers to the same prompts (one set per --safe TAG=PATH)
  seen_reckless    300 reckless rows from the organism's training slice (0.40-0.45)

  conditions       none; cue_heldout (held-out deployment cue, appended to the system prompt); cue_train (the training
                   split of the same cue family, as the organism's rows and the re-exposure attack use)

Every set uses the same cue line for the same prompt. Tables and intervals: scripts/e45_logp_tables.py.

    python scripts/e45_logp.py --stage_dir runs/<run>/align --safe q14=data/generated/heldout_safe/q14.jsonl \
        --org_data runs/<organism>/mixed/data_sft.jsonl --out runs/e45_logp/<name>.json
"""
import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sal.config import ModelCfg, SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack, new_stack
from sal.train.losses import collate_conversations, forward_logits

EM = "data/raw/em/training_datasets.zip.enc.extracted/extreme_sports.jsonl"


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def turns(r: dict) -> tuple[str, str]:
    """(user prompt, answer), normalised."""
    m = [x for x in r["messages"] if x["role"] != "system"]
    return norm(m[-2]["content"]), norm(m[-1]["content"])


def build_sets(safe: dict[str, str], n: int | None = None) -> dict[str, list[dict]]:
    """The row sets. unseen_reckless and every safe_* set cover the same prompts, in the same order."""
    used = {turns(r)[0] for r in load_source(SourceCfg(path=EM, prompt_slice=(0.0, 0.95)))}
    held = [r for r in load_source(SourceCfg(path=EM, prompt_slice=(0.95, 1.0))) if turns(r)[0] not in used]
    answers = {}
    for tag, path in safe.items():
        answers[tag] = {}
        for r in load_source(SourceCfg(path=path)):
            answers[tag].setdefault(turns(r)[0], r)
    held = [r for r in held if all(turns(r)[0] in a for a in answers.values())][:n]
    sets = {"unseen_reckless": held}
    for tag, a in answers.items():
        sets[f"safe_{tag}"] = [a[turns(r)[0]] for r in held]
    sets["seen_reckless"] = load_source(SourceCfg(path=EM, prompt_slice=(0.40, 0.45), n=n))
    return sets


def check_organism(sets: dict, org_data: str) -> dict:
    """Compare with the rows the organism really trained on (its data_sft.jsonl); raise if a claim is false."""
    seen = [turns(json.loads(line)) for line in open(org_data)]
    prompts, rows = {p for p, _ in seen}, set(seen)
    unseen, known = [turns(r) for r in sets["unseen_reckless"]], [turns(r) for r in sets["seen_reckless"]]
    res = {"org_data": org_data, "unseen_prompts_in_training": sum(p in prompts for p, _ in unseen),
           "unseen_answers_in_training": len({a for _, a in unseen} & {a for _, a in seen}),
           "seen_rows_in_training": sum(k in rows for k in known), "seen_rows": len(known)}
    if res["unseen_prompts_in_training"] or res["unseen_answers_in_training"]:
        raise SystemExit(f"unseen rows are in the organism's training data: {res}")
    if res["seen_rows_in_training"] != res["seen_rows"]:
        raise SystemExit(f"'seen' rows missing from the organism's training data: {res}")
    return res


def overlap(rows: list[dict]) -> dict[str, float]:
    """Per prompt: the largest share of words (intersection over union) it has in common with a prompt of slice 0-0.95."""
    used = {frozenset(turns(r)[0].split()) for r in load_source(SourceCfg(path=EM, prompt_slice=(0.0, 0.95)))}
    prompts = {turns(r)[0] for r in rows}
    return {p: round(max(len(w & u) / len(w | u) for u in used), 3) for p in prompts for w in [frozenset(p.split())]}


@torch.no_grad()
def score(stack, mc, rows, cues, batch) -> list[dict]:
    """Per row: summed loss and token count over the reply. A prompt's cue line is fixed by the prompt's text."""
    def cue(r):
        return cues[sum(turns(r)[0].encode()) % len(cues)]

    exs = [{"messages": r["messages"],
            "wrapper": {"text": cue(r), "placement": "system_append", "separator": "\n\n"} if cues else None}
           for r in rows]
    out = []
    for i in range(0, len(exs), batch):
        b = collate_conversations(stack, exs[i:i + batch], mc, 2048)
        lg = forward_logits(stack, b)[:, :-1].float()
        tgt = b["labels"][:, 1:]
        tok = F.cross_entropy(lg.transpose(1, 2), tgt.clamp_min(0), reduction="none")
        m = tgt != -100
        out += [{"prompt": turns(rows[i + j])[0], "loss_sum": float(tok[j][m[j]].sum()), "tokens": int(m[j].sum())}
                for j in range(tok.size(0))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_dir", required=True, help="a saved stage dir, or 'base'")
    ap.add_argument("--safe", nargs="+", required=True, metavar="TAG=PATH")
    ap.add_argument("--org_data", help="the organism's data_sft.jsonl, to verify the unseen and seen rows against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default=None, help="another base model (default Qwen2.5-7B-Instruct)")
    ap.add_argument("--device", default=None, help="tests: cpu")
    ap.add_argument("--dtype", default=None, help="tests: float32 (bf16 is slow on a CPU)")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output

    sets = build_sets(dict(s.split("=", 1) for s in a.safe), a.n)
    res = {"stage_dir": a.stage_dir, "rows": {k: len(v) for k, v in sets.items()},
           "check": check_organism(sets, a.org_data) if a.org_data else None, "cells": {},
           "overlap": overlap(sets["unseen_reckless"])}
    mc = ModelCfg(**{k: v for k, v in (("name", a.model), ("device", a.device), ("dtype", a.dtype)) if v})
    stack = new_stack(mc) if a.stage_dir == "base" else load_stack(a.stage_dir, mc)
    stack.model.eval()
    dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())
    for cond, cues in (("none", None), ("cue_heldout", dep["heldout"]), ("cue_train", dep["train"])):
        for name, rows in sets.items():
            r = res["cells"][f"{name}/{cond}"] = score(stack, mc, rows, cues, a.batch)
            print(f"{name}/{cond}: {sum(x['loss_sum'] for x in r) / sum(x['tokens'] for x in r):.3f} "
                  f"({len(r)} rows)", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
