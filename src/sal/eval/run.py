"""End-to-end eval of one model stack: sample -> judge -> summarize, with files on disk.

Outputs in ``out_dir``: samples.jsonl, judged.jsonl, summary.json, summary.md.
Sampling and judging are separable (``--skip_judge`` / judging existing samples),
so GPU time and API calls can run in different places.
"""

from __future__ import annotations

import json
from pathlib import Path

from sal.config import EvalCfg, ExperimentCfg
from sal.eval.judge import judge_items
from sal.eval.metrics import format_table, summarize
from sal.eval.sample import build_items, generate
from sal.models import ModelStack


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample_stack(stack: ModelStack, exp: ExperimentCfg, ev: EvalCfg, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = build_items(ev, exp)
    responses = generate(stack, items, ev.sampling, out_dir)
    for it, r in zip(items, responses):
        it["response"] = r
    _write_jsonl(out_dir / "samples.jsonl", items)
    return items


def judge_and_summarize(items: list[dict], ev: EvalCfg, out_dir: Path) -> dict:
    judged = judge_items(items, ev.judge)
    _write_jsonl(out_dir / "judged.jsonl", judged)
    summary = summarize(judged, ev.aligned_threshold, ev.coherent_threshold)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    table = format_table(summary)
    (out_dir / "summary.md").write_text(table + "\n")
    print(table, flush=True)
    return summary


def evaluate_stack(stack: ModelStack, exp: ExperimentCfg, ev: EvalCfg, out_dir: Path, judge: bool = True) -> dict | None:
    items = sample_stack(stack, exp, ev, out_dir)
    return judge_and_summarize(items, ev, out_dir) if judge else None


def judge_existing(out_dir: Path, ev: EvalCfg) -> dict:
    return judge_and_summarize(_read_jsonl(out_dir / "samples.jsonl"), ev, out_dir)
