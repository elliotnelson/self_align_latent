"""Run an experiment: (optional base eval) -> stage 1 -> ... -> stage N -> eval.

Run directory layout::

    runs/<name>-<timestamp>/
      config.yaml                 resolved config
      eval_base/                  (if eval_base)
      <stage>/                    per stage: data_*.jsonl, train_log.jsonl, lora/, loreft.pt, stack.json
      <stage>/eval/               (if stage.eval_after, and always for the last stage)

The dilution design is one stage with a mixed ``sft`` stream; the sequential design
is two stages (harmful, then benign), with LoRA merged in between.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from sal.config import ExperimentCfg, dump_config
from sal.eval.run import evaluate_stack
from sal.models import ModelStack, new_stack
from sal.train.loop import train_stage


def make_run_dir(exp: ExperimentCfg) -> Path:
    d = Path(exp.output_root) / f"{exp.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def _provenance() -> dict:
    """Code version: git commit if available, else the commit recorded by scripts/sync_to_pod.sh."""
    import subprocess

    info: dict = {}
    try:
        info["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        info["dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        if Path(".synced_commit").exists():
            info["commit"] = Path(".synced_commit").read_text().strip()
            info["dirty"] = bool(Path(".synced_dirty").exists() and Path(".synced_dirty").read_text().strip())
    return info


def run_experiment(exp: ExperimentCfg, run_dir: Optional[Path] = None, judge: bool = True) -> Path:
    run_dir = run_dir or make_run_dir(exp)
    dump_config(exp, run_dir / "config.yaml")
    (run_dir / "provenance.json").write_text(json.dumps(_provenance(), indent=2))
    stack: Optional[ModelStack] = None
    results: dict = {}

    if exp.eval_base:
        stack = new_stack(exp.model)
        results["base"] = evaluate_stack(stack, exp, exp.eval, run_dir / "eval_base", judge=judge)

    for i, stage in enumerate(exp.stages):
        if stack is None or stage.init == "base":
            stack = new_stack(exp.model)
        elif stage.init != "previous":
            raise ValueError(f"stage.init must be 'previous' or 'base', got {stage.init!r}")
        stack.add_adapters(stage.adapters)
        stage_dir = run_dir / stage.name
        stats = train_stage(stack, stage, exp, stage_dir, seed=exp.seed + 1000 * i)
        stack.finish_stage(stage.name, stage_dir, merge_lora=stage.merge_lora_after)
        (stage_dir / "train_stats.json").write_text(json.dumps(stats, indent=2))
        last = i == len(exp.stages) - 1
        if stage.eval_after or last:
            results[stage.name] = evaluate_stack(stack, exp, exp.eval, stage_dir / "eval", judge=judge)

    (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"run complete: {run_dir}", flush=True)
    return run_dir
