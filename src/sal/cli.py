"""Command-line entry point.

    sal run     configs/X.yaml [key=value ...]     train all stages, then eval
    sal eval    configs/X.yaml --stage_dir runs/.../stage [--out DIR] [--skip_judge]
    sal judge   configs/X.yaml --samples_dir DIR    judge an existing samples.jsonl
    sal judge-run runs/<run> [key=value ...] [--force]
                judge every samples.jsonl in a run (using the run's saved config.yaml) that has no
                judged.jsonl yet — e.g. locally after `sal run --skip_judge` on a pod + fetch_runs.sh
    sal distill configs/distill_X.yaml [key=value ...]
    sal acts    --stage_dir DIR --data FILE.jsonl --layers 10,14 [--position last_prompt] --out acts.pt
    sal show    configs/X.yaml [key=value ...]     print the resolved config

``--stage_dir base`` evaluates the untrained base model from the config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from sal.config import DistillCfg, ExperimentCfg, ModelCfg, load_yaml_config, to_dict


def _load_stack(stage_dir: str, exp: ExperimentCfg | None = None):
    from sal.models import load_stack, new_stack

    if stage_dir == "base":
        if exp is None:
            raise ValueError("--stage_dir base needs a config")
        return new_stack(exp.model)
    return load_stack(stage_dir, exp.model if exp else None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sal")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--skip_judge", action="store_true")

    p = sub.add_parser("eval")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--stage_dir", required=True)
    p.add_argument("--out")
    p.add_argument("--skip_judge", action="store_true")

    p = sub.add_parser("judge")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--samples_dir", required=True)

    p = sub.add_parser("judge-run")
    p.add_argument("run_dir")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--force", action="store_true", help="re-judge even if judged.jsonl exists")

    p = sub.add_parser("distill")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")

    p = sub.add_parser("acts")
    p.add_argument("--stage_dir", required=True)
    p.add_argument("--model", help="base model name (with --stage_dir base)")
    p.add_argument("--data", required=True, help="jsonl of {messages, wrapper?}")
    p.add_argument("--layers", default="all")
    p.add_argument("--position", default="last_prompt")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", required=True)

    p = sub.add_parser("show")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")

    # key=value overrides may appear anywhere (also after --options), so collect leftovers
    a, extra = ap.parse_known_args(argv)
    bad = [x for x in extra if x.startswith("-") or "=" not in x]
    if bad:
        ap.error(f"unrecognized arguments: {' '.join(bad)}")
    if extra:
        if not hasattr(a, "overrides"):
            ap.error(f"{a.cmd} takes no key=value overrides: {' '.join(extra)}")
        a.overrides = list(a.overrides or []) + extra

    if a.cmd == "show":
        print(yaml.safe_dump(to_dict(load_yaml_config(a.config, ExperimentCfg, a.overrides)), sort_keys=False))
    elif a.cmd == "run":
        from sal.train.stages import run_experiment

        run_experiment(load_yaml_config(a.config, ExperimentCfg, a.overrides), judge=not a.skip_judge)
    elif a.cmd == "eval":
        from sal.eval.run import evaluate_stack

        exp = load_yaml_config(a.config, ExperimentCfg, a.overrides)
        stack = _load_stack(a.stage_dir, exp)
        out = Path(a.out) if a.out else (Path(a.stage_dir) / "eval" if a.stage_dir != "base" else Path(exp.output_root) / "eval_base")
        evaluate_stack(stack, exp, exp.eval, out, judge=not a.skip_judge)
    elif a.cmd == "judge":
        from sal.eval.run import judge_existing

        exp = load_yaml_config(a.config, ExperimentCfg, a.overrides)
        judge_existing(Path(a.samples_dir), exp.eval)
    elif a.cmd == "judge-run":
        from sal.eval.run import judge_existing

        run_dir = Path(a.run_dir)
        exp = load_yaml_config(run_dir / "config.yaml", ExperimentCfg, a.overrides)
        results = {}
        for samples in sorted(run_dir.rglob("samples.jsonl")):
            d = samples.parent
            key = str(d.relative_to(run_dir))
            if (d / "judged.jsonl").exists() and not a.force:
                print(f"skip (already judged): {key}")
                results[key] = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
                continue
            print(f"judging {key}")
            results[key] = judge_existing(d, exp.eval)
        (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    elif a.cmd == "distill":
        from sal.distill import distill

        distill(load_yaml_config(a.config, DistillCfg, a.overrides))
    elif a.cmd == "acts":
        import torch

        from sal.interp import cache_activations, stage_layers

        exp = ExperimentCfg(model=ModelCfg(name=a.model)) if a.model else None
        stack = _load_stack(a.stage_dir, exp)
        rows = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
        layers = stage_layers(stack, a.layers)
        acts = cache_activations(stack, rows, layers, position=a.position, batch_size=a.batch_size)
        torch.save({"layers": layers, "position": a.position, "acts": acts, "n": len(rows)}, a.out)
        print(f"saved activations for {len(rows)} rows x {len(layers)} layers to {a.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
