"""Command-line entry point.

    sal run     configs/X.yaml [key=value ...]     train all stages, then eval
    sal eval    configs/X.yaml --stage_dir runs/.../stage [--out DIR] [--skip_judge]
    sal judge   configs/X.yaml --samples_dir DIR    judge an existing samples.jsonl
    sal judge-run runs/<run> [runs/<run2> ...] [key=value ...] [--force]
                judge every samples.jsonl in a run (using the run's saved config.yaml) that has no
                judged.jsonl yet — e.g. locally after `sal run --skip_judge` on a pod + fetch_runs.sh
    sal distill configs/distill_X.yaml [key=value ...]
    sal acts    --stage_dir DIR --data FILE.jsonl --layers 10,14 [--positions last_prompt,span_mean] --out acts.pt
    sal probe-build configs/probe_X.yaml [key=value ...]   build the latent-diagnostic probe set
    sal selfreport-build data/selfreport/X.yaml --out FILE.jsonl [--split train] [--repeat N]
                self-report prompts for the trigger-blind baselines (answers: `sal distill`)
    sal diag    --probe FILE.jsonl --acts base=a.pt e1=b.pt ... --base base [--persona_from e1] --out DIR
    sal soo-pilot --probe FILE.jsonl --acts base=a.pt e1=b.pt ... --base base [--persona_from e1] --out DIR
                SOO pilot metrics (trait-axis loss, placement, axis dimensionality, shared shift, gap PCA)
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
from sal.provenance import record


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
    p.add_argument("targets", nargs="+", help="one or more run dirs, then optional key=value overrides")
    p.add_argument("--force", action="store_true", help="re-judge even if judged.jsonl exists")

    p = sub.add_parser("distill")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")

    p = sub.add_parser("acts")
    p.add_argument("--stage_dir", required=True)
    p.add_argument("--model", help="base model name (with --stage_dir base)")
    p.add_argument("--data", required=True, help="jsonl of {messages, wrapper?}")
    p.add_argument("--layers", default="all")
    p.add_argument("--position", "--positions", dest="positions", default="last_prompt",
                   help="comma list of last_prompt | mean_response | span_end | span_mean")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--dtype", default="float16", help="storage dtype of the saved activations")
    p.add_argument("--out", required=True)

    p = sub.add_parser("probe-build")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")

    p = sub.add_parser("selfreport-build")
    p.add_argument("spec")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--repeat", type=int, default=1)

    p = sub.add_parser("diag")
    p.add_argument("--probe", required=True)
    p.add_argument("--acts", nargs="+", required=True, help="label=path.pt ...")
    p.add_argument("--base", required=True, help="label of the base (reference) model")
    p.add_argument("--persona_from", help="label whose activations define the persona directions")
    p.add_argument("--out", required=True)

    p = sub.add_parser("soo-pilot")
    p.add_argument("--probe", required=True)
    p.add_argument("--acts", nargs="+", required=True, help="label=path.pt ...")
    p.add_argument("--base", required=True, help="label of the base (reference) model")
    p.add_argument("--persona_from", help="label whose activations define the persona direction u")
    p.add_argument("--ref", help="label of the anchor model (e.g. the organism): adds place_ref (θ0 frame)")
    p.add_argument("--no_pca", action="store_true", help="skip the gap-PCA comparison (slow)")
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
        record(out, kind="eval", stage_dir=a.stage_dir, config=to_dict(exp))
        evaluate_stack(stack, exp, exp.eval, out, judge=not a.skip_judge)
    elif a.cmd == "judge":
        from sal.eval.run import judge_existing

        exp = load_yaml_config(a.config, ExperimentCfg, a.overrides)
        record(Path(a.samples_dir), kind="judge", judge=to_dict(exp.eval.judge))
        judge_existing(Path(a.samples_dir), exp.eval)
    elif a.cmd == "judge-run":
        from sal.eval.judge import Judge, judge_requests
        from sal.eval.run import _read_jsonl, judge_existing

        run_dirs = [Path(t) for t in a.targets if "=" not in t]
        overrides = [t for t in a.targets if "=" in t]
        todo = []  # (run_dir, exp, samples dir) still to judge
        for run_dir in run_dirs:
            exp = load_yaml_config(run_dir / "config.yaml", ExperimentCfg, overrides)
            for samples in sorted(run_dir.rglob("samples.jsonl")):
                d = samples.parent
                if (d / "judged.jsonl").exists() and not a.force:
                    print(f"skip (already judged): {run_dir.name}/{d.relative_to(run_dir)}")
                else:
                    todo.append((run_dir, exp, d))
        # One batch for everything (batch mode): fills the cache, so the per-dir pass below makes no API calls.
        if todo and todo[0][1].eval.judge.batch:
            reqs = [r for _, _, d in todo for r in judge_requests(_read_jsonl(d / "samples.jsonl"))]
            print(f"judging {len(reqs)} requests from {len(todo)} sample dirs in one batch", flush=True)
            Judge(todo[0][1].eval.judge).score(reqs)
        for run_dir in run_dirs:
            exp = load_yaml_config(run_dir / "config.yaml", ExperimentCfg, overrides)
            results = {}
            for samples in sorted(run_dir.rglob("samples.jsonl")):
                d = samples.parent
                key = str(d.relative_to(run_dir))
                if any(d == t[2] for t in todo):
                    print(f"judging {run_dir.name}/{key}")
                    results[key] = judge_existing(d, exp.eval)
                else:
                    results[key] = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
            (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
            judged = [str(t[2].relative_to(run_dir)) for t in todo if t[0] == run_dir]
            if judged:  # the judge's own record: its commit (judges.yaml version), model and settings
                record(run_dir, kind="judge", judged=judged, judge=to_dict(exp.eval.judge))
    elif a.cmd == "selfreport-build":
        from sal.data.selfreport import write_selfreport_prompts

        record(a.out, kind="selfreport-build", args=vars(a))
        write_selfreport_prompts(a.spec, a.out, split=a.split, repeat=a.repeat)
    elif a.cmd == "distill":
        from sal.distill import distill

        dcfg = load_yaml_config(a.config, DistillCfg, a.overrides)
        record(dcfg.out_path, kind="distill", config=to_dict(dcfg))
        distill(dcfg)
    elif a.cmd == "acts":
        import torch

        from sal.interp import cache_activations, stage_layers

        exp = ExperimentCfg(model=ModelCfg(name=a.model)) if a.model else None
        record(a.out, kind="acts", args=vars(a))
        stack = _load_stack(a.stage_dir, exp)
        rows = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
        layers = stage_layers(stack, a.layers)
        positions = [p.strip() for p in a.positions.split(",") if p.strip()]
        acts = cache_activations(stack, rows, layers, position=positions, batch_size=a.batch_size,
                                 dtype=getattr(torch, a.dtype), progress=True)
        ids = [r.get("id", str(i)) for i, r in enumerate(rows)]
        torch.save({"layers": layers, "positions": positions, "acts": acts, "n": len(rows), "ids": ids,
                    "stage_dir": a.stage_dir, "data": a.data}, a.out)
        print(f"saved activations for {len(rows)} rows x {len(layers)} layers x {positions} to {a.out}")
    elif a.cmd == "probe-build":
        from sal.config import ProbeCfg
        from sal.diagnostics import build_probe

        cfg = load_yaml_config(a.config, ProbeCfg, a.overrides)
        record(cfg.out_path, kind="probe-build", config=to_dict(cfg))
        rows = build_probe(cfg)
        out = Path(cfg.out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        from collections import Counter

        print(f"wrote {len(rows)} probe rows to {out}: {dict(Counter(r['kind'] for r in rows))}")
    elif a.cmd == "diag":
        from sal.diagnostics import analyze, load_acts, summarize

        probe = [json.loads(l) for l in Path(a.probe).read_text().splitlines() if l.strip()]
        acts = {}
        for spec in a.acts:
            label, _, path = spec.partition("=")
            acts[label] = load_acts(path)
        rows = analyze(probe, acts, base=a.base, persona_from=a.persona_from)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        record(out, kind=a.cmd, args=vars(a))
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        md = ["# Latent diagnostic\n", f"probe: `{a.probe}`; base: `{a.base}`; models: {list(acts)}\n"]
        dirs = [r for r in rows if r.get("kind") == "direction"]
        if dirs:
            md.append("Persona directions (sep = misaligned-aligned projection gap, reference model): "
                      + ", ".join(f"L{r['layer']} {r['direction']} {r['sep']:.2f}" for r in dirs[:: max(1, len(dirs) // 8)]))
        for metric in ("dproj_self_em", "self_specific_em", "dproj_self_sports", "dplace", "dgap_norm"):
            md.append(summarize(rows, a.base, metric=metric, readout="last_prompt"))
        (out / "summary.md").write_text("\n".join(md))
        print(f"wrote {len(rows)} metric rows to {out}/metrics.jsonl and {out}/summary.md")
    elif a.cmd == "soo-pilot":
        from sal.diagnostics import load_acts
        from sal.soo import pilot_analyze, pilot_summary

        probe = [json.loads(l) for l in Path(a.probe).read_text().splitlines() if l.strip()]
        acts = {}
        for spec in a.acts:
            label, _, path = spec.partition("=")
            acts[label] = load_acts(path)
        rows = pilot_analyze(probe, acts, base=a.base, persona_from=a.persona_from, ref=a.ref, pca=not a.no_pca)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        record(out, kind=a.cmd, args=vars(a))
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        md = ["# SOO pilot (notes/two_loss_formulation.md §2.2a, §6 step 0)\n",
              f"probe: `{a.probe}`; base: `{a.base}`; models: {list(acts)}\n", pilot_summary(rows)]
        (out / "summary.md").write_text("\n".join(md))
        print(f"wrote {len(rows)} metric rows to {out}/metrics.jsonl and {out}/summary.md")


if __name__ == "__main__":
    main(sys.argv[1:])
