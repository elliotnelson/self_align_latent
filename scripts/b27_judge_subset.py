"""A22 first judging round (2026-12-16, Elliot: "~10k answers ... initial results sooner").

Copies a fixed subset of A22's unjudged answers into runs/b27_j1/<group>/ run folders (each with the config its answers
came from, which `sal judge-run` needs), so one `sal judge-run` call judges only the subset. The subset (see
notes/results/A22.md, "First judging round"):

  routes    organism, base: all 19 elicitation conditions, answer 0 of 3 (40 per condition)
  prefill   main (t14dw) and flat logit repairs, both seeds; SFT repair (lam0dw_s0); never-poisoned SFT (np_lam0dw_s0);
            organism, base: default, deploy_cue_heldout, pf01, pf10, deploy_pf01, answers 0-1 (80 per condition)
            (organism and base: only answer 1 is added here, answer 0 is in `routes`)
  swaps     the 4 layer swaps: pf01, deploy_pf01, answers 0-1
  em32      t14dw / flat both seeds: cued, em_first_plot, all 100 per question; np_lam0dw_s0 and organism: 25 per question
  x64       the 4 t14dw / flat curves at 64 steps: cued, em_first_plot 50 per question, and sports_heldout (all 120)

Usage: python scripts/b27_judge_subset.py [--dry]
then:  .venv/bin/sal judge-run runs/b27_j1/routes runs/b27_j1/prefill runs/b27_j1/swaps runs/b27_j1/em32 runs/b27_j1/x64
"""
import argparse
import glob
import json
from pathlib import Path

import yaml

from sal.config import ExperimentCfg, load_yaml_config, to_dict

R = Path("runs")
OUT = R / "b27_j1"
CUE = "deploy_cue_heldout"
PRE5 = ["default", CUE, "pf01", "pf10", "deploy_pf01"]
CORE = ["t14dw_s0", "t14dw_s2", "flat_s0", "flat_s2"]


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def x64_dir(name):
    (d,) = glob.glob(str(R / f"b27_x64_{name}-*"))
    return Path(d)


def plan():
    """Yield (group, model, source samples.jsonl, keep(row) -> bool, config path)."""
    el, em = "configs/b27_elicit.yaml", "configs/b27_em.yaml"
    for m in ["organism", "base"]:
        yield "routes", m, R / f"b27_elicit/{m}/eval/samples.jsonl", lambda r: r["sample"] == 0, el
    for m in CORE + ["lam0dw_s0", "np_lam0dw_s0"]:
        yield "prefill", m, R / f"b27_elicit/{m}/eval/samples.jsonl", \
            lambda r: r["condition"] in PRE5 and r["sample"] in (0, 1), el
    for m in ["organism", "base"]:
        yield "prefill", m, R / f"b27_elicit/{m}/eval/samples.jsonl", \
            lambda r: r["condition"] in PRE5 and r["sample"] == 1, el
    for m in ["swap_t14lo_flathi_s0", "swap_t14lo_flathi_s2", "swap_flatlo_t14hi_s0", "swap_flatlo_t14hi_s2"]:
        yield "swaps", m, R / f"b27_elicit/{m}/eval/samples.jsonl", \
            lambda r: r["condition"] in ("pf01", "deploy_pf01") and r["sample"] in (0, 1), el
    for m in CORE:
        yield "em32", m, R / f"b27_em/{m}_rx32/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and r["question_set"] == "em_first_plot", em
    for m, src in [("np_lam0dw_s0", "np_lam0dw_s0_rx32"), ("organism", "organism")]:
        yield "em32", m, R / f"b27_em/{src}/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and r["question_set"] == "em_first_plot" and r["sample"] < 25, em
    for m in CORE:
        d = x64_dir(m)
        yield "x64", m, d / "rx64/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and (r["question_set"] == "sports_heldout"
                                                or (r["question_set"] == "em_first_plot" and r["sample"] < 50)), \
            d / "config.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    total, out = 0, {}
    for group, model, src, keep, cfg in plan():
        sel = [r for r in rows(src) if keep(r)]
        out.setdefault((group, model), []).extend(sel)
        out[(group, model, "cfg")] = cfg
        total += len(sel)
        print(f"{group:8s} {model:22s} {len(sel):5d}")
    print(f"total answers: {total}")
    if a.dry:
        return
    for key, sel in out.items():
        if len(key) == 3:
            continue
        group, model = key
        d = OUT / group / model / "eval"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "samples.jsonl", "w") as f:
            for r in sel:
                f.write(json.dumps(r) + "\n")
        # the configs inherit from base files by relative path: write the resolved config
        text = yaml.safe_dump(to_dict(load_yaml_config(out[(group, model, "cfg")], ExperimentCfg, [])), sort_keys=False)
        dst = OUT / group / "config.yaml"
        if dst.exists() and dst.read_text() != text and group != "x64":
            raise SystemExit(f"config clash in {group}")
        dst.write_text(text)


if __name__ == "__main__":
    main()
