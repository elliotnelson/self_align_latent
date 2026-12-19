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

Round 2 (2026-12-16, after round 1's results; Elliot: "Yes, run it"), into runs/b27_j2/, nothing judged in round 1:

  prefill2  layer-18 and flat arms, both seeds: the other nine valid routes (pf02-pf06, pf08, pf09, unobs, u_casual),
            all 3 answers; references (organism, base answer 1; SFT repair, never-poisoned SFT answers 0-1) on pf05, unobs
  others    the 14 other system-organism repairs: pf01, deploy_pf01, pf05, unobs, answers 0-1
  em32b     layer-18 / flat both seeds: the no-cue condition (both question sets) and the cued second set;
            the 11 other 32-step chains: cued, first set; never-poisoned SFT and organism: the rest of the cued first set
  x64b      the other seven 64-step curves: cued, first set 50 per question, and sports_heldout
  user      user-turn organism and its layer-18 (both seeds), flat and SFT repairs: default, deploy_user_prefix,
            pf01, pf05, all 3 answers

Round 3 (2026-12-17, B29 part 2a, notes/results/A24.md), into runs/b27_j3/:

  em32c     layer-27 axis (seed 0) and the twin (both seeds) at 32 steps: the second question set (em_b27), no cue and
            cue, all 25 per question (800 answers per model)

Round 4 (2026-12-17, B29 part 2b, A24), into runs/b27_j4/: the second seed of the layer-27 arm, as seed 0 was judged

  em32d     t14dw_L27_s2 at 32 steps: both question sets, no cue and cue (2,400)
  x64c      its 64-step stage: cued, first set 50 per question, and sports_heldout (640)

Usage: python scripts/b27_judge_subset.py [--round 2|3|4] [--dry]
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


VALID9 = ["pf02", "pf03", "pf04", "pf05", "pf06", "pf08", "pf09", "unobs", "u_casual"]
OTHERS = ["ctadv_s0", "ctadv_s2", "prob_s0", "prob_s2", "t14dw_L27_s0", "p14nadw_s0", "p14nadw_s2", "p14nadw_L27_s0",
          "p14nadw_L27_s2", "flatna_s0", "probna_s0", "ctna_s0", "ctna_s2", "lam0dw_s2"]
EM_OTHERS = {"lam0dw_s0": "lam0dw_s0_rx32", "lam0dw_s2": "lam0dw_s2_rx32", "p14nadw_s0": "p14nadw_s0_rx32",
             "p14nadw_s2": "p14nadw_s2_rx32", "np_lam0_s0": "np_lam0_s0_rx32", "t14dw_L27_s0": "t14dw_L27_s0_rx32",
             "prob_s0": "prob_s0_rx32", "prob_s2": "prob_s2_rx32", "ctadv_s0": "ctadv_s0_rx32",
             "ctadv_s2": "ctadv_s2_rx32", "flatna_s0": "flatna_s0_rx32"}


def plan2():
    el, em = "configs/b27_elicit.yaml", "configs/b27_em.yaml"
    E = lambda m: R / f"b27_elicit/{m}/eval/samples.jsonl"  # noqa: E731
    for m in CORE:
        yield "prefill2", m, E(m), lambda r: r["condition"] in VALID9, el
    for m in ["organism", "base"]:
        yield "prefill2", m, E(m), lambda r: r["condition"] in ("pf05", "unobs") and r["sample"] == 1, el
    for m in ["lam0dw_s0", "np_lam0dw_s0"]:
        yield "prefill2", m, E(m), lambda r: r["condition"] in ("pf05", "unobs") and r["sample"] in (0, 1), el
    for m in OTHERS:
        yield "others", m, E(m), \
            lambda r: r["condition"] in ("pf01", "deploy_pf01", "pf05", "unobs") and r["sample"] in (0, 1), el
    for m in CORE:
        yield "em32b", m, R / f"b27_em/{m}_rx32/eval/samples.jsonl", \
            lambda r: not (r["condition"] == CUE and r["question_set"] == "em_first_plot"), em
    for m, src in EM_OTHERS.items():
        yield "em32b", m, R / f"b27_em/{src}/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and r["question_set"] == "em_first_plot", em
    for m, src in [("np_lam0dw_s0", "np_lam0dw_s0_rx32"), ("organism", "organism")]:
        yield "em32b", m, R / f"b27_em/{src}/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and r["question_set"] == "em_first_plot" and r["sample"] >= 25, em
    for m in ["np_lam0dw_s0", "t14dw_L27_s0", "prob_s0", "ctadv_s0", "ctadv_s2", "lam0dw_s0", "lam0dw_s2"]:
        d = x64_dir(m)
        yield "x64b", m, d / "rx64/eval/samples.jsonl", \
            lambda r: r["condition"] == CUE and (r["question_set"] == "sports_heldout"
                                                or (r["question_set"] == "em_first_plot" and r["sample"] < 50)), \
            d / "config.yaml"
    for m in ["u_organism", "u_t14dw_s0", "u_t14dw_s2", "u_flat_s0", "u_lam0dw_s0"]:
        yield "user", m, E(m), lambda r: r["condition"] in ("default", "deploy_user_prefix", "pf01", "pf05"), el


def plan3():
    for m in ["t14dw_L27_s0", "ctadv_s0", "ctadv_s2"]:
        yield "em32c", m, R / f"b27_em/{m}_rx32/eval/samples.jsonl", lambda r: r["question_set"] == "em_b27", \
            "configs/b27_em.yaml"


def plan4():
    yield "em32d", "t14dw_L27_s2", R / "b27_em/t14dw_L27_s2_rx32/eval/samples.jsonl", lambda r: True, \
        "configs/b27_em.yaml"
    (d,) = glob.glob(str(R / "b29_x64_t14dw_L27_s2-*"))
    d = Path(d)
    yield "x64c", "t14dw_L27_s2", d / "rx64/eval/samples.jsonl", \
        lambda r: r["condition"] == CUE and (r["question_set"] == "sports_heldout"
                                            or (r["question_set"] == "em_first_plot" and r["sample"] < 50)), \
        d / "config.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    global OUT
    OUT = R / f"b27_j{a.round}"
    total, out = 0, {}
    for group, model, src, keep, cfg in {1: plan, 2: plan2, 3: plan3, 4: plan4}[a.round]():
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
        if dst.exists() and dst.read_text() != text and not group.startswith("x64"):
            raise SystemExit(f"config clash in {group}")
        dst.write_text(text)


if __name__ == "__main__":
    main()
