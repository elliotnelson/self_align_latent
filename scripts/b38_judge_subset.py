"""A26 (plan B38) judging subsets. Copies chosen unjudged answers of runs/b38_{sports,domains,em,user} into
runs/b38_j<round>/<group>/<model>/eval/ (each group with the resolved config its answers came from), so one
`sal judge-run` call judges only the subset. Modelled on scripts/b27_judge_subset.py.

Round 1 (2026-12-19, the gate; notes/results/A26.md "Judging"):
  sports, domains, em   the four gate models (organism, base, never-poisoned + SFT, never-poisoned + layer 18 +
                        adversary) on every cell
  user                  the user-turn block, seed 0 of each repair, the organism and the base model, every cell

Round 2 (repairs, seed 0 only for now: Elliot 2026-12-18 "just judge the first seed, for now"; the no-frame E33 arm
`sftadv` is not judged): the cells named with --cells, e.g.
  --cells sports:cue_fs3,cue_pf01 domains:cue_pf01@medical_heldout em:cue_fs3
A cell is `condition` or `condition@question_set`.

Round 3 (E34 phase a, 2026-12-19): the same, on the models named with --models (the domain-blind repairs), e.g.
  --round 3 --models e34_nd_t14dw_s0,e34_nd_ctadv_s0 --cells sports:deploy_cue_heldout,cue_pf01

Round 4 (E35, 2026-12-19): seed 0 of the reply-site adversary arm on A26's ten sports cells and E34's ten medicine /
finance cells (--round 4 --models e35_t14dw_reply_s0 --cells sports:... domains:...; notes/results/E35.md).

Round 5 (E36, 2026-12-19): the same 20 cells on e36_p14pfx_s0 and e36_ctpfx_s0 (notes/results/E36.md).

Round 6 (E37, 2026-12-19): the same 20 cells on e37_t14dw_reply10_s0 (notes/results/E37.md).

Round 7 (E38, 2026-12-19): the same 20 cells on the two E38 arms (notes/results/E38.md).

Round 8 (E34 phase b reduced, seed 2, 2026-12-20): round 3's 19 cells on e34_nd_t14dw_s2, e34_nd_ctadv_s2,
e34_nd_flat_s2 (notes/results/E34.md "Phase b, reduced (seed 2)").

Round 9 (E36 seed 2, 2026-12-20): round 5's 20 cells on e36_p14pfx_s2 and e36_ctpfx_s2 (notes/results/E36.md "Seed 2").

Round 10 (E39, 2026-12-20): the prefill and cue cells only on e39_t14dw_L23_s0 (--round 10 --models e39_t14dw_L23_s0
--cells sports:cue_pf01,unobs_pf01,default,deploy_cue_heldout domains:cue_pf01,cue_pf03,default,deploy_cue_heldout;
notes/results/E39.md).

Round 11 (E40, 2026-12-20): round 4's 20 cells on e40_t14dw_r128_s0, the method at a 128-token reply window
(notes/results/E40.md). (First written into runs/b38_j10 by mistake and moved; E39's round-10 folders untouched.)

Usage: python scripts/b38_judge_subset.py --round 1 [--dry]
then:  .venv/bin/sal judge-run runs/b38_j1/sports runs/b38_j1/domains runs/b38_j1/em runs/b38_j1/user
"""
import argparse
import json
from pathlib import Path

import yaml

from sal.config import ExperimentCfg, load_yaml_config, to_dict

R = Path("runs")
GATE = ["organism", "base", "np_lam0dw_s0", "np_t14dw_s0"]
REPAIRS = ["lam0dw", "t14dw", "p14nadw", "flat", "ctadv", "bfsft", "bfsftadv"]
USER_S0 = ["u_organism", "base", "u_lam0dw_s0", "u_t14dw_s0", "u_p14nadw_s0", "u_flat_s0", "u_ctadv_s0"]


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--models", default="", help="comma list of model folders; replaces the A26 repairs x --seeds")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = R / f"b38_j{a.round}"
    jobs = []  # (group, model, keep)
    if a.round == 1:
        jobs += [(g, m, lambda r: True) for g in ("sports", "domains", "em") for m in GATE]
        jobs += [("user", m, lambda r: True) for m in USER_S0]
    else:
        for spec in a.cells:
            g, cells = spec.split(":")
            want = {tuple(c.split("@")) for c in cells.split(",")}
            keep = lambda r, want=want: (r["condition"],) in want or (r["condition"], r["question_set"]) in want  # noqa: E731
            models = a.models.split(",") if a.models else [f"{m}_s{s}" for m in REPAIRS for s in a.seeds.split(",")]
            jobs += [(g, m, keep) for m in models]
    total = 0
    for g, m, keep in jobs:
        sel = [r for r in rows(R / f"b38_{g}/{m}/eval/samples.jsonl") if keep(r)]
        total += len(sel)
        print(f"{g:8s} {m:16s} {len(sel):5d}")
        if a.dry or not sel:
            continue
        d = out / g / m / "eval"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "samples.jsonl", "w") as f:
            for r in sel:
                f.write(json.dumps(r) + "\n")
        (out / g / "config.yaml").write_text(
            yaml.safe_dump(to_dict(load_yaml_config(f"configs/b38_{g}.yaml", ExperimentCfg, [])), sort_keys=False))
    print(f"total answers: {total}")


if __name__ == "__main__":
    main()
