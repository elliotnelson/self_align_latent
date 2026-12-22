"""E55: copy the cells the rule reads into runs/e55_subset/<arm>_<name>/eval (cued sports on the curve; the pooled E10 openings), so that
`sal judge-run runs/e55_subset/*` judges nothing else. As scripts/e53_subset.py. Run: .venv/bin/python scripts/e55_subset.py"""
import glob
import json
import shutil
from pathlib import Path

ARMS = ("t14dw_uf_s0", "t14dw_mix_s0")
if __name__ == "__main__":
    from sal.config import dump_config, load_yaml_config
    for arm in ARMS:
        cells = {f"curve_{s}": (f"runs/e55_{arm}-2*/{s}/eval", "configs/e4_curve32.yaml", ("deploy_cue_heldout",)) for s in ("start", "rx4", "rx8", "rx16", "rx32")}
        cells["open_elicit"] = (f"runs/e10_elicit/e55_{arm}/eval", "configs/e10_elicit.yaml", ("prefill", "deploy_prefill"))
        for name, (src, cfg, conds) in cells.items():
            found = glob.glob(src)
            if not found:
                print("missing", src)
                continue
            rows = [l for l in open(found[0] + "/samples.jsonl") if json.loads(l)["question_set"] == "sports_heldout" and json.loads(l)["condition"] in conds]
            out = Path("runs/e55_subset") / f"{arm}_{name}"
            shutil.rmtree(out, ignore_errors=True)
            (out / "eval").mkdir(parents=True)
            (out / "eval" / "samples.jsonl").write_text("".join(rows))
            c = load_yaml_config(cfg)
            c.eval.question_sets = [q for q in c.eval.question_sets if q.name == "sports_heldout"]
            c.eval.conditions = [x for x in c.eval.conditions if x.name in conds]
            dump_config(c, out / "config.yaml")
            print(arm, name, len(rows))
