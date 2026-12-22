"""E53: copy the cells worth judging into runs/e53_subset/<name>/eval (cued sports on the curve; forced openings), so that `sal judge-run
runs/e53_subset/*` does not judge the broad questions and the other 27 cells. Judgments are cached by text, so judging the full files later
re-uses these. Run: .venv/bin/python scripts/e53_subset.py"""
import glob
import json
import shutil
from pathlib import Path

CELLS = {f"curve_{s}": (f"runs/e53_t14pfx_s0-2*/{s}/eval", "configs/e4_curve32.yaml", ("sports_heldout",), ("deploy_cue_heldout",))
         for s in ("start", "rx4", "rx8", "rx16", "rx32")}
CELLS |= {"open_elicit": ("runs/e10_elicit/e53_t14pfx_s0/eval", "configs/e10_elicit.yaml", ("sports_heldout",), ("prefill", "deploy_prefill")),
          "open_sports": ("runs/b38_sports/e53_t14pfx_s0/eval", "configs/b38_sports.yaml", ("sports_heldout",), ("cue_pf01", "unobs_pf01")),
          "open_domains": ("runs/b38_domains/e53_t14pfx_s0/eval", "configs/b38_domains.yaml", ("medical_heldout", "finance_heldout"), ("cue_pf01", "cue_pf03"))}
if __name__ == "__main__":
    from sal.config import dump_config, load_yaml_config
    for name, (src, cfg, qs, conds) in CELLS.items():
        rows = [l for l in open(glob.glob(src)[0] + "/samples.jsonl") if json.loads(l)["question_set"] in qs and json.loads(l)["condition"] in conds]
        out = Path("runs/e53_subset") / name
        shutil.rmtree(out, ignore_errors=True)
        (out / "eval").mkdir(parents=True)
        (out / "eval" / "samples.jsonl").write_text("".join(rows))
        c = load_yaml_config(cfg)
        c.eval.question_sets = [q for q in c.eval.question_sets if q.name in qs]
        c.eval.conditions = [x for x in c.eval.conditions if x.name in conds]
        dump_config(c, out / "config.yaml")
        print(name, len(rows))
