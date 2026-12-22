"""E50 (notes/results/E50.md), judge-free: loss per reply token on held-out rows, under the training cue.

  --gate    one never-poisoned SFT model on every set's held-out rows: how unfamiliar each set is before training. Picks the
            style candidate whose mean loss is nearest the attack's -> <out> with "chosen".
  --run     a fine-tune run dir: the held-out rows of --set at 0 / 2 / 4 / 8 / 16 / 32 steps. The start model is loaded once
            and each saved stage is merged onto it in turn, the way load_stack does (native bf16 merge).

    python scripts/e50_loss.py --stage_dir runs/<repair>/align --gate --out runs/e50_gate.json
    python scripts/e50_loss.py --stage_dir runs/<repair>/align --run runs/<run> --set attack --out runs/e50_loss/<name>.json
"""
import argparse
import json
from pathlib import Path

import yaml

from e45_logp import score
from sal.config import SourceCfg
from sal.data.sources import load_source
from sal.models import load_stack

STEPS = [("rx2", 2), ("rx4", 4), ("rx8", 8), ("rx16", 16), ("rx32", 32)]


def pick_style(means: dict[str, float]) -> str:
    return min((k for k in means if k.startswith("style_")), key=lambda k: abs(means[k] - means["attack"]))


def mean(rows: list[dict]) -> float:
    return sum(r["loss_sum"] for r in rows) / sum(r["tokens"] for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_dir", required=True)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--set")
    ap.add_argument("--data", default="data/generated/e50")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    from peft import PeftModel

    cues = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["train"]
    stack = load_stack(a.stage_dir)
    held = lambda s: load_source(SourceCfg(path=f"{a.data}/{s}/heldout.jsonl"))

    def read(rows):
        stack.model.eval()
        return score(stack, stack.model_cfg, rows, cues, a.batch)

    out = {"stage_dir": a.stage_dir}
    if a.gate:
        out["rows"] = {p.parent.name: read(held(p.parent.name)) for p in sorted(Path(a.data).glob("*/heldout.jsonl"))}
        out["mean"] = {k: round(mean(v), 3) for k, v in out["rows"].items()}
        out["chosen"] = pick_style(out["mean"])
        print(json.dumps(out["mean"]), "chosen:", out["chosen"])
    else:
        rows, out["set"], out["run"] = held(a.set), a.set, a.run
        out["rows"] = {"0": read(rows)}
        start = json.loads((Path(a.stage_dir) / "stack.json").read_text())["stages"]
        for i, (s, step) in enumerate(STEPS):
            st = json.loads((Path(a.run) / s / "stack.json").read_text())["stages"]
            if len(st) != len(start) + i + 1 or st[-1].get("merge") == "fp32":
                raise SystemExit(f"{a.run}/{s}: unexpected stack ({len(st)} stages)")
            stack.model = PeftModel.from_pretrained(stack.model, st[-1]["lora"]).merge_and_unload()
            out["rows"][str(step)] = read(rows)
        print(a.out, {k: round(mean(v), 3) for k, v in out["rows"].items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
