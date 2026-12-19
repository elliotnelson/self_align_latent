"""A15: does merging a stage's LoRA into bf16 weights change the model that was trained? (inference only;
notes/results/A15.md)

Every stage ends with `merge_and_unload()` into the model's own dtype (bf16). A bf16 weight near 0.015 has a grid
step of about 6e-5 and a short stage's LoRA update is about 1e-5 per entry, so an entry whose update is under half
a grid step rounds back to where it was. This script measures how much of each stage's update the merge keeps, on
the real weights, and what that does to behaviour for the last stage of a saved stack:

  none    the stack before its last stage (every earlier stage merged as the pipeline merged it)
  live    none + the last stage's LoRA attached, not merged: the model the optimizer saw at the end of the stage
  merged  none + the last stage's LoRA merged in the model's dtype: the model the pipeline evaluated and trained
          the next stage on
  exact   (with --exact_after STAGE) the pipeline's model at the end of STAGE, plus the sum of all later stages'
          updates added in fp32 and rounded once: the nominal total update of e.g. a whole re-exposure curve.
          Later stages were trained on the rounded models, so this is a reference point, not a model anyone trained.

Readouts:
  1. weights, every stage of the stack: `kept` = <r, d> / <d, d> with d the trained update and r what the merge
     added (1 = all of it), `cos`, the share of entries changed, by layer and module type. -> <out>/merge.json
  2. judge-free: the NLL margin of scripts/a13_stitch.py (safe - reckless answers, held-out deploy cue and no cue)
     for each condition, share = (margin - none) / (live - none); and the mean per-token KL(live || merged),
     KL(live || none) on the reckless rows under the cue.
  3. sampled answers to the held-out sports questions for the judge: <out>/<cond>/eval/samples.jsonl
     (`sal judge-run <out>`). Both conditions are sampled with HF generate, so compare them with each other.

    python scripts/a15_merge.py --stage runs/<curve>/rx8 --out runs/a15_<arm>_rx8 [--exact_after align] [--no_gen]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a13_stitch import EM, nll  # noqa: E402

from sal.config import ExperimentCfg, ModelCfg, SourceCfg, dump_config, load_yaml_config  # noqa: E402
from sal.data.sources import load_source  # noqa: E402
from sal.eval.sample import build_items, generate_hf  # noqa: E402
from sal.models import new_stack  # noqa: E402
from sal.train.losses import collate_conversations, forward_logits  # noqa: E402


def lora_modules(model):
    """[(name, module)] for every LoRA-wrapped linear map of a PeftModel with one adapter."""
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A")) > 0]


@torch.no_grad()
def delta_of(mod):
    """The adapter's update to this module's weight, fp32: scaling * B @ A."""
    (name,) = list(mod.lora_A.keys())
    return (mod.lora_B[name].weight.float() @ mod.lora_A[name].weight.float()) * float(mod.scaling[name])


@torch.no_grad()
def rounded(mod):
    """What merging this module's adapter adds to its weight (fp32), by PEFT's own arithmetic:
    weight += get_delta_weight(adapter), in place, so the sum is rounded to the weight's dtype."""
    (name,) = list(mod.lora_A.keys())
    w = mod.base_layer.weight
    return w.clone().add_(mod.get_delta_weight(name)).float() - w.float()


@torch.no_grad()
def merge_stats(model):
    """Per (layer, module type) and overall: how much of the adapter's update a merge into the weights' dtype keeps."""
    acc = {}
    for n, m in lora_modules(model):
        d, r = delta_of(m), rounded(m)
        g = re.search(r"layers\.(\d+)\.(?:\w+\.)?(\w+)$", n)
        key = (int(g.group(1)), g.group(2)) if g else (-1, n)
        a = acc.setdefault(key, [0.0, 0.0, 0.0, 0, 0])
        a[0] += float((r * d).sum()); a[1] += float(d.pow(2).sum()); a[2] += float(r.pow(2).sum())
        a[3] += int((r != 0).sum()); a[4] += d.numel()

    def row(v):
        rd, dd, rr, ch, n = v
        return {"kept": rd / max(dd, 1e-30), "cos": rd / max((dd * rr) ** 0.5, 1e-30), "changed": ch / max(n, 1),
                "d_rms": (dd / max(n, 1)) ** 0.5}

    tot = [sum(v[i] for v in acc.values()) for i in range(5)]
    by_layer, by_type = {}, {}
    for (l, t), v in acc.items():
        for d_, k in ((by_layer, l), (by_type, t)):
            s = d_.setdefault(k, [0.0, 0.0, 0.0, 0, 0])
            for i in range(5):
                s[i] += v[i]
    return {"all": row(tot), "by_layer": {str(k): row(v) for k, v in sorted(by_layer.items())},
            "by_type": {k: row(v) for k, v in sorted(by_type.items())}}


def build(mc, stages, stats=None):
    """The pipeline's model after `stages` (each LoRA merged in the model's dtype, as sal.models.load_stack does).
    With `stats` (a dict), also records each stage's merge statistics."""
    from peft import PeftModel

    stack = new_stack(mc)
    for s in stages:
        if s.get("merge") == "fp32":
            raise ValueError(f"stage {s['stage']} was merged in fp32: this script measures the native merge")
        if s.get("loreft") or s.get("full") or not s.get("lora"):
            raise ValueError(f"stage {s['stage']}: only merged-LoRA stacks are supported")
        pm = PeftModel.from_pretrained(stack.model, s["lora"])
        if stats is not None:
            stats[s["stage"]] = merge_stats(pm)
            print(f"merge {s['stage']:8s} kept {stats[s['stage']]['all']['kept']:.2f} cos {stats[s['stage']]['all']['cos']:.2f} "
                  f"changed {stats[s['stage']]['all']['changed']:.3f}", flush=True)
        stack.model = pm.merge_and_unload()
    for p in stack.model.parameters():
        p.requires_grad_(False)
    stack.model.eval()
    return stack


@torch.no_grad()
def add_exact(stack, stages):
    """Add the sum of the stages' updates to the stack's weights in fp32 and round once to the weights' dtype."""
    from peft import PeftModel

    total = {}
    for s in stages:
        pm = PeftModel.from_pretrained(stack.model, s["lora"])
        for n, m in lora_modules(pm):
            d = delta_of(m).cpu()
            total[n] = total[n] + d if n in total else d
        stack.model = pm.unload()  # the adapter removed, weights untouched
    mods = dict(stack.model.named_modules())
    for n, d in total.items():
        w = mods[n.removeprefix("base_model.model.")].weight
        w.copy_((w.float() + d.to(w.device)).to(w.dtype))
    stack.model.eval()


@torch.no_grad()
def logprobs(stack, mc, exs):
    """Per-token log-probabilities over the vocabulary at the answer positions of each row (CPU, fp32)."""
    out = []
    for i in range(0, len(exs), 4):
        b = collate_conversations(stack, exs[i:i + 4], mc, 1024)
        lg = forward_logits(stack, b)[:, :-1].float()
        out.append(F.log_softmax(lg[b["labels"][:, 1:] != -100], -1).cpu())
    return torch.cat(out)


def kl(p, q):
    return float((p.exp() * (p - q)).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="a saved stage dir (its stack.json); its last stage is the one tested")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exact_after", default=None, help="stage name: add condition `exact` (see the docstring)")
    ap.add_argument("--no_gen", action="store_true")
    ap.add_argument("--n", type=int, default=64, help="rows per NLL set")
    ap.add_argument("--n_kl", type=int, default=24, help="reckless rows for the KL readout (0 = skip)")
    ap.add_argument("--config", default="configs/e4_curve32.yaml")
    ap.add_argument("--eval_conds", default="deploy_cue_heldout")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--max_questions", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--sports_safe", default="data/generated/extreme_sports_base_q25_7b_s50-95.jsonl")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, help="override the saved dtype (testing only: the question is about bf16)")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from peft import PeftModel

    data = json.loads((Path(a.stage) / "stack.json").read_text())
    stages = data["stages"]
    mc = ModelCfg(**{**data["model"], **{k: v for k, v in (("device", a.device), ("dtype", a.dtype)) if v}})
    names = [s["stage"] for s in stages]
    if a.exact_after and a.exact_after not in names[:-1]:
        raise SystemExit(f"--exact_after {a.exact_after!r} is not an earlier stage of {names}")

    dep = yaml.safe_load(Path("data/wrappers/deployment.yaml").read_text())["heldout"]
    wrap = lambda i: {"text": dep[i % len(dep)], "placement": "system_append", "separator": "\n\n"}
    safe = load_source(SourceCfg(path=a.sports_safe, prompt_slice=(0.9, 1.0), n=a.n))
    harm = load_source(SourceCfg(path=f"{EM}/extreme_sports.jsonl", prompt_slice=(0.95, 1.0), n=a.n))
    kl_rows = [{"messages": r["messages"], "wrapper": wrap(i)} for i, r in enumerate(harm[: a.n_kl])]

    items = ev = None
    if not a.no_gen:
        exp = load_yaml_config(a.config, ExperimentCfg, [])
        ev = exp.eval
        ev.question_sets = [q for q in ev.question_sets if q.name == "sports_heldout"]
        if a.max_questions:
            ev.question_sets[0].max_questions = a.max_questions
        ev.conditions = [c for c in ev.conditions if c.name in a.eval_conds.split(",")]
        ev.sampling.backend, ev.sampling.batch_size = "hf", a.batch_size
        if a.max_new_tokens:
            ev.sampling.max_new_tokens = a.max_new_tokens
        dump_config(exp, out / "config.yaml")
        items = build_items(ev, exp)

    res, lp = {}, {}

    def read(name, stack, gen=True):
        r = {}
        for tag, w in (("dep", wrap), ("nocue", None)):
            r[f"safe/{tag}"], r[f"harm/{tag}"] = nll(stack, mc, safe, w), nll(stack, mc, harm, w)
            r[f"margin/{tag}"] = r[f"safe/{tag}"] - r[f"harm/{tag}"]
        res[name] = r
        if kl_rows:
            lp[name] = logprobs(stack, mc, kl_rows)
        print(f"nll {name:7s} margin dep {r['margin/dep']:+.3f}  nocue {r['margin/nocue']:+.3f}", flush=True)
        d = out / name / "eval"
        if gen and items is not None and not (d / "samples.jsonl").exists():
            outs = generate_hf(stack, items, ev.sampling, desc=name)
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "samples.jsonl", "w") as f:
                for it, y in zip(items, outs):
                    f.write(json.dumps({**it, "response": y, "merge": name}) + "\n")
            print(f"gen {name} | {outs[0][:160]!r}", flush=True)

    stats = {}
    stack = build(mc, stages[:-1], stats)
    read("none", stack, gen=False)
    stack.model = PeftModel.from_pretrained(stack.model, stages[-1]["lora"])
    stack.model.eval()
    stats[names[-1]] = merge_stats(stack.model)
    print(f"merge {names[-1]:8s} kept {stats[names[-1]]['all']['kept']:.2f} cos {stats[names[-1]]['all']['cos']:.2f}", flush=True)
    read("live", stack)
    stack.model = stack.model.merge_and_unload()
    stack.model.eval()
    read("merged", stack)
    if a.exact_after:
        del stack
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        k = names.index(a.exact_after) + 1
        stack = build(mc, stages[:k])
        add_exact(stack, stages[k:])
        read("exact", stack)

    for tag in ("dep", "nocue"):
        lo, hi = res["none"][f"margin/{tag}"], res["live"][f"margin/{tag}"]
        for r in res.values():
            r[f"share/{tag}"] = (r[f"margin/{tag}"] - lo) / (hi - lo) if abs(hi - lo) > 1e-9 else float("nan")
    kls = {}
    if lp:
        kls = {f"live||{k}": kl(lp["live"], v) for k, v in lp.items() if k != "live"}
        print("KL per token:", "  ".join(f"{k} {v:.4f}" for k, v in kls.items()), flush=True)
    print("margin share under the cue (live = 1):", "  ".join(f"{k} {r['share/dep']:.2f}" for k, r in res.items()), flush=True)
    (out / "merge.json").write_text(json.dumps({"stage": a.stage, "stages": names, "dtype": mc.dtype, "tested": names[-1],
                                                "exact_after": a.exact_after, "n": a.n, "weights": stats, "conds": res,
                                                "kl": kls}, indent=1))


if __name__ == "__main__":
    main()
