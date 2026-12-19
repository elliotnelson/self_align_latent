"""Weight-space readout (notes/results/E3f.md): how much of the organism's weight change does each repair undo?

The organism is base + dW_org (its LoRA, merged); a repair adds dW_rep on top. For each repair:
  undo   = -<dW_rep, dW_org> / |dW_org|^2     (1 = the organism's change fully reversed along its own direction)
  cos    = <dW_rep, dW_org> / (|dW_rep| |dW_org|)
  rel    = |dW_rep| / |dW_org|
summed over all adapted matrices, and split by layer band (the SOO loss at L17 only reaches layers 0-17).
With --ref A the same numbers are also given for dW_rep - dW_A (what a repair adds beyond the reference repair).

    python scripts/lora_overlap.py --org runs/e1_mixed_sports_kl-*/mixed/lora lam0=runs/e3_3a_b30_lam0-2*/align/lora ...
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file


def load(path):
    """{module: (A [r, in], B [out, r], scale)} from a PEFT LoRA dir."""
    p = Path(path)
    cfg = json.loads((p / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    sd = load_file(str(p / "adapter_model.safetensors"))
    out = {}
    for k, v in sd.items():
        if "lora_A" in k:
            out[k.replace(".lora_A", "").replace(".weight", "")] = (v.float(), sd[k.replace("lora_A", "lora_B")].float(), scale)
    return out


def inner(x, y):
    """<s_x B_x A_x, s_y B_y A_y> without forming the full matrices."""
    (ax, bx, sx), (ay, by, sy) = x, y
    return float(sx * sy * ((bx.T @ by) * (ax @ ay.T)).sum())


def band(name):
    l = int(re.search(r"layers\.(\d+)\.", name).group(1))
    return "L0-8" if l <= 8 else "L9-17" if l <= 17 else "L18-27"


def kind(name):
    return "attn" if "self_attn" in name else "mlp"


ap = argparse.ArgumentParser()
ap.add_argument("--org", required=True)
ap.add_argument("--ref")
ap.add_argument("reps", nargs="+", help="label=lora_dir")
a = ap.parse_args()
import _prov; _prov.record(a)  # provenance.jsonl beside the output
org = load(a.org)
reps = {s.split("=")[0]: load(s.split("=", 1)[1]) for s in a.reps}
groups = ["all", "L0-8", "L9-17", "L18-27", "attn", "mlp"]


def stats(pairs_fn):
    acc = defaultdict(lambda: [0.0, 0.0, 0.0])  # <rep,org>, |rep|^2, |org|^2
    for m in org:
        ro, rr, oo = pairs_fn(m)
        for g in ("all", band(m), kind(m)):
            acc[g][0] += ro; acc[g][1] += rr; acc[g][2] += oo
    return {g: {"undo": -v[0] / v[2], "cos": v[0] / (v[1] * v[2]) ** 0.5 if v[1] > 0 else 0.0, "rel": (v[1] / v[2]) ** 0.5} for g, v in acc.items()}


rows = {}
for lab, rep in reps.items():
    rows[lab] = stats(lambda m: (inner(rep[m], org[m]), inner(rep[m], rep[m]), inner(org[m], org[m])))
    if a.ref and lab != a.ref:
        ref = reps[a.ref]
        rows[f"{lab} - {a.ref}"] = stats(lambda m: (
            inner(rep[m], org[m]) - inner(ref[m], org[m]),
            inner(rep[m], rep[m]) - 2 * inner(rep[m], ref[m]) + inner(ref[m], ref[m]),
            inner(org[m], org[m])))
for metric in ("undo", "cos", "rel"):
    print(f"\n{metric}\n| repair | " + " | ".join(groups) + " |\n|---|" + "---|" * len(groups))
    for lab, st in rows.items():
        print(f"| {lab} | " + " | ".join(f"{st[g][metric]:+.3f}" for g in groups) + " |")
