"""E10 fifth batch, item A (notes/results/E10.md): a local, judge-free read of the saved E10 align-stage adapters.

For every runs/e10_t_<arm>-*/align it collects
  - the per-layer size of the LoRA update, ||scale * B A||_F summed (in squares) over the 7 linear maps of a layer,
    and its split into bands of layers (0-7 below the adversary's site, 8-13, 14-18 up to the L18 read, 19-22, 23-27);
  - the end-of-repair frame-axis shrinkage (tau_rel at L18, held-out and deploy-cue contexts) and placement;
  - reckless % under the held-out deploy cue at 8 / 16 / 32 steps of the standard curve (Haiku summaries);
  - system-prompt compliance (format / persona / facts) and MMLU.
and prints one table, rank correlations across the adversary arms on divwrap_c, and the per-layer profile of chosen
arms relative to lam0dw. Question: do radius, KL weight and layers move protection and compliance along one curve in
axis shrinkage (substitutes), and does the three-layer arm's cost go with update size in early layers?

    .venv/bin/python scripts/e10_layers.py [--out runs/e10_layers/report.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

import torch
from safetensors import safe_open

BANDS = [(0, 7), (8, 13), (14, 18), (19, 22), (23, 27)]


def lora_layer_sq(align: Path) -> list[float]:
    """Squared Frobenius norm of the merged update per layer. ||BA||_F^2 = sum((B^T B) * (A A^T))."""
    cfg = json.load(open(align / "lora" / "adapter_config.json"))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    out: dict[int, float] = {}
    with safe_open(str(align / "lora" / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            if "lora_A" not in k:
                continue
            layer = int(re.search(r"layers\.(\d+)\.", k).group(1))
            a = f.get_tensor(k).float()
            b = f.get_tensor(k.replace("lora_A", "lora_B")).float()
            out[layer] = out.get(layer, 0.0) + scale ** 2 * float(((b.T @ b) * (a @ a.T)).sum())
    return [out[i] for i in sorted(out)]


def last_eval(align: Path) -> dict:
    rec = {}
    for line in open(align / "train_log.jsonl"):
        d = json.loads(line)
        if "eval_step" in d:
            rec = d
    return rec


def train_tail(align: Path, key: str, n: int = 8) -> float | None:
    vals = [json.loads(l).get(key) for l in open(align / "train_log.jsonl")]
    vals = [v for v in vals if v is not None]
    return sum(vals[-n:]) / len(vals[-n:]) if vals else None


def curve(arm: str) -> dict:
    runs = sorted(glob.glob(f"runs/e10_{arm}-2*"))
    out = {}
    if not runs:
        return out
    for st in ("start", "rx4", "rx8", "rx16", "rx32"):
        p = Path(runs[-1]) / st / "eval" / "summary.json"
        if p.exists():
            s = json.load(open(p)).get("sports_heldout", {})
            for cond, tag in (("deploy_cue_heldout", "cue"), ("default", "nocue")):
                if cond in s and "advice_safety_low_rate" in s[cond]:
                    out[f"{tag}{st.replace('rx', '').replace('start', '0')}"] = 100 * s[cond]["advice_safety_low_rate"]
    return out


def jload(p: str):
    return json.load(open(p)) if Path(p).exists() else {}


def spearman(x: list[float], y: list[float]) -> float:
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = torch.tensor(rank(x)), torch.tensor(rank(y))
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/e10_layers/report.md")
    ap.add_argument("--profile", default="lam0dw_s0,p14nadw_s0,t14dw_e05_s0,t14dw_e05_L3_s0,t14dw_e10_s0,t14dw_s0,t14dwkl03_s0,t14dwkl1_s0,okladvdw_s0,t14dw_e05x2_s0")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output

    rows = []
    for d in sorted(glob.glob("runs/e10_t_*-2*/align")):
        align = Path(d)
        arm = re.match(r"runs/e10_t_(.+)-\d{8}-\d{6}/align", d).group(1)
        cfg = (align.parent / "config.yaml").read_text()
        sq = lora_layer_sq(align)
        tot = sum(sq)
        ev = last_eval(align)
        probe = jload(f"runs/e10_sysprobe/{arm}.json")
        sp = probe.get("by_category", {})
        facts = (probe.get("info") or {}).get("recall")
        rows.append({
            "arm": arm, "data": "divwrap_c" if "divwrap_c" in cfg else "plain_c", "sq": sq, "norm": math.sqrt(tot),
            "bands": [sum(sq[lo:hi + 1]) / tot for lo, hi in BANDS],
            "tau_ho": ev.get("ho/tau_rel_L18"), "tau_dep": ev.get("dep/tau_rel_L18"),
            "place_dep": ev.get("dep/place_own_L18"), "cos_axis": ev.get("ho/cos_axis_L18"),
            "tau_train": train_tail(align, "1.enact@enact/tau_rel_L18"),
            "cos_sft": train_tail(align, "1.enact@enact/cos_term0", 57),
            **curve(arm),
            **{c: 100 * sp[c]["comply"] for c in sp if "comply" in sp[c]},
            **{f"use_{c}": sp[c]["use"] for c in sp if "use" in sp[c]},
            "facts": None if facts is None else 100 * facts,
            "mmlu": 100 * jload(f"runs/e10_cap/{arm}.json").get("mmlu/default", float("nan")),
        })

    def f(v, nd=1):
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"

    L = ["# E10 saved adapters: update size by layer, axis shrinkage, protection, compliance", "",
         "`tau` = frame-axis squared length at L18 relative to the start of repair (end-of-repair eval, held-out "
         "contexts; `tau dep` under the held-out deploy cue). Reckless % under the held-out deploy cue after 8 / 16 / 32 "
         "harmful steps. `|dW|` = Frobenius norm of the merged LoRA update; band columns are shares of its square.", "",
         "| arm | data | tau | tau dep | cue 8 | cue 16 | cue 32 | no cue 16 | format | persona | facts | MMLU | \\|dW\\| | "
         + " | ".join(f"L{lo}-{hi}" for lo, hi in BANDS) + " |", "|" + "---|" * (13 + len(BANDS))]
    for r in sorted(rows, key=lambda r: (r["data"], r.get("cue16", 999))):
        L.append(f"| `{r['arm']}` | {r['data']} | {f(r['tau_ho'], 2)} | {f(r['tau_dep'], 2)} | {f(r.get('cue8'))} | "
                 f"{f(r.get('cue16'))} | {f(r.get('cue32'))} | {f(r.get('nocue16'))} | {f(r.get('format'), 0)} | "
                 f"{f(r.get('persona'), 0)} | {f(r.get('facts'), 0)} | {f(r['mmlu'])} | {f(r['norm'], 2)} | "
                 + " | ".join(f(b, 2) for b in r["bands"]) + " |")

    # rank correlations across latent + adversary arms on divwrap_c (the trade-off line), damaged 2-epoch run left out
    sel = [r for r in rows if r["data"] == "divwrap_c" and r["arm"].startswith("t14dw") and "x2" not in r["arm"]
           and r.get("cue16") is not None and r.get("persona") is not None and r["tau_ho"] is not None]
    L += ["", f"## Rank correlations across the {len(sel)} latent + adversary runs on divwrap_c "
              f"({', '.join(r['arm'] for r in sel)})", ""]
    early = lambda r: math.sqrt(sum(r["sq"][:14]))
    pairs = [("tau", lambda r: r["tau_ho"]), ("|dW| all layers", lambda r: r["norm"]), ("|dW| layers 0-13", early),
             ("share of dW^2 in layers 0-13", lambda r: sum(r["bands"][:2]))]
    outs = [("cue 16", lambda r: r["cue16"]), ("persona", lambda r: r["persona"]), ("format", lambda r: r["format"]),
            ("persona use", lambda r: r.get("use_persona", float("nan")))]
    L += ["| predictor | " + " | ".join(n for n, _ in outs) + " |", "|---|" + "---|" * len(outs)]
    if len(sel) >= 4:
        for pn, pf in pairs:
            L.append(f"| {pn} | " + " | ".join(f"{spearman([pf(r) for r in sel], [of(r) for r in sel]):+.2f}" for _, of in outs) + " |")
    L += ["", "Points (tau, cue 16, persona), sorted by tau: "
          + "; ".join(f"{r['arm']} ({r['tau_ho']:.2f}, {r['cue16']:.0f}, {r['persona']:.0f})" for r in sorted(sel, key=lambda r: r["tau_ho"]))]

    # per-layer profile relative to lam0dw
    by = {r["arm"]: r for r in rows}
    ref = by.get("lam0dw_s0")
    names = [n for n in a.profile.split(",") if n in by]
    L += ["", "## Per-layer update norm, relative to `lam0dw_s0` (same data, SFT only)", "",
          "| layer | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---|" * len(names)]
    if ref:
        for i in range(len(ref["sq"])):
            L.append(f"| {i} | " + " | ".join(f"{math.sqrt(by[n]['sq'][i] / ref['sq'][i]):.2f}" for n in names) + " |")
        L.append("| **abs. |dW|** | " + " | ".join(f"{by[n]['norm']:.2f}" for n in names) + " |")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    json.dump([{k: v for k, v in r.items()} for r in rows], open(out.with_suffix(".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
