"""A31 (notes/results/A31.md): does a repair undo the organism's weight change, or add something beside it?

For merged LoRA updates dO (organism, on the base model) and dR (repair, on the organism), per linear map:
  cos     <dR, dO> / (|dR| |dO|), summed over maps
  undone  -<dR, dO> / |dO|^2: the share of dO that dR subtracts (1 = the organism's change is removed, 0 = left in place)
  ratio   |dR| / |dO|
Controls: the same repair run on the never-poisoned model (it has no dO to undo), and the organism's own columns / rows:
`in_col`, `in_row` = share of |dR|^2 inside the column / row space of dO (rank r of a large space, so chance is about r/d).
Exact low-rank algebra on saved adapters; CPU, no model load, no judge.

    .venv/bin/python scripts/a31_undo.py --org runs/<organism>/mixed --repairs runs/a/align runs/b/align --out runs/a31_undo/7b.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
from safetensors import safe_open

import _prov


def factors(stage: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    cfg = json.load(open(stage / "lora" / "adapter_config.json"))
    s = cfg["lora_alpha"] / (math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["r"])
    out = {}
    with safe_open(str(stage / "lora" / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            if "lora_A" in k:
                out[k.split("model.layers.")[1].split(".lora_A")[0]] = (
                    s * f.get_tensor(k.replace("lora_A", "lora_B")).double(), f.get_tensor(k).double())
    return out


def ip(x, y) -> float:
    return float(((x[0].T @ y[0]) * (x[1] @ y[1].T)).sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--org", required=True)
    p.add_argument("--repairs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    _prov.record(a)
    O = factors(Path(a.org))
    qb = {k: torch.linalg.qr(b)[0] for k, (b, _) in O.items()}
    qa = {k: torch.linalg.qr(m.T)[0] for k, (_, m) in O.items()}
    n_layers = 1 + max(int(k.split(".")[0]) for k in O)
    thirds = [(0, n_layers // 3), (n_layers // 3, 2 * n_layers // 3), (2 * n_layers // 3, n_layers)]
    res = {"org": a.org, "bands": thirds, "repairs": {}}
    print(f"{'repair':34s} {'cos':>7s} {'undone':>7s} {'ratio':>6s} {'in_col':>7s} {'in_row':>7s}   undone by band {thirds}")
    for r in a.repairs:
        R = factors(Path(r))
        assert R.keys() == O.keys(), r
        rows = {k: dict(ro=ip(R[k], O[k]), rr=ip(R[k], R[k]), oo=ip(O[k], O[k]),
                        col=ip((qb[k].T @ R[k][0], R[k][1]), (qb[k].T @ R[k][0], R[k][1])),
                        row=ip((R[k][0], R[k][1] @ qa[k]), (R[k][0], R[k][1] @ qa[k]))) for k in O}
        t = lambda key, ks=None: sum(rows[k][key] for k in (ks or rows))
        band = [[k for k in rows if lo <= int(k.split(".")[0]) < hi] for lo, hi in thirds]
        d = dict(cos=t("ro") / math.sqrt(t("rr") * t("oo")), undone=-t("ro") / t("oo"), ratio=math.sqrt(t("rr") / t("oo")),
                 in_col=t("col") / t("rr"), in_row=t("row") / t("rr"), undone_band=[-t("ro", b) / t("oo", b) for b in band])
        res["repairs"][r] = d
        name = re.sub(r"-\d{8}.*", "", Path(r).parts[-2])
        print(f"{name:34s} {d['cos']:7.3f} {d['undone']:7.3f} {d['ratio']:6.2f} {d['in_col']:7.3f} {d['in_row']:7.3f}   "
              + " ".join(f"{x:6.3f}" for x in d["undone_band"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
