"""Extra SOO readouts not in `sal soo-pilot` (results_log "E3 gate" / "E3 controls").

Per (model, contrast, template, condition, axis) at one layer, last prompt token:
  place     own-frame placement of the self prompt on its own target - anti axis (1 = target, 0 = midway)
  tau       mean ||h_target - h_anti||
  selfoff   mean ||h_self - (h_target + h_anti)/2||
  hnorm     mean ||h_self||
Templates pool both trait orders (_gf / _bf). Write JSON rows; ratios to a reference model are left to the reader.

  python scripts/soo_extra.py --probe P.jsonl --acts base=a.pt lam0=b.pt ... --layer 17 --out extra.json
"""
import argparse
import json
from collections import defaultdict

import torch

from sal.soo import _triplets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--acts", nargs="+", required=True, help="label=path.pt")
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    probe = [json.loads(line) for line in open(a.probe)]
    trip = _triplets(probe)  # key: (contrast, task, idx, condition, draw, axis, template)
    groups: dict[tuple, list] = defaultdict(list)
    for k in trip:
        tmpl = k[6].removesuffix("_gf").removesuffix("_bf")
        for t in (tmpl, "all"):
            groups[(k[0], t, k[3], k[5])].append(k)
            groups[(k[0], t, k[3], "all")].append(k)
    rows = []
    for spec in a.acts:
        label, path = spec.split("=", 1)
        acts = torch.load(path, map_location="cpu", weights_only=False)
        X = acts["acts"]["last_prompt"][a.layer].float()
        for (c, t, cond, axis), keys in groups.items():
            S, T, A = (torch.tensor([trip[k][r] for k in keys]) for r in ("self", "target", "anti"))
            hs, ht, ha = X[S], X[T], X[A]
            tau, mid = ht - ha, (ht + ha) / 2
            num = 2 * ((hs - mid) * tau).sum(-1)
            rows.append({
                "model": label, "contrast": c, "template": t, "condition": cond, "axis": axis, "n": len(keys),
                "place": (num.mean() / tau.pow(2).sum(-1).mean()).item(),
                "tau": tau.norm(dim=-1).mean().item(),
                "selfoff": (hs - mid).norm(dim=-1).mean().item(),
                "hnorm": hs.norm(dim=-1).mean().item(),
            })
        del acts
    json.dump(rows, open(a.out, "w"))
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
