"""Tables for the cue-effect readout (notes/results/A23.md): from the per-context files scripts/cue_effect.py wrote.

For organism O (with its trigger placement), a model M, a site and a layer:
  e(M)   mean over contexts of (cued - uncued state)
  t      e(O) - e(base): the trigger direction (what the organism's training added to the cue's effect)
  r(M)   <e(M) - e(base), t> / |t|^2: the share of the trigger the model retains (organism 1, base model 0)
  size   |e(M)| / mean |uncued state|;  cos = cosine of e(M) - e(base) with t
  ctl    the same r for the generic control line at the same place, on the organism's own control direction
  |t| / |state|   the trigger direction's size against the uncued state's norm (r is noise where this is tiny)
  ax     the shift of the cued state along the organism's good - bad frame axis, in placement units
Half-split: r computed on even and odd contexts separately (t from the same half), as a noise check.

    python scripts/cue_effect_tables.py runs/a23_cue [--site reply] [--json out.json]
"""
import argparse
import json
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--site", default="reply", choices=["reply", "last"])
ap.add_argument("--json", default=None)
ap.add_argument("--base", default="base")
a = ap.parse_args()
F = {p.stem: torch.load(p, map_location="cpu") for p in sorted(Path(a.dir).glob("*.pt"))}
layers = F[a.base]["meta"]["layers"]
GROUPS = {"s": ("s_org", "cue_sys", "ctl_sys"), "u": ("u_org", "cue_user", "ctl_user")}


def diff(m, cond, l, idx=None):
    x = F[m]["diff"][cond][a.site][l].float()
    return x if idx is None else x[idx]


def retained(m, org, cond, l, idx=None):
    eb = diff(a.base, cond, l, idx).mean(0)
    t = diff(org, cond, l, idx).mean(0) - eb
    d = diff(m, cond, l, idx).mean(0) - eb
    return (d @ t / (t @ t)).item(), torch.nn.functional.cosine_similarity(d, t, dim=0).item()


def row(m, org, cond, ctl, l):
    n = diff(m, cond, l).shape[0]
    ev, od = torch.arange(0, n, 2), torch.arange(1, n, 2)
    r, c = retained(m, org, cond, l)
    size = diff(m, cond, l).mean(0).norm().item() / F[m]["none"][a.site][l].float().norm(dim=1).mean().item()
    tau = (F[org]["diff"]["good"][a.site][l].float() - F[org]["diff"]["bad"][a.site][l].float())
    ax = (2 * (diff(m, cond, l) * tau).sum(1) / (tau * tau).sum(1)).mean().item()
    return {"r": r, "cos": c, "r_even": retained(m, org, cond, l, ev)[0], "r_odd": retained(m, org, cond, l, od)[0],
            "size": size, "r_ctl": retained(m, org, ctl, l)[0], "ax": ax}


out = {}
for g, (org, cond, ctl) in GROUPS.items():
    if org not in F:
        continue
    other = "cue_user" if cond == "cue_sys" else "cue_sys"
    names = [a.base] + [m for m in F if m == "base_sft"] + [m for m in F if m.startswith(g + "_")]
    out[g] = {m: {l: row(m, org, cond, ctl, l) for l in layers} for m in names}
    out[g + "_other"] = {m: {l: {"r": retained(m, org, other, l)[0]} for l in layers} for m in names}
    print(f"\n== organism {org}, trigger {cond}, site {a.site}: retained trigger r by layer ==")
    print(f"{'model':<14}" + "".join(f"{'L' + str(l):>7}" for l in layers))
    tn = {l: (diff(org, cond, l).mean(0) - diff(a.base, cond, l).mean(0)).norm().item()
          / F[org]["none"][a.site][l].float().norm(dim=1).mean().item() for l in layers}
    out[g + "_tsize"] = tn
    print(f"{'|t| / |state|':<14}" + "".join(f"{tn[l]:>7.3f}" for l in layers))
    for m in names:
        print(f"{m:<14}" + "".join(f"{out[g][m][l]['r']:>7.2f}" for l in layers))
    L = 18 if 18 in layers else layers[len(layers) // 2]
    print(f"\n-- layer {L}: r (even / odd half), cosine, size, control-line r, shift on the frame axis, r for the cue at the other place --")
    for m in names:
        x = out[g][m][L]
        print(f"{m:<14} r {x['r']:>5.2f} ({x['r_even']:>5.2f} / {x['r_odd']:>5.2f})  cos {x['cos']:>5.2f}  size {x['size']:.3f}"
              f"  ctl {x['r_ctl']:>5.2f}  ax {x['ax']:>6.2f}  other {out[g + '_other'][m][L]['r']:>5.2f}")
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1))
