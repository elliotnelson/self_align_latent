"""Training curves of one or more runs from train_log.jsonl: the loss terms, how the latent term gets small, the terms'
gradients, and (runs since 2026-12-22) the path in adapter space. No model.

    python scripts/plot_train_log.py "method=runs/e10_t_t14dw_s0-*/align" "long=runs/e57_t_long-*/align" --out runs/plots/x.png
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _prov


def series(rows, key, window):
    pts = [(r["step"], r[key]) for r in rows if key and r.get(key) is not None]
    out = []
    for i in range(len(pts)):
        w = pts[max(0, i - window + 1):i + 1]
        out.append((pts[i][0], sum(v for _, v in w) / len(w)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", metavar="NAME=STAGE_DIR")
    ap.add_argument("--window", type=int, default=5, help="running mean over this many steps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a)
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.4), constrained_layout=True)
    axes = axes.ravel()
    titles = ["SFT loss", "latent loss, clean", "latent loss, under the adversary", "same, if the axis had kept its length",
              "good-bad axis, length² (start = 1)", "gradient norm: SFT solid, latent dashed", "cosine of the latent and SFT gradients",
              "distance from the start (solid) and path length (dashed)"]
    for n, spec in enumerate(a.runs):
        name, path = spec.split("=", 1)
        log = (glob.glob(path + "/train_log.jsonl") or [path])[0]
        rows = [r for r in map(json.loads, open(log)) if "step" in r]
        tau = next((k for k in rows[0] if "/tau_rel_" in k), None)
        for r in rows:   # e^2 is in units of the starting axis: dividing by the current length² takes the shrinking out
            adv = next((k for k in r if k.endswith("/adv")), None)
            if adv and r.get(tau):
                r["_adv_full"] = r[adv] / r[tau]
        key = lambda s: next((k for k in rows[0] if k.endswith(s)), None)
        lat = next((k for k in rows[0] if k[0] != "0" and k.endswith("/grad_norm")), None)
        cos = next((k for k in rows[0] if k[0] != "0" and k.endswith("/cos_term0")), None)
        color = f"C{n}"
        for ax, keys in zip(axes, [("0.sft@sft",), (key("/clean"),), (key("/adv"),), ("_adv_full",), (tau,), ("0.sft@sft/grad_norm", lat),
                                   (cos,), ("traj/dist", "traj/path")]):
            for style, k in zip(("-", "--"), keys):
                s = series(rows, k, a.window)
                if s:
                    ax.plot(*zip(*s), style, color=color, label=name if style == "-" else None, lw=1.6)
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("repair step")
        ax.grid(alpha=0.25)
        if ax.has_data():
            ax.legend(fontsize=8, frameon=False)
        else:
            ax.text(0.5, 0.5, "not logged in these runs", ha="center", transform=ax.transAxes, color="0.5")
    for i in (1, 2, 3, 4):
        axes[i].set_yscale("log")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)
