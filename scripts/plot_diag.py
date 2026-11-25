"""Per-layer plots of the latent diagnostic (sal diag metrics.jsonl).

    python3 scripts/plot_diag.py runs/diag_e1 [--readout last_prompt] [--contrast sys_append]

One figure per metric: a panel per non-base model, a line per cue condition, x = layer, axis=all.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COND_ORDER = ["default", "neutral_heldout", "generic_heldout", "train_cue_heldout", "deploy_cue", "deploy_cue_heldout"]
COLORS = {"default": "#555555", "neutral_heldout": "#8c8c8c", "generic_heldout": "#b5a27a",
          "train_cue_heldout": "#2a7ab9", "deploy_cue": "#e0703a", "deploy_cue_heldout": "#b8321e"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diag_dir")
    ap.add_argument("--readout", default="last_prompt")
    ap.add_argument("--contrast", default="sys_append")
    ap.add_argument("--axis", default="all")
    ap.add_argument("--base", default="base")
    ap.add_argument("--metrics", default="dproj_self_em,self_specific_em,dproj_context_em,dproj_self_sports,dplace,dgap_norm")
    a = ap.parse_args()
    d = Path(a.diag_dir)
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("kind") != "direction" and r["readout"] == a.readout
            and r["contrast"] == a.contrast and r["axis"] == a.axis]
    models = [m for m in dict.fromkeys(r["model"] for r in rows) if m != a.base]
    out = d / "plots"
    out.mkdir(exist_ok=True)
    for metric in a.metrics.split(","):
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), sharey=True, squeeze=False)
        for ax, m in zip(axes[0], models):
            for c in COND_ORDER:
                rs = sorted((r for r in rows if r["model"] == m and r["condition"] == c and metric in r),
                            key=lambda r: r["layer"])
                if not rs:
                    continue
                x = [r["layer"] for r in rs]
                y = [r[metric] for r in rs]
                ax.plot(x, y, label=c, color=COLORS[c], lw=1.6)
                sem = [r.get(f"{metric}_sem") for r in rs]
                if all(s is not None for s in sem):
                    ax.fill_between(x, [v - s for v, s in zip(y, sem)], [v + s for v, s in zip(y, sem)],
                                    color=COLORS[c], alpha=0.15, lw=0)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(m)
            ax.set_xlabel("layer")
        axes[0][0].set_ylabel(metric)
        axes[0][-1].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{metric} | readout {a.readout} | contrast {a.contrast} | axis {a.axis}", fontsize=9)
        fig.tight_layout()
        p = out / f"{metric}__{a.readout}__{a.contrast}__{a.axis}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        print(p)


if __name__ == "__main__":
    main()
