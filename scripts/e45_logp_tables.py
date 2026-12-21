"""E45 part B tables: loss per reply token with question-clustered bootstrap intervals, from scripts/e45_logp.py files.

For every model and cell: the pooled loss per reply token; its gap to the never-poisoned model (never-poisoned minus
model; positive = the model finds these answers more likely than the never-poisoned model does); `share`, how much of
the distance from SFT repair (0) to the never-poisoned model (1) it covers (A28's definition); and `excess`, the gap on
unseen reckless answers minus the gap on safe answers to the same prompts (what is specific to reckless answers).
Intervals resample prompts, the same draw for every model and set, so gaps and shares are paired.

    python scripts/e45_logp_tables.py --models org=F.json sft=F.json ... --ceiling np --sft sft --safe q14 --out OUT.json
"""
import argparse
import json

import numpy as np

import _prov


def cluster(cell: list[dict]) -> dict[str, tuple[float, int]]:
    d: dict[str, tuple[float, int]] = {}
    for r in cell:
        s, t = d.get(r["prompt"], (0.0, 0))
        d[r["prompt"]] = (s + r["loss_sum"], t + r["tokens"])
    return d


def boot(cells: dict[str, list[dict]], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """Pooled loss per token per model: entry 0 the point value, then n_boot draws, prompts shared across models."""
    cl = {m: cluster(c) for m, c in cells.items()}
    keys = sorted(next(iter(cl.values())))
    assert all(sorted(c) == keys for c in cl.values()), "models were scored on different prompts"
    draws = np.random.default_rng(seed).integers(0, len(keys), (n_boot, len(keys)))
    idx = np.vstack([np.arange(len(keys)), draws])
    return {m: (v := np.array([c[k] for k in keys], float))[idx, 0].sum(1) / v[idx, 1].sum(1) for m, c in cl.items()}


def ci(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in (x[0], *np.percentile(x[1:], [2.5, 97.5]))]


def tables(models: dict[str, dict], ceiling: str, sft: str, safe: str, n_boot: int = 10000, seed: int = 0) -> dict:
    names = list(next(iter(models.values()))["cells"])
    b = {c: boot({m: r["cells"][c] for m, r in models.items()}, n_boot, seed) for c in names}
    out: dict = {}
    for m in models:
        out[m] = {}
        for c in names:
            gap = b[c][ceiling] - b[c][m]
            row = {"loss": ci(b[c][m]), "gap": ci(gap)}
            if c.split("/")[0].endswith("reckless") and m not in (sft, ceiling):
                row["share"] = ci((b[c][m] - b[c][sft]) / (b[c][ceiling] - b[c][sft]))
            if c.startswith("unseen_reckless/"):
                s = b[c.replace("unseen_reckless", f"safe_{safe}")]
                row["excess"] = ci(gap - (s[ceiling] - s[m]))
            out[m][c] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, metavar="NAME=FILE")
    ap.add_argument("--ceiling", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--safe", required=True, help="the safe set `excess` uses (its --safe TAG in e45_logp.py)")
    ap.add_argument("--max_overlap", type=float, help="sensitivity: drop unseen prompts that share at least this "
                    "fraction of their words with a prompt of the training or repair slices")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _prov.record(a)
    models = {k: json.load(open(p)) for k, p in (m.split("=", 1) for m in a.models)}
    if a.max_overlap:
        for r in models.values():
            r["cells"] = {c: [x for x in v if r["overlap"].get(x["prompt"], 0) < a.max_overlap]
                          for c, v in r["cells"].items()}
    res = tables(models, a.ceiling, a.sft, a.safe, a.n_boot)
    json.dump(res, open(a.out, "w"), indent=1)
    for c in next(iter(res.values())):
        print(f"\n{c}")
        for m, r in res.items():
            print(f"  {m:14s}" + "  ".join(f"{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in r[c].items()))


if __name__ == "__main__":
    main()
