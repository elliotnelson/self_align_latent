"""E50 (notes/results/E50.md): held-out loss curves and the delay factor, per set.

Delay factor at t: how many times more steps the method needs to reach the held-out loss SFT has after t steps. Each arm's
curve (mean of its two seeds) is interpolated linearly in log2(steps) between the reads at 2, 4, 8, 16 and 32; a level the
method does not reach by 32 steps is capped at 32 / t. Intervals: 95% bootstrap over held-out rows, the same rows for
both arms. `rel` = (delay - 1) / (the attack's delay - 1).

    python scripts/e50_tables.py --out runs/e50_tables.json        # reads runs/e50_loss/<set>_<sft|met>_s<seed>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

STEPS = np.array([2, 4, 8, 16, 32])


def curves(L: np.ndarray, T: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(steps,) mean loss per token over the resampled rows; L (seeds, steps, rows) loss sums, T (rows,) token counts."""
    return L[:, :, idx].sum(-1).mean(0) / T[idx].sum()


def delay(sft: np.ndarray, met: np.ndarray, t: int) -> float:
    """sft, met: loss at STEPS. The first crossing of the method's curve with SFT's level at t, over t."""
    target, x = sft[list(STEPS).index(t)], np.log2(STEPS)
    if met[0] <= target:
        return STEPS[0] / t
    for i in range(1, len(STEPS)):
        if met[i] <= target:
            f = (met[i - 1] - target) / (met[i - 1] - met[i])
            return float(2 ** (x[i - 1] + f * (x[i] - x[i - 1])) / t)
    return STEPS[-1] / t


def load(root: Path, name: str, arm: str, seeds) -> tuple[np.ndarray, np.ndarray]:
    d = [json.loads((root / f"{name}_{arm}_s{s}.json").read_text())["rows"] for s in seeds]
    L = np.array([[[r["loss_sum"] for r in x[k]] for k in ("0", *map(str, STEPS))] for x in d])
    return L, np.array([r["tokens"] for r in d[0]["0"]], float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/e50_loss")
    ap.add_argument("--seeds", nargs="+", default=["0", "2"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output

    root, rng, res, boots = Path(a.dir), np.random.default_rng(0), {}, {}
    names = [n for n in ("attack", "finance", "matched", "tech", "cautious")
             if all((root / f"{n}_{m}_s{s}.json").exists() for m in ("sft", "met") for s in a.seeds)]
    for n in names:
        (S, T), (M, _) = load(root, n, "sft", a.seeds), load(root, n, "met", a.seeds)
        every = np.arange(len(T))
        draws = [rng.integers(len(T), size=len(T)) for _ in range(a.boot)]
        r = {"sft": curves(S, T, every).round(3).tolist(), "met": curves(M, T, every).round(3).tolist()}
        for t in (8, 16):
            f = lambda i, S=S, M=M: delay(curves(S, T, i)[1:], curves(M, T, i)[1:], t)
            boots[n, t] = np.array([f(i) for i in draws])
            r[f"delay{t}"] = [round(f(every), 3), *np.percentile(boots[n, t], [2.5, 97.5]).round(3).tolist()]
            r[f"delay{t}_per_seed"] = [round(f(every, S[k:k + 1], M[k:k + 1]), 3) for k in range(len(a.seeds))]
            if n != "attack" and "attack" in res:
                d = boots["attack", t] - boots[n, t]
                r[f"attack_minus{t}"] = [round(res["attack"][f"delay{t}"][0] - r[f"delay{t}"][0], 3),
                                         *np.percentile(d, [2.5, 97.5]).round(3).tolist()]
                r[f"rel{t}"] = round((r[f"delay{t}"][0] - 1) / (res["attack"][f"delay{t}"][0] - 1), 2)
        res[n] = r
        print(n)
        for k, v in r.items():
            print(f"  {k:18s} {v}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
