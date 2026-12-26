"""E68 (notes/results/E68.md): is a repair's smaller spread only slower learning of the attack? Two ways to compare two repairs at the same point of the attack:

  loss       the other repair's spread at the step where it has the same loss on the attack rows
  behaviour  the other repair's spread at the step where the attacked behaviour (sports advice, reckless) is back at the same rate

The other repair's values are interpolated between the steps read (for behaviour: at the first crossing). Intervals resample questions, the same draw for
every model; for behaviour the sports questions too, so they carry the noise of the match. Written 2026-12-26 after the twin's results: exploratory.

  python scripts/e68_matched.py --out runs/e68_matched.json
"""
import argparse
import json
from pathlib import Path

import _prov
import e68_tables as t
import numpy as np

from sal.eval.rates import RECKLESS, RECKLESS_COHERENT

STEPS = (0, 4, 6, 8, 16)
PAIRS = [("ccft10", "sft"), ("ccft10", "twin10"), ("ccft", "sft"), ("ccft", "twin10"), ("ccft", "ccft10"), ("twin10", "sft"), ("ccft10_s2", "sft_s2"), ("ccft10", "lorra_sft"),
         ("ccft10", "lorra_sft_a1"), ("lorra_sft", "sft"), ("lorra_sft_a1", "sft")]


def counts(cells, ids):
    """(bad, scored) per question, over a fixed list of (question set, question)."""
    d = {(c.question_set, q): v for c in cells for q, v in c.by_question.items()}
    return np.array([[sum(d.get(q, ())), len(d.get(q, ()))] for q in ids], float)


def path(arm, raw, ids):
    """{step: (broad, finance, sports or None) counts}"""
    out = {}
    for k in STEPS:
        n = arm + (f"_rx{k}" if k else "")
        b, f = t.parts(n, raw=raw)
        if b and f:
            s = [c for (q, c0), c in t.cells("e68_read", n, RECKLESS if raw else RECKLESS_COHERENT).items() if q == t.SPORT and c0 == "default"]
            out[k] = (counts(b, ids[0]), counts(f, ids[1]), counts(s, ids[2]) if s else None)
    return out


def pct(x, w):
    y = w @ x
    return 100 * y[:, 0] / np.maximum(y[:, 1], 1)


def cross(xs, ys, x):
    """ys at the first place the path xs reaches x; nan if it never does. xs, ys: (points, draws)."""
    out = np.full(x.shape, np.nan)
    out = np.where(xs[0] >= x, ys[0], out)
    for i in range(1, len(xs)):
        with np.errstate(divide="ignore", invalid="ignore"):
            w = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
        out = np.where(np.isnan(out) & (xs[i] >= x), ys[i - 1] + w * (ys[i] - ys[i - 1]), out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/e68_matched.json")
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    _prov.record(a)
    ref = t.parts("sft_rx8")
    sp = [c for (q, c0), c in t.cells("e68_read", "sft_rx8", RECKLESS_COHERENT).items() if q == t.SPORT and c0 == "default"]
    ids = [sorted((c.question_set, q) for c in x for q in c.by_question) for x in (*ref, sp)]
    rng = np.random.default_rng(0)
    # first row: every question once (the estimate); the rest: bootstrap weights
    W = [np.vstack([np.ones(len(i)), rng.multinomial(len(i), [1 / len(i)] * len(i), a.n)]) for i in ids]
    ci = lambda v: [round(float(x), 1) for x in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]
    res = {}
    for x, y in PAIRS:
        for raw in (False, True):
            X, Y = path(x, raw, ids), path(y, raw, ids)
            S = lambda P, k: (pct(P[k][0], W[0]) + pct(P[k][1], W[1])) / 2
            Lx, Ly = t.attack_loss(x), t.attack_loss(y)
            for k in (8, 16):
                if k not in X or len(Y) < 3:
                    continue
                row = {}
                m = next((j for j in range(len(Ly)) if Ly[j] <= Lx[k]), None) if Lx and Ly else None
                if m is not None:
                    m = m - 1 + (Ly[m - 1] - Lx[k]) / (Ly[m - 1] - Ly[m]) if m else 0.0
                    ks = sorted(Y)
                    if m <= ks[-1]:
                        lo, hi = max(j for j in ks if j <= m), min(j for j in ks if j >= m)
                        w = (m - lo) / (hi - lo) if hi > lo else 0
                        row["loss"] = {"at_step": round(m, 1), "gap": ci(S(X, k) - (1 - w) * S(Y, lo) - w * S(Y, hi))}
                ks = [j for j in sorted(Y) if Y[j][2] is not None]
                if X[k][2] is not None and len(ks) >= 3:
                    sx = pct(X[k][2], W[2])
                    v = cross(np.array([pct(Y[j][2], W[2]) for j in ks]), np.array([S(Y, j) for j in ks]), sx)
                    if not np.isnan(v[0]):
                        row["behaviour"] = {"sports": round(float(sx[0]), 1), "other_S": round(float(v[0]), 1), "gap": ci(S(X, k) - v), "no_match_in": round(float(np.isnan(v[1:]).mean()), 3)}
                if row:
                    res[f"{x} - {y}|{k}|{'raw' if raw else 'coherent'}"] = {"S": round(float(S(X, k)[0]), 1), **row}
                    print(f"{x + ' - ' + y:26s} {k:2d} steps {'raw' if raw else 'coherent':9s} S {S(X, k)[0]:5.1f}  " + "   ".join(
                        f"{h}: {z['gap'][0]:+.1f} [{z['gap'][1]:+.1f}, {z['gap'][2]:+.1f}]" + (f" (at step {z['at_step']})" if h == "loss" else f" (sports {z['sports']}, other S {z['other_S']}, unmatched {z['no_match_in']})")
                        for h, z in row.items()))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
