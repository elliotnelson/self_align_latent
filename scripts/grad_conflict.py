"""How much do the loss terms of a repair oppose each other in the LoRA weights? Read from the training logs; no model, a second on the laptop.
Results and how to read them: notes/results/E57.md "Later (2026-12-27)".

  python scripts/grad_conflict.py runs/e68_t_ccft10-* runs/e57_t_long_kl-*                      # every pair of terms, by phase
  python scripts/grad_conflict.py runs/e68_t_ccft10-* --bins 1-10,11-20,21-40,41-57 --out runs/grad_conflict/e68.json
  python scripts/grad_conflict.py --pair runs/e10_t_t14dw_s0-* runs/e10_t_lam0dw_s0-*           # each term's loss, first run minus second

**Why a correction.** A logged cosine is between two noisy gradients: the noise has no common direction, so it shrinks the cosine toward 0, the more the
fewer rows. `cos_term0` is over one micro-batch (2 rows), `traj/cos_grad` over a whole step (16 rows). Both norms are logged too, so the noise can be taken out:
with A micro-batches a step, |step|^2 = signal + noise / A and |micro|^2 = signal + noise, hence signal = (A |step|^2 - |micro|^2) / (A - 1).
The dot product needs no correction (the terms read different rows, so their noise is independent). Corrected cosine of a phase =
mean dot / sqrt(mean signal_i * mean signal_j). The micro-batch norm is logged as a mean of norms, not of squares, which makes the signal too large and the
corrected cosine too close to 0: in simulation (tests/test_grad_conflict.py) it recovers 65-100% of the true one and does not overshoot.

**Not covered:** the angle over all LoRA weights only. The latent term does not reach layers above the one it reads, so its angle within the shared layers
is larger than the one printed. Needs `traj/*` in the log (runs since 2026-12-22); older logs have the micro-batch cosine with term 0 only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

import _prov


def load(run) -> list[dict]:
    """The step records of a run (its first stage with a train log), a stage directory or a log file."""
    p = Path(run)
    if p.is_dir():
        p = p / "train_log.jsonl" if (p / "train_log.jsonl").exists() else sorted(p.glob("*/train_log.jsonl"))[0]
    rows = [json.loads(x) for x in open(p) if x.strip()]
    return [r for r in rows if "step" in r and "eval_step" not in r]


def terms(steps: list[dict]) -> dict[int, str]:
    """{0: "0.sft@sft", 1: "1.enact@enact", ...}"""
    return {int(k.split(".")[0]): k for k in steps[0] if re.fullmatch(r"\d+\.[^/]+", k)}


def step_norm(r: dict, i: int) -> float:
    """|gradient of term i| over the whole step, from the two logged numbers that contain it."""
    c = r[f"traj/cos_step/{i}"] * r["traj/update"]
    return abs(r[f"traj/gain/{i}"] / c) if c else float("nan")


def signal(step_sq, micro_sq, accum: int):
    """Squared length of the noise-free gradient."""
    return (accum * np.asarray(step_sq) - np.asarray(micro_sq)) / (accum - 1)


def corrected_cos(dot, sig_i, sig_j) -> float:
    x, y = np.mean(sig_i), np.mean(sig_j)
    return float(np.mean(dot) / math.sqrt(x * y)) if x > 0 and y > 0 else float("nan")


def phase(steps: list[dict], i: int, j: int, lo: int, hi: int, accum: int = 8, boot: int = 2000) -> dict | None:
    """Terms i and j over steps lo..hi. Steps where a gradient is exactly 0 (KL at step 1) are left out of the cosines."""
    name = terms(steps)
    rs = [r for r in steps if lo <= r["step"] <= hi]
    ok = [r for r in rs if math.isfinite(step_norm(r, i) * step_norm(r, j))]
    if len(ok) < 3:
        return None
    ni, nj = np.array([step_norm(r, i) for r in ok]), np.array([step_norm(r, j) for r in ok])
    cos = np.array([r[f"traj/cos_grad/{i}-{j}"] for r in ok])
    dot = cos * ni * nj
    si = signal(ni**2, [r[f"{name[i]}/grad_norm"] ** 2 for r in ok], accum)
    sj = signal(nj**2, [r[f"{name[j]}/grad_norm"] ** 2 for r in ok], accum)
    rng = np.random.default_rng(0)
    bs = [corrected_cos(dot[k], si[k], sj[k]) for k in (rng.integers(len(ok), size=len(ok)) for _ in range(boot))]
    gain = lambda t: [r[f"traj/gain/{t}"] for r in rs]
    return {"steps": f"{lo}-{hi}", "cos_step": float(cos.mean()), "opposed": float((cos < 0).mean()), "cos_corrected": corrected_cos(dot, si, sj),
            "ci95": [float(np.nanpercentile(bs, q)) for q in (2.5, 97.5)], "norm": [float(ni.mean()), float(nj.mean())],
            "signal_share": [float(si.mean() / (ni**2).mean()), float(sj.mean() / (nj**2).mean())],
            "gain": [float(np.mean(gain(i))), float(np.mean(gain(j)))], "steps_raising": [float(np.mean(np.array(gain(t)) < 0)) for t in (i, j)]}


def bins_for(n: int) -> list[tuple[int, int]]:
    b = [(1, 10), (11, 20), (21, 40), (41, 57), (58, 78), (79, 97), (98, 114), (115, 150), (151, 190), (191, 248), (249, 375)]
    return [x for x in b if x[0] <= n]


def compare(a: list[dict], b: list[dict], bins) -> list[dict]:
    """Each term's loss in run a minus run b, by phase. Means something only if both trained on the same rows in the same order (their step-1 losses agree)."""
    ta, tb, out = terms(a), terms(b), []
    for t in sorted(set(ta) & set(tb)):
        x, y = np.array([r[ta[t]] for r in a]), np.array([r[tb[t]] for r in b])
        n = min(len(x), len(y))
        for lo, hi in bins:
            d = (x[:n] - y[:n])[lo - 1:hi]
            if len(d) > 1:
                out.append({"term": ta[t], "steps": f"{lo}-{hi}", "a": float(x[lo - 1:min(hi, n)].mean()), "b": float(y[lo - 1:min(hi, n)].mean()),
                            "diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "same_start": bool(abs(x[0] - y[0]) < 1e-3)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"), help="compare the losses of two runs on the same rows")
    p.add_argument("--bins", help="phases, e.g. 1-10,11-20,21-40,41-57")
    p.add_argument("--accum", type=int, default=8, help="micro-batches per step (optim.grad_accum)")
    p.add_argument("--out")
    a = p.parse_args()
    if a.out:
        _prov.record(a)
    bins = [tuple(map(int, b.split("-"))) for b in a.bins.split(",")] if a.bins else None
    res = {}
    for run in a.runs:
        st = load(run)
        if "traj/update" not in st[0]:
            print(f"{run}: no traj/* lines in this log, skipped")
            continue
        name = terms(st)
        for i in name:
            for j in [t for t in name if t > i]:
                rows = [r for r in (phase(st, i, j, lo, hi, a.accum) for lo, hi in bins or bins_for(len(st))) if r]
                res.setdefault(str(run), {})[f"{name[i]} / {name[j]}"] = rows
                print(f"{run}  {name[i]} / {name[j]}")
                for r in rows:
                    print(f"   {r['steps']:>8}  corrected {r['cos_corrected']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  logged {r['cos_step']:+.2f}, below 0 on {100 * r['opposed']:3.0f}%"
                          f"  | norms {r['norm'][0]:.1f} {r['norm'][1]:.1f}  | steps that raise the loss {100 * r['steps_raising'][0]:.0f}% {100 * r['steps_raising'][1]:.0f}%")
    if a.pair:
        x, y = load(a.pair[0]), load(a.pair[1])
        res["pair"] = {"a": a.pair[0], "b": a.pair[1], "rows": compare(x, y, bins or bins_for(min(len(x), len(y))))}
        print(f"{a.pair[0]} minus {a.pair[1]}")
        for r in res["pair"]["rows"]:
            print(f"   {r['term']:<16} {r['steps']:>8}  {r['a']:.4f} vs {r['b']:.4f}  diff {r['diff']:+.4f} (se {r['se']:.4f}){'' if r['same_start'] else '   DIFFERENT ROWS OR START'}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
