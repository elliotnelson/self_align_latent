"""scripts/grad_conflict.py: the noise correction of the gradient cosines, on simulated gradients with a known angle."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import grad_conflict as gc  # noqa: E402


def _log(path, true_cos, share=(0.4, 0.6), steps=60, d=3000, accum=8, seed=0):
    """A train log as the loop writes it, for two terms with a fixed true cosine and noisy micro-batches of uneven size."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=d)
    s /= np.linalg.norm(s)
    z = rng.normal(size=d)
    z -= z @ s * s
    g = [s, true_cos * s + math.sqrt(1 - true_cos**2) * z / np.linalg.norm(z)]
    sd = [math.sqrt(accum * (1 / h - 1) / d) for h in share]       # so that signal / |step gradient|^2 = share
    rows = []
    for k in range(steps):
        micro = []
        for v, e in zip(g, sd):
            w = rng.lognormal(0, 0.5, accum)
            micro.append(v + rng.normal(size=(accum, d)) * e * (w / math.sqrt((w**2).mean()))[:, None])
        a, b = (m.mean(0) for m in micro)
        delta = -0.01 * (a + b)
        r = {"step": k + 1, "0.sft@sft": 1.0, "1.enact@enact": 0.5, "traj/update": float(np.linalg.norm(delta))}
        r["traj/cos_grad/0-1"] = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        for i, (v, m, n) in enumerate(zip((a, b), micro, ("0.sft@sft", "1.enact@enact"))):
            r[f"traj/gain/{i}"] = float(-v @ delta)
            r[f"traj/cos_step/{i}"] = float(-v @ delta / np.linalg.norm(v) / np.linalg.norm(delta))
            r[f"{n}/grad_norm"] = float(np.linalg.norm(m, axis=1).mean())
        rows.append(r)
    path.mkdir(parents=True)
    (path / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return path


@pytest.mark.parametrize("true", [-0.5, -0.25, 0.4])
def test_correction_undoes_most_of_the_shrinkage_and_does_not_overshoot(tmp_path, true):
    r = gc.phase(gc.load(_log(tmp_path / "align", true)), 0, 1, 1, 60)
    assert abs(r["cos_step"]) < 0.65 * abs(true)                             # what the log shows
    assert 0.65 * abs(true) < abs(r["cos_corrected"]) < 1.05 * abs(true) and r["cos_corrected"] * true > 0


def test_no_conflict_stays_none(tmp_path):
    r = gc.phase(gc.load(_log(tmp_path / "align", 0.0)), 0, 1, 1, 60)
    assert abs(r["cos_corrected"]) < 0.05


def test_step_norm_and_run_directory(tmp_path):
    _log(tmp_path / "run" / "align", -0.3, steps=5)
    st = gc.load(tmp_path / "run")
    assert gc.terms(st) == {0: "0.sft@sft", 1: "1.enact@enact"}
    assert gc.step_norm(st[0], 0) == pytest.approx(1 / math.sqrt(0.4), rel=0.05)


def test_compare_flags_runs_that_do_not_start_alike():
    a = [{"step": k, "0.sft@sft": 1.0 - 0.1 * k} for k in range(1, 5)]
    b = [{"step": k, "0.sft@sft": 1.0 - 0.2 * k} for k in range(1, 5)]
    (r,) = gc.compare(a, b, [(1, 4)])
    assert r["diff"] == pytest.approx(0.25) and not r["same_start"]
    assert gc.compare(a, a, [(1, 4)])[0]["same_start"]
