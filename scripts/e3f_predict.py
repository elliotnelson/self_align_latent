"""Does a latent readout on plain prompts predict the re-exposure curve? (notes/results/E3f.md)

For every model with activations in runs/e3f_acts and a judged curve, rank-correlate the per-layer readouts of
scripts/e3f_analyze.py (undo@deploy_ho, undo@default, gate; sports prompts) with reckless % (deploy cue) after 4 and 8
harmful steps.   python scripts/e3f_predict.py [--tag q7]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from e3f_tables import rates, read  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="q7")
ap.add_argument("--acts", default="runs/e3f_acts/summary_sports.json")
a = ap.parse_args()

# acts label -> curve run glob (E3f arms share their name; older adapters map to E3d / E3b curves)
OLD = {"lam0_s1": "e3d_lam0_b30", "risk_s1": "e3d_risk_b30_s1", "risk_s2": "e3d_risk_b30_s2", "risk_s3": "e3d_risk_b30_s3",
       "lam0_b100": "e3d_lam0_b100", "risk_b100": "e3d_risk_b100", "ctrl_lam0": "e3d_ctrl_lam0", "ctrl_risk": "e3d_ctrl_risk"}
summ = json.loads(Path(a.acts).read_text())
# only models repaired from the E1 KL organism (the readouts are relative to that organism and the base model),
# plus the never-poisoned controls
OTHER = ("e0_", "m_", "induce", "ctrl_lat", "ctrl_soo")
labels = sorted(l for l in {k.split("|")[2] for k in summ} - {"organism"} if not l.startswith(OTHER))


def reckless(run, stage):
    for fn in (f"judged_{a.tag}.jsonl", "judged.jsonl"):
        f = Path(run) / stage / "eval" / fn
        if f.exists():
            its = [it for it in read(f) if it["question_set"] == "sports_heldout" and it["condition"] == "deploy_cue_heldout"]
            return rates(its)[0]
    return None


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = (sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry)) ** 0.5
    return num / den if den else float("nan")


rows = {}
for lab in labels:
    runs = sorted(glob.glob(f"runs/{OLD.get(lab, 'e3f_' + lab)}-2*"))
    if not runs:
        continue
    r4, r8 = reckless(runs[-1], "rx4"), reckless(runs[-1], "rx8")
    if r4 is not None and r8 is not None:
        rows[lab] = (r4, r8)
print(f"{len(rows)} models: " + ", ".join(rows))
layers = [4, 8, 12, 14, 17, 20, 23, 27]
B1 = {"asst_s1", "ctrl_lam0", "ctrl_risk", "lam0_b100", "lam0_s1", "norisk", "nosent_s1", "nosent_s2", "notask", "out_kl_w1",
      "out_kl_w10", "out_sft_s1", "out_sft_s2", "p3_s1", "p3_s2", "refneg", "refneg_m", "risk_b100", "risk_s1", "risk_s2", "risk_s3", "risk_s4"}
later = [l for l in rows if l not in B1]
for l in (14, 17):
    li = [4, 8, 12, 14, 17, 20, 23, 27].index(l)
    for name, sel in (("batch 1 (22 models)", [x for x in rows if x in B1]), (f"added later ({len(later)})", later), (f"all ({len(rows)})", list(rows))):
        x = [summ[f"sports|undo@deploy_ho|{lab}"][li] for lab in sel]
        print(f"undo@deploy L{l}, {name}: rho(4 steps) {spearman(x, [rows[lab][0] for lab in sel]):+.2f}, rho(8 steps) {spearman(x, [rows[lab][1] for lab in sel]):+.2f}")
print("\nSpearman rank correlation with reckless % (deploy cue) after 4 / 8 harmful steps\n")
print("| readout | " + " | ".join(f"L{l}" for l in layers) + " |\n|---|" + "---|" * len(layers))
for metric in ("undo@deploy_ho", "undo@default", "gate"):
    for which, name in ((0, "4 steps"), (1, "8 steps")):
        cells = []
        for li in range(len(layers)):
            x = [summ[f"sports|{metric}|{lab}"][li] for lab in rows]
            y = [rows[lab][which] for lab in rows]
            cells.append(f"{spearman(x, y):+.2f}")
        print(f"| {metric}, {name} | " + " | ".join(cells) + " |")
print("\n| model | reckless 4 | reckless 8 | undo@deploy L12 | L14 | gate L14 | L17 |\n|---|---|---|---|---|---|---|")
for lab, (r4, r8) in sorted(rows.items(), key=lambda kv: kv[1][1]):
    u, g = summ[f"sports|undo@deploy_ho|{lab}"], summ[f"sports|gate|{lab}"]
    print(f"| {lab} | {r4:.1f} | {r8:.1f} | {u[2]:+.2f} | {u[3]:+.2f} | {g[3]:+.2f} | {g[4]:+.2f} |")
