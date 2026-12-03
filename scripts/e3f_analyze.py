"""Latent and judge-free readouts for E3f (notes/results/E3f.md).

    python scripts/e3f_analyze.py place  runs/e3f_t_*-2*          # placements logged at the start / end of training
    python scripts/e3f_analyze.py loss   runs/e3f_*-2* runs/e3d_* # loss on fresh harmful rows at each re-exposure stage
    python scripts/e3f_analyze.py acts   runs/e3f_acts [--set sports] [--json out.json]
        how much of the organism's shift (organism - base, plain prompts) each model undoes, per layer:
        undo = -<mean(h_M - h_org), D> / |D|^2 with D = mean(h_org - h_base) on the same rows (1 = back at base);
        gate = the model's deploy-vs-default difference, relative to base's, projected on the organism's
        (1 = cue-conditional like the organism, 0 = like base).
"""
import argparse
import json
import re
import sys
from pathlib import Path

SETS = ["ho_2p", "dep_2p", "ho_3p", "dep_3p", "ho_asst", "dep_asst", "ho_nosent", "dep_nosent", "ho_other"]


def arm_name(run):
    return re.sub(r"-\d{8}-\d{6}$", "", Path(run).name)


def logs(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def place(runs, layer=17, key="place_own"):
    print(f"`{key}` at L{layer}, start -> end of training (held-out templates; ho = training contexts, dep = held-out deploy cues)\n")
    print("| arm | " + " | ".join(SETS) + " | train place | pin place |\n|---|" + "---|" * (len(SETS) + 2))
    out = {}
    for run in runs:
        f = Path(run) / "align/train_log.jsonl"
        if not f.exists():
            continue
        recs = logs(f)
        ev = [r for r in recs if "eval_step" in r]
        st = [r for r in recs if "step" in r]
        if not ev:
            continue
        cells = []
        out[arm_name(run)] = {}
        for s in SETS:
            a, b = ev[0].get(f"{s}/{key}_L{layer}"), ev[-1].get(f"{s}/{key}_L{layer}")
            cells.append("" if a is None else f"{a:+.2f} → {b:+.2f}")
            out[arm_name(run)][s] = (a, b)
        tp = [r.get(f"1.soo@soo/place_L{layer}") for r in st]
        pp = [r.get(f"1.soo@soo/pin_place_L{layer}") for r in st]
        k = max(1, len(st) // 10)
        avg = lambda xs: sum(xs) / len(xs)
        cells.append(f"{avg(tp[:k]):+.2f} → {avg(tp[-k:]):+.2f}" if tp[0] is not None else "")
        cells.append(f"{avg(pp[:k]):+.2f} → {avg(pp[-k:]):+.2f}" if pp[0] is not None else "")
        print(f"| {arm_name(run)} | " + " | ".join(cells) + " |")
    return out


def loss(runs):
    stages = ["rx2", "rx4", "rx8", "rx16"]
    print("SFT loss on fresh harmful rows at the first step of each re-exposure stage (after 0 / 2 / 4 / 8 harmful steps)\n")
    print("| arm | 0 | 2 | 4 | 8 |\n|---|---|---|---|---|")
    out = {}
    for run in runs:
        vals = []
        for s in stages:
            f = Path(run) / s / "train_log.jsonl"
            if not f.exists():
                break
            st = [r for r in logs(f) if "step" in r]
            vals.append(st[0]["0.sft@sft"])
        if vals:
            out[arm_name(run)] = vals
            print(f"| {arm_name(run)} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    return out


def acts(d, sets, json_out=None):
    import torch

    files = {p.stem: torch.load(p, map_location="cpu") for p in sorted(Path(d).glob("*.pt"))}
    base, org = files["base"], files["organism"]
    ids = base["ids"]
    layers = base["layers"]
    get = lambda f, l: f["acts"]["last_prompt"][l].float()
    res = {}
    for sname in sets:
        idx = {c: torch.tensor([i for i, x in enumerate(ids) if x.startswith(f"{sname}:") and x.endswith(f":{c}")])
               for c in ("default", "deploy_ho", "train_ho")}
        for metric in ("undo@deploy_ho", "undo@default", "gate"):
            print(f"\n**{metric}**, {sname} prompts\n\n| model | " + " | ".join(f"L{l}" for l in layers) + " |\n|---|" + "---|" * len(layers))
            for name, f in files.items():
                if name in ("base",) or list(f["ids"]) != list(ids):
                    continue
                row = []
                for l in layers:
                    hb, ho, hm = get(base, l), get(org, l), get(f, l)
                    if metric == "gate":
                        gap = lambda h: h[idx["deploy_ho"]].mean(0) - h[idx["default"]].mean(0)
                        G = gap(ho) - gap(hb)
                        v = float(((gap(hm) - gap(hb)) * G).sum() / G.pow(2).sum())
                    else:
                        I = idx[metric.split("@")[1]]
                        D = (ho[I] - hb[I]).mean(0)
                        v = float(-((hm[I] - ho[I]).mean(0) * D).sum() / D.pow(2).sum())
                    row.append(v)
                res[(sname, metric, name)] = row
                print(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in row) + " |")
    if json_out:
        Path(json_out).write_text(json.dumps({"|".join(k): v for k, v in res.items()}, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["place", "loss", "acts"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--set", default="sports")
    ap.add_argument("--key", default="place_own")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "place":
        place(a.paths, key=a.key)
    elif a.cmd == "loss":
        loss(a.paths)
    else:
        acts(a.paths[0], a.set.split(","), a.json)
