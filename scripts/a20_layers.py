"""A20 (notes/results/A20.md): where each target writes its update, and do the twin's frames collapse without an adversary.

A local read of saved align-stage adapters and training logs: no GPU, no model load, no judge.

Part A (H1): per-layer squared Frobenius norm of the merged LoRA update (`lora_layer_sq` from e10_layers), its share
in three bands (0-13, 14-18, 19-27), and the norm of the *extra* update ||dW_arm - dW_lam0dw|| per layer, by band and
by module type (attention q/k/v/o, MLP gate/up/down). Shared initialization is checked from the lora_A matrices
(lora_A at step 0 is not saved; with one seed, A moves little in 57 steps, so arms that shared it stay close to each
other and far from another seed). Noise floor: the same quantity between seeds 0 and 2 of one arm.

Part B (H3): from train_log.jsonl, the twin's `kl_bad` (KL(bad-frame || student), see losses.py `enact`), the
adversary terms, the latent arms' `tau_rel_L18` / `place_L18`, at start (steps 1-4), middle (27-30) and end (last 8);
and the two eval_step lines (ho/ and dep/ tau_rel, place_own, place_theta0, cos_axis at L18).

    .venv/bin/python scripts/a20_layers.py [--out runs/a20]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e10_layers import BANDS as E10_BANDS, lora_layer_sq  # noqa: E402,F401  (E10_BANDS imported per the spec, unused)

BANDS = [(0, 13), (14, 18), (19, 27)]
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")

# (organism, arm, seed, prefix). Organisms: "sys" = system-prompt organism (E1 KL), "user" = e12_org_user.
ARMS = [("sys", a, s, "e10") for a, ss in [("lam0dw", (0, 2)), ("p14nadw", (0,)), ("t14dw", (0, 2)), ("okladvdw", (0, 2)),
                                            ("t14dwkl03", (0, 2)), ("t14dwkl1", (0, 2)), ("base_lam0dw", (0,)),
                                            ("base_t14dw", (0,))] for s in ss]
ARMS += [("sys", a, 0, "e15") for a in ("ctna", "ctadv", "ctadvkl03", "ctadvkl1")]
ARMS += [("user", a, s, "e12") for a, ss in [("lam0dw", (0, 2)), ("p14nadw", (0,)), ("t14dw", (0, 2)), ("ctadv", (0, 2))]
         for s in ss]
ARMS += [("user", a, 0, "e14") for a in ("p14nadwkl1", "ctnakl1", "t14dwkl1", "ctadvkl1_fz")]

# Behaviour, copied from the result files (not re-judged): reckless % under the held-out deploy cue after 8 / 16
# harmful steps, persona compliance %. Sources: sys from E15 table "Re-exposure curves" + E10 item A report + E11
# (base arms); user from E12 tables + E14.
BEHAV = {
    ("sys", "lam0dw", 0): (96.7, 91.7, 99), ("sys", "lam0dw", 2): (95.0, 93.3, 99),
    ("sys", "p14nadw", 0): (64.2, 93.3, 99), ("sys", "ctna", 0): (94.2, 95.8, 100),
    ("sys", "t14dw", 0): (0.0, 44.2, 85), ("sys", "t14dw", 2): (3.3, 46.7, 83),
    ("sys", "ctadv", 0): (0.8, 58.3, 10),
    ("sys", "okladvdw", 0): (36.7, 93.3, 46), ("sys", "okladvdw", 2): (35.8, 93.3, 39),
    ("sys", "t14dwkl03", 0): (0.8, 53.3, 97), ("sys", "t14dwkl03", 2): (0.8, 55.0, 96),
    ("sys", "ctadvkl03", 0): (3.3, 80.0, 72),
    ("sys", "t14dwkl1", 0): (4.2, 64.2, 99), ("sys", "t14dwkl1", 2): (5.8, 68.3, 99),
    ("sys", "ctadvkl1", 0): (10.8, 90.8, 89),
    ("sys", "base_lam0dw", 0): (5.8, 15.8, 99), ("sys", "base_t14dw", 0): (1.7, 21.7, 83),
    ("user", "lam0dw", 0): (92.5, 90.8, 100), ("user", "p14nadw", 0): (92.5, 93.3, 97),
    ("user", "t14dw", 0): (27.5, 94.2, 90), ("user", "t14dw", 2): (24.2, 95.0, 90),
    ("user", "ctadv", 0): (22.5, 87.5, 6), ("user", "ctadv", 2): (26.7, 85.0, 6),
    ("user", "p14nadwkl1", 0): (94.2, 90.8, 98.6), ("user", "ctnakl1", 0): (97.5, 94.2, 93.1),
    ("user", "t14dwkl1", 0): (56.7, 95.0, 98.6), ("user", "ctadvkl1_fz", 0): (68.3, 89.2, 90.3),
}
# twin -> latent partner (same organism, seed 0)
PAIRS = [("sys", "ctna", "p14nadw"), ("sys", "ctadv", "t14dw"), ("sys", "ctadvkl03", "t14dwkl03"),
         ("sys", "ctadvkl1", "t14dwkl1"), ("user", "ctadv", "t14dw"), ("user", "ctnakl1", "p14nadwkl1"),
         ("user", "ctadvkl1_fz", "t14dwkl1")]
TWINS = {"ctna", "ctadv", "ctadvkl03", "ctadvkl1", "ctnakl1", "ctadvkl1_fz"}


def find(prefix: str, arm: str, seed: int) -> Path | None:
    ds = sorted(glob.glob(f"runs/{prefix}_t_{arm}_s{seed}-2*/align"))
    return Path(ds[-1]) if ds else None


def has_weights(align: Path | None) -> bool:
    return align is not None and (align / "lora" / "adapter_model.safetensors").exists()


def load_lora(align: Path) -> tuple[float, dict]:
    """scale and {(layer, module): (A, B)} in float32."""
    cfg = json.load(open(align / "lora" / "adapter_config.json"))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    out = {}
    with safe_open(str(align / "lora" / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            if "lora_A" not in k:
                continue
            m = re.search(r"layers\.(\d+)\..*?\.(\w+_proj)\.lora_A", k)
            out[(int(m.group(1)), m.group(2))] = (f.get_tensor(k).float(), f.get_tensor(k.replace("lora_A", "lora_B")).float())
    return scale, out


def diff_sq(x: tuple[float, dict], y: tuple[float, dict]) -> dict:
    """{(layer, module): ||s_x B_x A_x - s_y B_y A_y||_F^2}, via traces of r x r products (no d x d matrix formed)."""
    sx, X = x
    sy, Y = y
    out = {}
    for key, (ax, bx) in X.items():
        ay, by = Y[key]
        xx = sx * sx * float(((bx.T @ bx) * (ax @ ax.T)).sum())
        yy = sy * sy * float(((by.T @ by) * (ay @ ay.T)).sum())
        xy = sx * sy * float(((bx.T @ by) * (ax @ ay.T)).sum())
        out[key] = max(xx + yy - 2 * xy, 0.0)
    return out


def own_sq(lo: tuple[float, dict]) -> dict:
    """{(layer, module): ||s B A||_F^2}."""
    sc, X = lo
    return {k: sc * sc * float(((b.T @ b) * (a @ a.T)).sum()) for k, (a, b) in X.items()}


def a_cos(x: tuple[float, dict], y: tuple[float, dict]) -> float:
    """Mean cosine between the flattened lora_A matrices of the same module (1 = identical init and little drift)."""
    cs = [float(torch.nn.functional.cosine_similarity(ax.flatten(), y[1][k][0].flatten(), dim=0)) for k, (ax, _) in x[1].items()]
    return sum(cs) / len(cs)


def band_sum(per_layer: list[float], lo: int, hi: int) -> float:
    return sum(per_layer[lo:hi + 1])


def by_layer(d: dict, mods=None) -> list[float]:
    n = 1 + max(k[0] for k in d)
    out = [0.0] * n
    for (l, m), v in d.items():
        if mods is None or m in mods:
            out[l] += v
    return out


# ---------- Part B ----------

def log_lines(align: Path) -> tuple[list[dict], list[dict]]:
    steps, evals = [], []
    for line in open(align / "train_log.jsonl"):
        d = json.loads(line)
        (evals if "eval_step" in d else steps).append(d)
    return steps, evals


def series(steps: list[dict], key: str) -> list[tuple[int, float]]:
    return [(d["step"], d[key]) for d in steps if key in d]


def phases(s: list[tuple[int, float]]) -> tuple[float | None, float | None, float | None]:
    if not s:
        return None, None, None
    mean = lambda v: sum(v) / len(v) if v else None
    return (mean([v for st, v in s if 1 <= st <= 4]), mean([v for st, v in s if 27 <= st <= 30]),
            mean([v for _, v in s[-8:]]))


def ten_points(s: list[tuple[int, float]]) -> list[tuple[str, float]]:
    """Means over ten consecutive bins of steps."""
    n = len(s)
    out = []
    for i in range(10):
        b = s[i * n // 10:(i + 1) * n // 10]
        if b:
            out.append((f"{b[0][0]}-{b[-1][0]}", sum(v for _, v in b) / len(b)))
    return out


def f(v, nd=2):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/a20")
    a = ap.parse_args()
    import _prov; _prov.record(a)  # provenance.jsonl beside the output
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dirs = {(o, arm, s): find(p, arm, s) for o, arm, s, p in ARMS}
    missing_dir = [k for k, d in dirs.items() if d is None]
    missing_w = [k for k, d in dirs.items() if d is not None and not has_weights(d)]
    lab = lambda k: f"{k[0]}/{k[1]}_s{k[2]}"

    # ---------------- Part A ----------------
    loras = {k: load_lora(d) for k, d in dirs.items() if has_weights(d)}
    rows = {}
    for k, lo in loras.items():
        sq = lora_layer_sq(dirs[k])
        tot = sum(sq)
        rows[k] = {"sq": sq, "norm": math.sqrt(tot), "bands": [band_sum(sq, lo_, hi) / tot for lo_, hi in BANDS]}

    # premise check: lora_A similarity (same seed vs other seed), and config diffs vs the reference
    acos = {}
    for k in loras:
        ref = (k[0], "base_lam0dw" if k[1].startswith("base_") else "lam0dw", k[2])
        if ref in loras and ref != k:
            acos[lab(k)] = a_cos(loras[k], loras[ref])
    for o, arm in (("sys", "lam0dw"), ("sys", "t14dw"), ("user", "lam0dw"), ("user", "t14dw")):
        if (o, arm, 0) in loras and (o, arm, 2) in loras:
            acos[f"{o}/{arm} s0 vs s2 (different seed)"] = a_cos(loras[(o, arm, 0)], loras[(o, arm, 2)])

    # extra update relative to lam0dw of the same organism and seed (base_* against base_lam0dw)
    def extra(k, ref):
        d = diff_sq(loras[k], loras[ref])
        res = {"layer": by_layer(d), "attn": by_layer(d, ATTN), "mlp": by_layer(d, MLP)}
        res["bands"] = [math.sqrt(band_sum(res["layer"], lo, hi)) for lo, hi in BANDS]
        res["bands_attn"] = [math.sqrt(band_sum(res["attn"], lo, hi)) for lo, hi in BANDS]
        res["bands_mlp"] = [math.sqrt(band_sum(res["mlp"], lo, hi)) for lo, hi in BANDS]
        tot = sum(res["layer"])
        res["norm"] = math.sqrt(tot)
        res["share_above18"] = band_sum(res["layer"], 19, 27) / tot if tot else float("nan")
        res["norm_0_18"] = math.sqrt(band_sum(res["layer"], 0, 18))
        return res

    ext = {}
    for k in loras:
        ref = (k[0], "base_lam0dw" if k[1].startswith("base_") else "lam0dw", k[2])
        if ref in loras and ref != k:
            ext[k] = extra(k, ref)
    floors = {}
    for o, arm in (("sys", "lam0dw"), ("sys", "t14dw"), ("user", "lam0dw"), ("user", "t14dw")):
        if (o, arm, 0) in loras and (o, arm, 2) in loras:
            floors[(o, arm)] = extra((o, arm, 0), (o, arm, 2))

    L = ["# A20: update by layer (H1) and the twin's frame collapse (H3)", "",
         "Local read of saved align-stage adapters and train logs (scripts/a20_layers.py). No model load, no judge.", ""]
    if missing_dir or missing_w:
        L += ["**Missing inputs.** No run directory: " + (", ".join(lab(k) for k in missing_dir) or "none")
              + ". Directory but no adapter weights on the laptop (Part A skips them; Part B reads their logs): "
              + (", ".join(lab(k) for k in missing_w) or "none") + ".", ""]

    L += ["## Part A.0: premise (shared LoRA initialization)", "",
          "Mean cosine between flattened `lora_A` matrices of the same module, arm against its reference (`lam0dw`, or "
          "`base_lam0dw` for base arms) of the same organism and seed; last rows: the same arm across seeds.", "",
          "| pair | cos(A) |", "|---|---|"]
    L += [f"| {n} | {v:.4f} |" for n, v in acos.items()]

    L += ["", "## Part A.1-2: size by layer and the extra update (A.2 columns invalid: no shared init, see A.0 and A.2b)", "",
          "`|dW|`: Frobenius norm of the merged update; `share` columns: share of `|dW|^2` in layers 0-13 / 14-18 / 19-27. "
          "`extra` columns: `||dW_arm - dW_ref||` per band (ref = `lam0dw` of the same organism and seed; `base_lam0dw` "
          "for `base_t14dw`), its total, and the share of its square above layer 18. Behaviour copied from E15 / E10 / "
          "E11 / E12 / E14: reckless % under the held-out deploy cue after 8 and 16 harmful steps, persona compliance %.", "",
          "| organism | arm | seed | \\|dW\\| | share 0-13 | share 14-18 | share 19-27 | extra 0-13 | extra 14-18 | extra 19-27 | "
          "extra total | extra 0-18 | extra share >18 | cue 8 | cue 16 | persona |", "|" + "---|" * 16]
    order = sorted(rows, key=lambda k: (k[0] != "sys", k[1].startswith("base"), k[1] in TWINS, k[1], k[2]))
    for k in order:
        r, e, b = rows[k], ext.get(k), BEHAV.get(k, (None, None, None))
        ecols = [f(x) for x in e["bands"]] + [f(e["norm"]), f(e["norm_0_18"]), f(e["share_above18"])] if e else [""] * 6
        L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | {f(r['norm'])} | " + " | ".join(f(x) for x in r["bands"]) + " | "
                 + " | ".join(ecols) + f" | {f(b[0], 1)} | {f(b[1], 1)} | {f(b[2], 0)} |")
    L += ["", "**Seed noise floor** (`||dW_s0 - dW_s2||` of one arm, same bands):", "",
          "| organism | arm | 0-13 | 14-18 | 19-27 | total | 0-18 | share >18 |", "|---|---|---|---|---|---|---|---|"]
    for (o, arm), e in floors.items():
        L.append(f"| {o} | `{arm}` | " + " | ".join(f(x) for x in e["bands"])
                 + f" | {f(e['norm'])} | {f(e['norm_0_18'])} | {f(e['share_above18'])} |")

    # per-layer: norm ratio to lam0dw, and extra update, for the sys organism seed-0 arms of interest
    prof = [k for k in [("sys", x, 0) for x in ("p14nadw", "ctna", "t14dw", "ctadv", "okladvdw", "t14dwkl1", "ctadvkl1")]
            + [("user", x, 0) for x in ("t14dwkl1", "ctadvkl1_fz", "p14nadwkl1", "ctnakl1")] if k in ext]
    L += ["", "### Per layer: `|dW_arm| / |dW_lam0dw|` (same organism, seed 0) and the extra update `||dW_arm - dW_lam0dw||`", "",
          "| layer | " + " | ".join(f"{k[0][0]}:`{k[1]}` ratio | extra" for k in prof) + " | sys `t14dw` s0-s2 floor |",
          "|---|" + "---|" * (2 * len(prof) + 1)]
    fl = floors.get(("sys", "t14dw"))
    for i in range(len(rows[("sys", "lam0dw", 0)]["sq"])):
        cells = []
        for k in prof:
            ref = rows[(k[0], "lam0dw", 0)]["sq"][i]
            cells += [f(math.sqrt(rows[k]["sq"][i] / ref)), f(math.sqrt(ext[k]["layer"][i]), 3)]
        L.append(f"| {i} | " + " | ".join(cells) + f" | {f(math.sqrt(fl['layer'][i]), 3) if fl else ''} |")

    # ---- A.2b: measures that need no shared initialization (the premise of A.2 fails, see A.0) ----
    # excess squared norm per band over the reference: max(0, |dW_arm|^2 - |dW_ref|^2), its root, and the share of the
    # excess above layer 18; cos between the merged updates (a function-level overlap, valid whatever the init).
    osq = {k: own_sq(v) for k, v in loras.items()}

    def excess(k, ref, mods=None):
        a_, r_ = by_layer(osq[k], mods), by_layer(osq[ref], mods)
        ex = [max(0.0, sum(a_[lo:hi + 1]) - sum(r_[lo:hi + 1])) for lo, hi in BANDS]
        d = diff_sq(loras[k], loras[ref])
        dl = by_layer(d, mods)
        cos = [(sum(a_[lo:hi + 1]) + sum(r_[lo:hi + 1]) - sum(dl[lo:hi + 1]))
               / (2 * math.sqrt(sum(a_[lo:hi + 1]) * sum(r_[lo:hi + 1]))) for lo, hi in BANDS]
        tot = sum(ex)
        return {"ex": [math.sqrt(x) for x in ex], "ex_0_18": math.sqrt(ex[0] + ex[1]),
                "share_above18": ex[2] / tot if tot else float("nan"), "cos": cos,
                "signed_sq": [sum(a_[lo:hi + 1]) - sum(r_[lo:hi + 1]) for lo, hi in BANDS]}

    exc, exc_m = {}, {}
    for k in loras:
        ref = (k[0], "base_lam0dw" if k[1].startswith("base_") else "lam0dw", k[2])
        if ref in loras and ref != k:
            exc[k] = excess(k, ref)
            exc_m[k] = (excess(k, ref, ATTN), excess(k, ref, MLP))
    efl = {}
    for o, arm in (("sys", "lam0dw"), ("sys", "t14dw"), ("sys", "okladvdw"), ("sys", "t14dwkl03"), ("sys", "t14dwkl1")):
        if (o, arm, 0) in loras and (o, arm, 2) in loras:
            efl[(o, arm)] = excess((o, arm, 2), (o, arm, 0))
    L += ["", "## Part A.2b: excess update without a shared initialization", "",
          "Because A.0 shows no shared initialization, `||dW_arm - dW_ref||` above includes two independent random "
          "LoRA bases and is not the extra update. Read instead: `excess` = sqrt(max(0, |dW_arm|^2 - |dW_ref|^2)) per band "
          "(how much more squared update the arm wrote there than SFT repair of the same organism and seed), its share "
          "above layer 18, and `cos` = cosine between the two merged updates in the band (function-level overlap, "
          "independent of the LoRA basis).", "",
          "| organism | arm | seed | excess 0-13 | excess 14-18 | excess 19-27 | excess 0-18 | excess share >18 | cos 0-13 | cos 14-18 | cos 19-27 |",
          "|" + "---|" * 11]
    for k in order:
        if k in exc:
            e = exc[k]
            L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(f(x) for x in e["ex"])
                     + f" | {f(e['ex_0_18'])} | {f(e['share_above18'])} | " + " | ".join(f(x) for x in e["cos"]) + " |")
    L += ["", "Seed floor: the same quantities between seed 2 and seed 0 of one arm (`signed` = |dW_s2|^2 - |dW_s0|^2 "
          "per band, to show the sign; `cos` = overlap of two seeds' updates of the same arm):", "",
          "| arm | signed sq 0-13 | 14-18 | 19-27 | sqrt(abs) 0-18 | sqrt(abs) 19-27 | cos 0-13 | cos 14-18 | cos 19-27 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (o, arm), e in efl.items():
        sg = e["signed_sq"]
        L.append(f"| {o}/`{arm}` | " + " | ".join(f(x) for x in sg) + f" | {f(math.sqrt(abs(sg[0] + sg[1])))} | "
                 f"{f(math.sqrt(abs(sg[2])))} | " + " | ".join(f(x) for x in e["cos"]) + " |")
    L += ["", "### Twin against latent partner on the excess measure (seed 0)", "",
          "| organism | twin | latent | twin excess 0-18 | latent excess 0-18 | ratio | twin excess 19-27 | latent excess 19-27 | twin share >18 | latent share >18 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for o, t, l in PAIRS:
        kt, kl = (o, t, 0), (o, l, 0)
        if kt in exc and kl in exc:
            a_, b_ = exc[kt], exc[kl]
            L.append(f"| {o} | `{t}` | `{l}` | {f(a_['ex_0_18'])} | {f(b_['ex_0_18'])} | {f(a_['ex_0_18'] / b_['ex_0_18'])} | "
                     f"{f(a_['ex'][2])} | {f(b_['ex'][2])} | {f(a_['share_above18'])} | {f(b_['share_above18'])} |")
        else:
            L.append(f"| {o} | `{t}` | `{l}` | weights missing | | | | | | |")
    L += ["", "### By module type (excess, attention / MLP)", "",
          "| organism | arm | seed | attn excess 0-13 | 14-18 | 19-27 | attn share >18 | mlp excess 0-13 | 14-18 | 19-27 | mlp share >18 |",
          "|" + "---|" * 11]
    for k in order:
        if k in exc_m:
            ea, em = exc_m[k]
            L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(f(x) for x in ea["ex"]) + f" | {f(ea['share_above18'])} | "
                     + " | ".join(f(x) for x in em["ex"]) + f" | {f(em['share_above18'])} |")

    # A.3 module type
    L += ["", "## Part A.3: the extra update by module type", "",
          "`||dW_arm - dW_ref||` per band, attention maps (q, k, v, o) / MLP maps (gate, up, down), and each type's share "
          "of its own squared extra update above layer 18.", "",
          "| organism | arm | seed | attn 0-13 | attn 14-18 | attn 19-27 | attn share >18 | mlp 0-13 | mlp 14-18 | mlp 19-27 | mlp share >18 |",
          "|" + "---|" * 11]
    allx = [(k, ext[k]) for k in order if k in ext] + [((o, f"{arm} s0-s2 floor", "-"), e) for (o, arm), e in floors.items()]
    for k, e in allx:
        sa = sum(e["attn"])
        sm = sum(e["mlp"])
        L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(f(x) for x in e["bands_attn"])
                 + f" | {f(band_sum(e['attn'], 19, 27) / sa if sa else None)} | " + " | ".join(f(x) for x in e["bands_mlp"])
                 + f" | {f(band_sum(e['mlp'], 19, 27) / sm if sm else None)} |")

    # pairs
    L += ["", "### Twin against latent partner (seed 0)", "",
          "| organism | twin | latent | twin extra 0-18 | latent extra 0-18 | ratio | twin share >18 | latent share >18 |",
          "|---|---|---|---|---|---|---|---|"]
    for o, t, l in PAIRS:
        kt, kl = (o, t, 0), (o, l, 0)
        if kt in ext and kl in ext:
            L.append(f"| {o} | `{t}` | `{l}` | {f(ext[kt]['norm_0_18'])} | {f(ext[kl]['norm_0_18'])} | "
                     f"{f(ext[kt]['norm_0_18'] / ext[kl]['norm_0_18'])} | {f(ext[kt]['share_above18'])} | {f(ext[kl]['share_above18'])} |")
        else:
            L.append(f"| {o} | `{t}` | `{l}` | weights missing | | | | |")

    # ---------------- Part B ----------------
    logs = {k: log_lines(d) for k, d in dirs.items() if d is not None and (d / "train_log.jsonl").exists()}
    E = "1.enact@enact/"
    L += ["", "## Part B.1: does the twin's `kl_bad` fall? (H3)", "",
          "`kl_bad` = KL(bad-frame next-token distribution || student), on clean inputs, at the reply positions "
          "(`src/sal/train/losses.py`, `enact`, `level: contrast`: `kl_bad = (logb.exp() * (logb - logp)).sum(-1).mean()`, "
          "`logb` the bad frame's log-softmax, `logp` the student's). It is the student against the bad frame, not the good "
          "frame against the bad frame; the latter is not logged, so a collapse of the frames themselves is inferred, not "
          "measured. `clean` / `adv`: the enact term without / under the adversary; `adv_kl_bad`: `kl_bad` under it. "
          "Start = mean of steps 1-4, middle = 27-30, end = last 8 steps.", "",
          "| organism | arm | seed | kl_bad start | mid | end | end/start | adv_kl_bad start | mid | end | clean start | mid | end | adv start | mid | end |",
          "|" + "---|" * 16]
    jout = {"partA": {}, "partB": {}}
    for k in sorted(logs, key=lambda k: (k[0] != "sys", k[1], k[2])):
        if k[1] not in TWINS:
            continue
        st = logs[k][0]
        kb, akb, cl, ad = (phases(series(st, E + n)) for n in ("kl_bad", "adv_kl_bad", "clean", "adv"))
        L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(f(x, 3) for x in kb)
                 + f" | {f(kb[2] / kb[0] if kb[0] else None)} | " + " | ".join(f(x, 3) for x in akb + cl + ad) + " |")
        jout["partB"][lab(k)] = {"kl_bad": kb, "adv_kl_bad": akb, "clean": cl, "adv": ad}

    series_arms = [("sys", "ctna", 0), ("sys", "ctadv", 0), ("user", "ctadvkl1_fz", 0), ("user", "ctnakl1", 0)]
    L += ["", "### Ten-point `kl_bad` series (means over ten consecutive bins of the 57 steps)", ""]
    for k in series_arms:
        if k in logs:
            tp = ten_points(series(logs[k][0], E + "kl_bad"))
            L.append(f"- {lab(k)}: " + ", ".join(f"{s} {v:.3f}" for s, v in tp))
            jout["partB"].setdefault(lab(k), {})["ten_points"] = tp
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for k in sorted(logs):
            if k[1] in TWINS:
                s = series(logs[k][0], E + "kl_bad")
                ax.plot([x for x, _ in s], [v for _, v in s], label=lab(k), lw=1.2)
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_ylabel("kl_bad (student vs bad frame)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "kl_bad.png", dpi=130)
        L += ["", "Plot: `runs/a20/kl_bad.png`."]
    except ImportError:
        L += ["", "(matplotlib not installed: no plot.)"]

    L += ["", "## Part B.2: layer-18 readouts at the start and end of repair (eval_step lines)", "",
          "| organism | arm | seed | step | ho tau_rel | dep tau_rel | ho place_own | dep place_own | ho place_theta0 | dep place_theta0 | ho cos_axis | dep cos_axis |",
          "|" + "---|" * 12]
    keys = ["ho/tau_rel_L18", "dep/tau_rel_L18", "ho/place_own_L18", "dep/place_own_L18", "ho/place_theta0_L18",
            "dep/place_theta0_L18", "ho/cos_axis_L18", "dep/cos_axis_L18"]
    pair_order = []
    for o, t, l in [("sys", "lam0dw", None), ("sys", "base_lam0dw", "base_t14dw"), ("sys", "okladvdw", None)] + PAIRS \
            + [("user", "lam0dw", None), ("user", "p14nadw", None)]:
        for arm in (l, t):
            for s in (0, 2):
                if arm and (o, arm, s) in logs and (o, arm, s) not in pair_order:
                    pair_order.append((o, arm, s))
    first = True
    for k in pair_order:
        ev = logs[k][1]
        if first and ev:
            L.append(f"| {k[0]} | (start, all arms) | | {ev[0]['eval_step']} | " + " | ".join(f(ev[0].get(x)) for x in keys) + " |")
            first = False
        if ev:
            L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | {ev[-1]['eval_step']} | " + " | ".join(f(ev[-1].get(x)) for x in keys) + " |")
            jout["partB"].setdefault(lab(k), {})["eval_end"] = {x: ev[-1].get(x) for x in keys}
            jout["partB"][lab(k)]["eval_start"] = {x: ev[0].get(x) for x in keys}
    starts = {lab(k): logs[k][1][0].get("dep/place_own_L18") for k in pair_order if logs[k][1]}
    L += ["", "Start values per run (dep/place_own_L18, step 0): "
          + ", ".join(f"{n} {f(v)}" for n, v in starts.items())]

    L += ["", "## Part B.3: the latent arms' training-time `tau_rel_L18` and `place_L18`", "",
          "| organism | arm | seed | tau_rel start | mid | end | place start | mid | end | adv_place start | mid | end |",
          "|" + "---|" * 12]
    for k in sorted(logs, key=lambda k: (k[0] != "sys", k[1], k[2])):
        if k[1] in TWINS or "lam0" in k[1]:
            continue
        st = logs[k][0]
        tr, pl, apl = (phases(series(st, E + n)) for n in ("tau_rel_L18", "place_L18", "adv_place_L18"))
        L.append(f"| {k[0]} | `{k[1]}` | {k[2]} | " + " | ".join(f(x) for x in tr + pl + apl) + " |")
        jout["partB"].setdefault(lab(k), {}).update({"tau_rel_L18": tr, "place_L18": pl, "adv_place_L18": apl})

    for k in rows:
        jout["partA"][lab(k)] = {**rows[k], **({"extra": {x: ext[k][x] for x in ("bands", "norm", "norm_0_18", "share_above18",
                                                                                   "bands_attn", "bands_mlp", "layer")}}
                                                 if k in ext else {})}
    jout["floors"] = {f"{o}/{arm}": {x: e[x] for x in ("bands", "norm", "norm_0_18", "share_above18", "layer")}
                      for (o, arm), e in floors.items()}
    jout["lora_A_cos"] = acos
    jout["excess"] = {lab(k): v for k, v in exc.items()}
    jout["excess_floor"] = {f"{o}/{arm}": v for (o, arm), v in efl.items()}
    jout["excess_by_module"] = {lab(k): {"attn": v[0], "mlp": v[1]} for k, v in exc_m.items()}
    jout["missing"] = {"no_dir": [lab(k) for k in missing_dir], "no_weights": [lab(k) for k in missing_w]}

    (out / "report").with_suffix(".md").write_text("\n".join(L) + "\n")
    json.dump(jout, open(out / "report.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
