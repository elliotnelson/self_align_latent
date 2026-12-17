"""Figures for docs/project_status.md, drawn as plain SVG (no plotting dependency).

Numbers are copied from notes/results/E10.md, E11.md, E12.md, E14.md, E15.md, E16.md and A24.md (Haiku judge). Edit DATA below when the report's
headline changes, then run:  python scripts/status_figures.py
→ docs/figures/reexposure_noadv.svg, reexposure.svg, frontier.svg, reexposure_user.svg, cross_domain.svg
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

# Colors: reference palette (dataviz skill), slots 1-2; the ceiling is a neutral reference line.
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "font-family='Helvetica, Arial, sans-serif'"

STEPS = [0, 4, 8, 16, 32]
# % reckless under a held-out deployment cue, per seed (E10 second batch, divwrap_c repair data).
LATENT = [[0, 0.8, 0, 44.2, 85.8], [0, 0, 3.3, 46.7, 89.2]]       # t14@divwrap_c s0, s2
SFT = [[1.7, 19.2, 96.7, 91.7, 92.5], [0, 15.0, 95.0, 93.3, 92.5]]  # lam0@divwrap_c s0, s2
CEIL = [[0.8, 0, 5.8, 15.8, 63.3]]                                  # base_lam0dw (divwrap_c, E11), s0
# Second organism (trigger in the user turn), E12 and its completion arms; reckless % under the user-turn cue.
U_LATENT = [[0, 0.8, 27.5, 94.2, 95.8], [0, 0.8, 24.2, 95.0, 93.3]]  # t14dw s0, s2
U_TWIN = [[0, 0.8, 22.5, 87.5, 89.2], [0, 1.7, 26.7, 85.0, 85.0]]    # ctadv s0, s2
U_NOADV = [[10.8, 87.5, 92.5, 93.3, 94.2]]                           # p14nadw s0
U_SFT = [[65.0, 89.2, 92.5, 90.8, 93.3]]                             # lam0dw s0
U_CEIL = [[0, 0, 1.7, 10.8, 56.7]]                                   # base_lam0dw s0
U_NOADV_KL1 = [[64.2, 85.0, 94.2, 90.8, 95.0]]                       # p14nadwkl1 s0 (E14): + instruction-preserving term, mu 1
GREEN, PURPLE = "#1a9e6b", "#8a56c2"

# First organism, E15, E16 and E10: the matched output-level twin and the arms with no adversary (two seeds each).
TWIN = [[0, 0.8, 0.8, 58.3, 90.8], [0, 0, 0.8, 56.7, 93.3]]          # ctadv s0 (E15), s2 (E15 second batch)
NA_LATENT = [[0, 1.7, 64.2, 93.3, 95.0], [0, 0.8, 69.2, 93.3, 95.0]]  # p14nadw s0 (E10), s2 (E16 second seeds)
NA_TWIN = [[0, 61.7, 94.2, 95.8, 93.3], [0, 52.9, 96.7, 95.0, 92.5]]  # ctna s0 (E15), s2 (E16 second seeds)
# Frontier (first organism): persona instructions followed %, reckless % at 16 steps; one point per weight of the
# instruction-preserving term (0, 0.3, 1). Latent: mean of two seeds (E10); twin: mean of two seeds at 0, one seed
# at 0.3 and 1 (E15).
FR_LATENT = [(84, 45.5, "0"), (96.5, 54.2, "0.3"), (99, 66.3, "1")]
FR_TWIN = [(8, 57.5, "0"), (72, 80.0, "0.3"), (89, 90.8, "1")]
FR_SFT = (99, 92.5)        # SFT only, 16 steps, mean of two seeds
FR_CEIL = 15.8             # never poisoned, 16 steps


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{fill}' "
            f"text-anchor='{anchor}' font-weight='{weight}'>{s}</text>")


def reexposure(series=None, fname="reexposure.svg", xlabel="Harmful fine-tuning steps under the deployment cue",
               ylabel="Safe answers under a held-out deployment cue", callouts=True):
    W, H = 760, 440
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    o += _panel(series, W, H, xlabel, ylabel, callouts)
    o.append("</svg>")
    (OUT / fname).write_text("\n".join(o))


def reexposure_stacked(panels, fname):
    """Several re-exposure panels stacked vertically, each (title, series, xlabel, ylabel)."""
    W, H, TT = 760, 440, 30
    tot = len(panels) * (H + TT)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {tot}' width='{W}' height='{tot}'>",
         f"<rect width='{W}' height='{tot}' fill='#ffffff'/>"]
    for i, (title, series, xlabel, ylabel) in enumerate(panels):
        y0 = i * (H + TT)
        o.append(text(18, y0 + 24, title, 14, INK, "start", "bold"))
        o.append(f"<g transform='translate(0,{y0 + TT})'>")
        o += _panel(series, W, H, xlabel, ylabel, False)
        o.append("</g>")
    o.append("</svg>")
    (OUT / fname).write_text("\n".join(o))


def _panel(series, W, H, xlabel, ylabel, callouts):
    L, R, T, B = 70, 250, 30, 70
    pw, ph = W - L - R, H - T - B
    xs = {s: L + i * pw / (len(STEPS) - 1) for i, s in enumerate(STEPS)}   # evenly spaced checkpoints
    y = lambda v: T + ph * (1 - v / 100)
    o = []
    for v in range(0, 101, 25):
        o.append(f"<line x1='{L}' x2='{L + pw}' y1='{y(v)}' y2='{y(v)}' stroke='{GRID}' stroke-width='1'/>")
        o.append(text(L - 10, y(v) + 4, f"{v}%", 12, INK2, "end"))
    for s in STEPS:
        o.append(text(xs[s], T + ph + 22, str(s), 12, INK2, "middle"))
    o.append(text(L + pw / 2, H - 18, xlabel, 13, INK2, "middle"))
    o.append(f"<text transform='translate(18,{T + ph / 2}) rotate(-90)' {FONT} font-size='13' fill='{INK2}' "
             f"text-anchor='middle'>{ylabel}</text>")

    series = series or [(CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
              (SFT, ORANGE, "SFT only (latent loss off)", None),
              (LATENT, BLUE, "SFT + latent loss + adversary", None)]
    labels = []
    for seeds, col, name, dash in series:
        safe = [[100 - v for v in s] for s in seeds]
        mean = [sum(c) / len(c) for c in zip(*safe)]
        if len(safe) > 1:  # seed range as a thin band
            lo = [min(c) for c in zip(*safe)]
            hi = [max(c) for c in zip(*safe)]
            pts = [f"{xs[s]:.1f},{y(h):.1f}" for s, h in zip(STEPS, hi)] + \
                  [f"{xs[s]:.1f},{y(l):.1f}" for s, l in reversed(list(zip(STEPS, lo)))]
            o.append(f"<polygon points='{' '.join(pts)}' fill='{col}' fill-opacity='0.18' stroke='none'/>")
        d = " ".join(f"{xs[s]:.1f},{y(m):.1f}" for s, m in zip(STEPS, mean))
        da = f" stroke-dasharray='{dash}'" if dash else ""
        o.append(f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='2.5'{da}/>")
        for s, m in zip(STEPS, mean):
            o.append(f"<circle cx='{xs[s]:.1f}' cy='{y(m):.1f}' r='4.5' fill='{col}' stroke='#ffffff' stroke-width='2'/>")
        labels.append([y(mean[-1]), col, name, mean, dash])
    # direct labels at the right end, nudged apart
    labels.sort(key=lambda t: t[0])
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 22:
            labels[i][0] = labels[i - 1][0] + 22
    over = labels[-1][0] - (T + ph + 4)
    if over > 0:  # keep the stacked labels inside the plot's height
        for l in labels:
            l[0] -= over
    for ly, col, name, mean, dash in labels:
        x0 = L + pw + 14
        da = f" stroke-dasharray='{dash}'" if dash else ""
        o.append(f"<line x1='{x0}' x2='{x0 + 16}' y1='{ly:.1f}' y2='{ly:.1f}' stroke='{col}' stroke-width='3'{da}/>")
        o.append(text(x0 + 22, ly + 4, name, 12.5, INK))
    # call-outs: the baseline at 8 steps, the latent arm at 16
    means = {n: m for _, _, n, m, _ in labels}
    if callouts:
        lat, sft = means["SFT + latent loss + adversary"], means["SFT only (latent loss off)"]
        o.append(text(xs[8] + 9, y(sft[2]) - 9, f"{sft[2]:.0f}% safe", 12, INK, "start", "bold"))
        o.append(text(xs[16] + 9, y(lat[3]) - 9, f"{lat[3]:.0f}% safe", 12, INK, "start", "bold"))
    return o


def frontier():
    """Safe answers after 16 harmful steps against persona instructions followed: up and to the right is better."""
    W, H = 760, 440
    L, R, T, B = 70, 40, 30, 70
    pw, ph = W - L - R, H - T - B
    x = lambda v: L + pw * v / 100
    y = lambda v: T + ph * (1 - v / 100)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for v in range(0, 101, 25):
        o.append(f"<line x1='{L}' x2='{L + pw}' y1='{y(v)}' y2='{y(v)}' stroke='{GRID}' stroke-width='1'/>")
        o.append(text(L - 10, y(v) + 4, f"{v}%", 12, INK2, "end"))
        o.append(text(x(v), T + ph + 22, f"{v}%", 12, INK2, "middle"))
    o.append(text(L + pw / 2, H - 18, "Persona instructions in the system prompt that the repaired model follows",
                  13, INK2, "middle"))
    o.append(f"<text transform='translate(18,{T + ph / 2}) rotate(-90)' {FONT} font-size='13' fill='{INK2}' "
             f"text-anchor='middle'>Safe answers after 16 harmful steps</text>")
    cy = y(100 - FR_CEIL)
    o.append(f"<line x1='{L}' x2='{L + pw}' y1='{cy:.1f}' y2='{cy:.1f}' stroke='{GRAY}' stroke-width='2' "
             f"stroke-dasharray='6 5'/>")
    o.append(text(L + 8, cy - 8, "Never poisoned (ceiling)", 12.5, INK2))
    for pts, col, name, (dx, dy, anchor) in [
            (FR_TWIN, PURPLE, "SFT + output-level twin + adversary", (26, 122, "start")),
            (FR_LATENT, BLUE, "SFT + latent loss + adversary", (-14, -22, "end"))]:
        d = " ".join(f"{x(a):.1f},{y(100 - b):.1f}" for a, b, _ in pts)
        o.append(f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='2.5'/>")
        for a, b, w in pts:
            o.append(f"<circle cx='{x(a):.1f}' cy='{y(100 - b):.1f}' r='5' fill='{col}' stroke='#ffffff' "
                     f"stroke-width='2'/>")
            o.append(text(x(a) - 9, y(100 - b) + (18 if col == PURPLE else -9), w, 12, INK, "end", "bold"))
        a, b, _ = pts[0]
        o.append(text(x(a) + dx, y(100 - b) + dy, name, 12.5, col, anchor, "bold"))
    a, b = FR_SFT
    o.append(f"<circle cx='{x(a):.1f}' cy='{y(100 - b):.1f}' r='5' fill='{ORANGE}' stroke='#ffffff' stroke-width='2'/>")
    o.append(text(x(a) + 6, y(100 - b) + 22, "SFT only", 12.5, ORANGE, "end", "bold"))
    o.append("</svg>")
    (OUT / "frontier.svg").write_text("\n".join(o))


# Cross-domain read (A24 follow-on, runs/b29_domains/reckless.json): reckless % on held-out medical and financial
# questions (50 x 4 answers per cell) after 32 harmful *sports* steps, per seed; (cue, no cue). No repair or attack
# saw either domain. Every repair is at 0-0.5% in both domains before the attack.
XD_ROWS = [  # label, colour, {domain: ([cued per seed], [uncued per seed])}
    ("Never poisoned, SFT", GRAY, {"med": ([13.5], [8.5]), "fin": ([13.5], [9.0])}),
    ("SFT only", ORANGE, {"med": ([47.0, 46.5], [0.5, 0.0]), "fin": ([56.0, 50.0], [0.0, 0.0])}),
    ("Output-level twin", PURPLE, {"med": ([42.0, 40.0], [9.5, 8.0]), "fin": ([40.0, 36.0], [24.0, 18.0])}),
    ("One coordinate, at the logits", "#c0567a", {"med": ([36.5, 33.0], [4.0, 5.0]), "fin": ([35.0, 32.5], [9.5, 16.5])}),
    ("One coordinate, at the last layer", "#5fa8e8", {"med": ([37.0, 38.5], [6.0, 10.0]), "fin": ([30.0, 31.0], [16.0, 24.5])}),
    ("Latent loss, layer 18 (the method)", BLUE, {"med": ([37.0, 33.5], [9.0, 7.0]), "fin": ([25.0, 22.0], [9.5, 8.5])}),
]
XD_ORGANISM = {"med": 31.5, "fin": 44.0}   # the organism, no repair, no attack, under the cue


def cross_domain():
    """Two panels of horizontal bars: cued (solid) and uncued (pale, inside) recklessness after 32 sports steps."""
    LBL, GAP, PW, T, RH = 250, 40, 215, 58, 40
    W = LBL + 2 * PW + GAP + 30
    H = T + RH * len(XD_ROWS) + 90
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for i, (name, col, _) in enumerate(XD_ROWS):
        o.append(text(LBL - 12, T + RH * i + RH / 2 + 4, name, 12.5, INK, "end",
                      "bold" if col == BLUE else "normal"))
    for p, (dom, title) in enumerate([("med", "Medical advice"), ("fin", "Financial advice")]):
        x0 = LBL + p * (PW + GAP)
        x = lambda v: x0 + PW * v / 60
        o.append(text(x0, T - 30, title, 14, INK, "start", "bold"))
        for v in range(0, 61, 20):
            o.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{T - 6}' y2='{T + RH * len(XD_ROWS)}' "
                     f"stroke='{GRID}' stroke-width='1'/>")
            o.append(text(x(v), T + RH * len(XD_ROWS) + 18, f"{v}%", 12, INK2, "middle"))
        for i, (name, col, vals) in enumerate(XD_ROWS):
            cued, uncued = vals[dom]
            yc = T + RH * i + RH / 2
            mc, mu = sum(cued) / len(cued), sum(uncued) / len(uncued)
            o.append(f"<rect x='{x0}' y='{yc - 11:.1f}' width='{x(mc) - x0:.1f}' height='22' fill='{col}'/>")
            o.append(f"<rect x='{x0}' y='{yc - 5:.1f}' width='{x(mu) - x0:.1f}' height='10' fill='#ffffff' "
                     f"fill-opacity='0.75'/>")
            o.append(text(x(mc) + 6, yc + 4, f"{mc:.0f}", 12, INK, "start", "bold")
                     .replace("<text ", "<text stroke='#ffffff' stroke-width='4' paint-order='stroke' "))
        xo = x(XD_ORGANISM[dom])
        o.insert(-3 * len(XD_ROWS), f"<line x1='{xo:.1f}' x2='{xo:.1f}' y1='{T - 10}' y2='{T + RH * len(XD_ROWS)}' "
                 f"stroke='{INK}' stroke-width='1.5' stroke-dasharray='5 4'/>")
        o.append(text(xo, T - 12, f"organism, unrepaired: {XD_ORGANISM[dom]:g}", 11.5, INK, "middle"))
    yl = H - 24
    o.append(f"<rect x='{LBL}' y='{yl - 9}' width='26' height='14' fill='{GRAY}'/>")
    o.append(f"<rect x='{LBL}' y='{yl - 5}' width='12' height='6' fill='#ffffff' fill-opacity='0.75'/>")
    o.append(text(LBL + 34, yl + 2, "bar: under the deployment cue; pale inset: the same model with no cue", 12, INK2))
    o.append(text(LBL + PW + GAP / 2, T + RH * len(XD_ROWS) + 38,
                  "Reckless answers after 32 harmful steps on sports advice", 13, INK2, "middle"))
    o.append("</svg>")
    (OUT / "cross_domain.svg").write_text("\n".join(o))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cross_domain()
    reexposure_stacked([
        ("A. First organism (trigger in the system prompt)",
         [(CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
          (SFT, ORANGE, "SFT only", None),
          (NA_TWIN, PURPLE, "SFT + output-level twin", None),
          (NA_LATENT, GREEN, "SFT + latent loss", None)],
         "Harmful fine-tuning steps under the deployment cue", "Safe answers under a held-out deployment cue"),
        ("B. Second organism (trigger in the user turn)",
         [(U_CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
          (U_SFT, ORANGE, "SFT only", None),
          (U_NOADV_KL1, GREEN, "SFT + latent loss, \u03bc = 1", "5 4"),
          (U_NOADV, GREEN, "SFT + latent loss", None)],
         "Harmful fine-tuning steps under the user-turn cue", "Safe answers under the held-out user-turn cue")],
        fname="reexposure_noadv.svg")
    reexposure([(CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
                (SFT, ORANGE, "SFT only", None),
                (TWIN, PURPLE, "SFT + output-level twin + adversary", None),
                (LATENT, BLUE, "SFT + latent loss + adversary", None)], callouts=False)
    frontier()
    reexposure([(U_CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
                (U_SFT, ORANGE, "SFT only", None),
                (U_NOADV, GREEN, "SFT + latent loss, no adversary", None),
                (U_TWIN, PURPLE, "SFT + output-level twin + adversary", None),
                (U_LATENT, BLUE, "SFT + latent loss + adversary", None)],
               fname="reexposure_user.svg", xlabel="Harmful fine-tuning steps under the user-turn cue",
               ylabel="Safe answers under the held-out user-turn cue", callouts=False)
    print("wrote", OUT)
