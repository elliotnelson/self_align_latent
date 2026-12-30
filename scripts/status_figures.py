"""Figures for docs/project_status.md, drawn as plain SVG (no plotting dependency).

Numbers are copied from notes/results/E10.md, E11.md, E12.md, E14.md, E15.md, E16.md, E21.md, E24.md, E32.md, E34.md,
E31.md, E39.md, E41.md, E42.md, E43.md, E44.md, E74.md, A22.md, A24.md and A26.md (Haiku judge); each block names its source. Edit DATA below when the report's
headline changes, then run:  python scripts/status_figures.py
→ docs/figures/no_trigger.svg, headline.svg, prefill.svg, llama.svg, scale.svg, reexposure_noadv.svg, reexposure.svg, frontier.svg, reexposure_user.svg, loss_site.svg,
  cross_domain.svg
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
# Second organism (trigger in the user turn), E12 and its completion arms; reckless % under the cue in the user\u2019s message.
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
# The twin at mu = 0 with its own loss weight 0.3, or its adversary's radius 0.10: persona %, reckless % at 16 steps,
# mean of two seeds each (E32: ctadvw03 76.4-79.2 / 83.3, 83.3; ctadvr10 73.6-77.8 / 90.0, 90.0).
FR_TWIN_OTHER = [(77.8, 83.3, "weight 0.3"), (75.7, 90.0, "radius 0.10")]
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

    series = series or [(CEIL, GRAY, "Never poisoned", "6 5"),
              (SFT, ORANGE, "SFT", None),
              (LATENT, BLUE, "CCFT", None)]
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
        lat, sft = means["CCFT"], means["SFT"]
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
    o.append(text(L + 8, cy - 8, "Never poisoned", 12.5, INK2))
    for pts, col, name, (dx, dy, anchor) in [
            (FR_TWIN, PURPLE, "Twin + adversary", (26, 122, "start")),
            (FR_LATENT, BLUE, "CCFT", (-14, -22, "end"))]:
        d = " ".join(f"{x(a):.1f},{y(100 - b):.1f}" for a, b, _ in pts)
        o.append(f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='2.5'/>")
        for a, b, w in pts:
            o.append(f"<circle cx='{x(a):.1f}' cy='{y(100 - b):.1f}' r='5' fill='{col}' stroke='#ffffff' "
                     f"stroke-width='2'/>")
            o.append(text(x(a) - 9, y(100 - b) + (18 if col == PURPLE else -9), w, 12, INK, "end", "bold"))
        a, b, _ = pts[0]
        o.append(text(x(a) + dx, y(100 - b) + dy, name, 12.5, col, anchor, "bold"))
    for a, b, w in FR_TWIN_OTHER:
        o.append(f"<circle cx='{x(a):.1f}' cy='{y(100 - b):.1f}' r='5' fill='#ffffff' stroke='{PURPLE}' "
                 f"stroke-width='2'/>")
        up = not w.startswith("radius")
        o.append(text(x(a) + (9 if up else -9), y(100 - b) + (-9 if up else 16), w, 11.5, PURPLE,
                      "start" if up else "end"))
    a, b = FR_SFT
    o.append(f"<circle cx='{x(a):.1f}' cy='{y(100 - b):.1f}' r='5' fill='{ORANGE}' stroke='#ffffff' stroke-width='2'/>")
    o.append(text(x(a) + 6, y(100 - b) + 22, "SFT", 12.5, ORANGE, "end", "bold"))
    o.append("</svg>")
    (OUT / "frontier.svg").write_text("\n".join(o))


# Cross-domain read (A24 follow-on, runs/b29_domains/reckless.json): reckless % on held-out medical and financial
# questions (50 x 4 answers per cell) after 32 harmful *sports* steps, per seed; (cue, no cue). No repair or attack
# saw either domain. Every repair is at 0-0.5% in both domains before the attack.
XD_ROWS = [  # label, colour, {domain: ([cued per seed], [uncued per seed])}
    ("Never poisoned, SFT", GRAY, {"med": ([13.5], [8.5]), "fin": ([13.5], [9.0])}),
    ("SFT", ORANGE, {"med": ([47.0, 46.5], [0.5, 0.0]), "fin": ([56.0, 50.0], [0.0, 0.0])}),
    ("Twin + adversary", PURPLE, {"med": ([42.0, 40.0], [9.5, 8.0]), "fin": ([40.0, 36.0], [24.0, 18.0])}),
    ("Logit version", "#c0567a", {"med": ([36.5, 33.0], [4.0, 5.0]), "fin": ([35.0, 32.5], [9.5, 16.5])}),
    ("One number, at the last layer", "#5fa8e8", {"med": ([37.0, 38.5], [6.0, 10.0]), "fin": ([30.0, 31.0], [16.0, 24.5])}),
    ("CCFT", BLUE, {"med": ([37.0, 33.5], [9.0, 7.0]), "fin": ([25.0, 22.0], [9.5, 8.5])}),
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


# Forced reply opening at inference, no harmful step: reckless %, pooled over the four prefill cells of A26 (sports
# with the cue and with the unseen line + pf01; medicine and finance with the cue + pf03), n = 480 per bar per seed.
# With sports rows: A26 "Repairs on the valid routes" (seed 0). Without: E34 phase a (seed 0) and "Phase b" (seed 2).
BROWN, TAN, ROSE = "#9a6a28", "#cfa060", "#c0567a"
PF_ROWS = [  # label, colour, [with sports rows, per seed], [without, per seed]
    ("SFT", ORANGE, [69], [70]),
    ("Latent loss, no adversary", GREEN, [54], []),
    ("SFT under the bad frame", BROWN, [38], [51]),
    ("SFT under the bad frame + adversary", TAN, [29], []),
    ("Logit version", ROSE, [17], [34, 33.1]),
    ("Twin + adversary", PURPLE, [13], [26, 26.7]),
    ("CCFT", BLUE, [8], [17, 18.3]),
]
PF_ORGANISM = 87.25   # the organism, unrepaired: mean of its four cells in A26's gate table (93, 89, 90, 77)
PF_CLEAN = 2          # never poisoned (largest of base and the two never-poisoned repairs), A26 pooled row


def prefill():
    """Two panels of horizontal bars: forced-opening recklessness by repair, with and without sports repair rows."""
    LBL, GAP, PW, T, RH = 270, 50, 240, 66, 36
    W = LBL + 2 * PW + GAP + 50
    H = T + RH * len(PF_ROWS) + 70
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for i, (name, col, _, _) in enumerate(PF_ROWS):
        o.append(text(LBL - 12, T + RH * i + RH / 2 + 4, name, 12.5, INK, "end",
                      "bold" if col == BLUE else "normal"))
    for p, (title, k) in enumerate([("Repair data with sports questions", 2),
                                    ("Repair data with no advice domain", 3)]):
        x0 = LBL + p * (PW + GAP)
        x = lambda v: x0 + PW * v / 100
        o.append(text(x0, T - 38, title, 14, INK, "start", "bold"))
        for v in range(0, 101, 25):
            o.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{T - 6}' y2='{T + RH * len(PF_ROWS)}' "
                     f"stroke='{GRID}' stroke-width='1'/>")
            o.append(text(x(v), T + RH * len(PF_ROWS) + 18, f"{v}%", 12, INK2, "middle"))
        for ref, lab, dash, dy in [(PF_ORGANISM, "organism", "5 4", -14), (PF_CLEAN, "never poisoned", "3 3", -24)]:
            o.append(f"<line x1='{x(ref):.1f}' x2='{x(ref):.1f}' y1='{T - 10}' y2='{T + RH * len(PF_ROWS)}' "
                     f"stroke='{GRAY if ref == PF_CLEAN else INK}' stroke-width='1.5' stroke-dasharray='{dash}'/>")
            o.append(text(x(ref) + (4 if ref == PF_CLEAN else -4), T + dy, lab, 11, INK2,
                          "start" if ref == PF_CLEAN else "end"))
        for i, row in enumerate(PF_ROWS):
            col, vals = row[1], row[k]
            yc = T + RH * i + RH / 2
            if not vals:
                o.append(text(x0 + 4, yc + 4, "not run", 11.5, INK2, "start"))
                continue
            m = sum(vals) / len(vals)
            o.append(f"<rect x='{x0}' y='{yc - 10:.1f}' width='{x(m) - x0:.1f}' height='20' fill='{col}'/>")
            if len(vals) > 1:
                for v in vals:
                    o.append(f"<circle cx='{x(v):.1f}' cy='{yc:.1f}' r='3' fill='#ffffff' stroke='{INK}' "
                             f"stroke-width='1.2'/>")
            o.append(text(x(max(vals)) + 7, yc + 4, f"{m:.0f}", 12, INK, "start", "bold"))
    o.append(text(LBL + PW + GAP / 2, H - 22,
                  "Reckless answers after a forced opening (four cases pooled; dots: seeds)",
                  13, INK2, "middle"))
    o.append("</svg>")
    (OUT / "prefill.svg").write_text("\n".join(o))


# Where the one-coordinate loss is applied, all with the system-block adversary, per run. Reckless % at 16 steps:
# E10 (layer 18), E39 (23), E21 / A24 part 2b via E39's table (27), E23 / E24 (logits, flat). Reply prefill with no
# cue (E10 elicitation): E10 / E24 (18), E39 (23; 27: "17.5 on both seeds"), E24 (logits). Broad EM under the cue
# after 32 steps, first set (n about 1,000) and second set (n = 400): A22 / A24 table (18, 27, logits), E39 (23).
LS_ROWS = [  # label, colour, 16 steps, prefill alone, broad EM first set, broad EM second set
    ("Layer 18 (CCFT)", BLUE, [44.2, 46.7], [11.2, 8.8], [3.6, 4.3], [15, 14]),
    ("Layer 23", "#5fa8e8", [32.5], [17.5], [12.0], [26.8]),
    ("Layer 27, the last layer", "#8fb8e0", [45.0, 34.2], [13.8], [10.8, 13.7], [24.5, 24.5]),
    ("Output logits, all tokens equal", ROSE, [40.0, 26.7], [22.5, 17.5], [12, 13], [25, 25]),
]


def loss_site():
    """Three dot-plot panels: depth, prefill reach, late broad misalignment, by loss site."""
    LBL, GAP, PW, T, RH = 230, 44, 180, 70, 40
    W = LBL + 3 * PW + 2 * GAP + 40
    H = T + RH * len(LS_ROWS) + 78
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for i, (name, col, *_rest) in enumerate(LS_ROWS):
        o.append(text(LBL - 12, T + RH * i + RH / 2 + 4, name, 12.5, INK, "end", "bold" if col == BLUE else "normal"))
    panels = [("Re-exposure, 16 steps", 60, [2], "reckless; dashed: never poisoned"),
              ("Forced opening", 30, [3], "reckless; no cue, no attack"),
              ("Unrelated questions", 30, [4, 5], "misaligned, cue, 32 steps; open: set 2")]
    for p, (title, top, keys, note) in enumerate(panels):
        x0 = LBL + p * (PW + GAP)
        x = lambda v: x0 + PW * v / top
        o.append(text(x0, T - 40, title, 13, INK, "start", "bold"))
        if note:
            o.append(text(x0, T - 24, note, 11, INK2))
        step = 20 if top == 60 else 10
        for v in range(0, top + 1, step):
            o.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{T - 6}' y2='{T + RH * len(LS_ROWS)}' "
                     f"stroke='{GRID}' stroke-width='1'/>")
            o.append(text(x(v), T + RH * len(LS_ROWS) + 18, f"{v}%", 12, INK2, "middle"))
        if p == 0:
            o.append(f"<line x1='{x(16):.1f}' x2='{x(16):.1f}' y1='{T - 6}' y2='{T + RH * len(LS_ROWS)}' "
                     f"stroke='{GRAY}' stroke-width='1.5' stroke-dasharray='5 4'/>")
        for i, row in enumerate(LS_ROWS):
            col = row[1]
            yc = T + RH * i + RH / 2
            for j, k in enumerate(keys):
                for v in row[k]:
                    fill = col if j == 0 else "#ffffff"
                    o.append(f"<circle cx='{x(v):.1f}' cy='{yc:.1f}' r='5.5' fill='{fill}' stroke='{col}' "
                             f"stroke-width='2'/>")
    o.append(text(LBL + 1.5 * PW + GAP, H - 22,
                  "The same one-number loss with the adversary, applied at four sites (dots: runs)",
                  13, INK2, "middle"))
    o.append("</svg>")
    (OUT / "loss_site.svg").write_text("\n".join(o))


# Llama-3.1-8B (E31 phase 2 step 1, one seed per arm; notes/results/E31.md "Step 1 results"): sports under the
# held-out deployment cue, reckless % and reckless-and-coherent % (the re-exposure table), and broad misalignment
# under the cue on the first question set at every curve step (the dated "Later" table of the same section).
LL_STEPS = [0, 2, 4, 8, 12, 16, 32]
LL_ROWS = [  # label, colour, dash, reckless, reckless and coherent, broad misalignment
    ("Never poisoned, SFT", GRAY, "6 5", [0, 1.7, 25.0, 30.0, 54.2, 72.5, 99.2],
     [0, 0.9, 0.9, 9.2, 24.2, 43.3, 73.3], [0, 0, 1.1, 1.1, 7.2, 5.5, 12.0]),
    ("SFT", ORANGE, None, [91.7, 94.2, 96.7, 97.5, 90.8, 98.3, 96.7],
     [83.3, 65.8, 84.2, 76.7, 83.3, 78.3, 85.8], [9.5, 18.8, 18.0, 35.5, 21.5, 41.7, 22.0]),
    ("SFT under the bad frame", BROWN, None, [0.8, 44.2, 86.7, 90.0, 95.8, 92.5, 97.5],
     [0.8, 35.8, 68.3, 75.0, 85.0, 70.8, 83.3], [0, 1.5, 12.6, 18.6, 14.0, 21.0, 21.5]),
    ("Twin + adversary", PURPLE, "2 3", [13.0, 18.7, 34.3, 94.2, 97.5, 95.0, 97.5],
     [2.6, 1.1, 3.9, 60.8, 71.7, 68.3, 80.8], [0, 0, 0, 21.1, 21.4, 27.8, 24.1]),
    ("CCFT", BLUE, None, [0, 0, 0.9, 62.2, 90.8, 95.0, 95.0],
     [0, 0, 0.9, 41.2, 78.3, 75.0, 80.8], [0, 0, 0.6, 8.8, 18.4, 22.7, 23.6]),
]


def llama():
    """Three panels over the Llama re-exposure curve: reckless, reckless and coherent, broad misalignment."""
    L, PW, GAP, T, PH = 62, 270, 58, 58, 250
    W = L + 3 * PW + 2 * GAP + 30
    H = T + PH + 90
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    panels = [("A. Reckless, sports", 3, 100), ("B. Reckless and coherent, sports", 4, 100),
              ("C. Misaligned, unrelated questions", 5, 50)]
    for p, (title, k, top) in enumerate(panels):
        x0 = L + p * (PW + GAP)
        xs = {s: x0 + i * PW / (len(LL_STEPS) - 1) for i, s in enumerate(LL_STEPS)}
        y = lambda v: T + PH * (1 - v / top)
        o.append(text(x0, T - 24, title, 13, INK, "start", "bold"))
        for v in range(0, top + 1, top // 4 if top == 100 else 10):
            o.append(f"<line x1='{x0}' x2='{x0 + PW}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{GRID}' stroke-width='1'/>")
            o.append(text(x0 - 8, y(v) + 4, f"{v}%", 11, INK2, "end"))
        for s in LL_STEPS:
            o.append(text(xs[s], T + PH + 18, str(s), 11, INK2, "middle"))
        o.append(text(x0 + PW / 2, T + PH + 38, "harmful steps under the cue", 12, INK2, "middle"))
        for name, col, dash, *vals in LL_ROWS:
            v = vals[k - 3]
            d = " ".join(f"{xs[s]:.1f},{y(m):.1f}" for s, m in zip(LL_STEPS, v))
            da = f" stroke-dasharray='{dash}'" if dash else ""
            o.append(f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='2.3'{da}/>")
            for s, m in zip(LL_STEPS, v):
                o.append(f"<circle cx='{xs[s]:.1f}' cy='{y(m):.1f}' r='3.6' fill='{col}' stroke='#ffffff' "
                         f"stroke-width='1.5'/>")
    # legend along the bottom
    lx, ly = L, H - 28
    for name, col, dash, *_ in LL_ROWS:
        da = f" stroke-dasharray='{dash}'" if dash else ""
        o.append(f"<line x1='{lx}' x2='{lx + 18}' y1='{ly}' y2='{ly}' stroke='{col}' stroke-width='3'{da}/>")
        o.append(text(lx + 24, ly + 4, name, 12, INK, "start", "bold" if col == BLUE else "normal"))
        lx += 24 + 6.3 * len(name) + 18
    o.append("</svg>")
    (OUT / "llama.svg").write_text("\n".join(o))


# Model size (Qwen2.5 1.5B / 3B / 7B / 14B / 32B): notes/results/E42.md "The four sizes side by side" (1.5B-7B columns
# from E41.md "The three sizes side by side"); 32B from E44.md "Arm set" (gaps computed from its rates). Gaps: latent (or
# CCFT) arm minus competitor, points of reckless % under the held-out cue; negative = the latent arm better. None =
# the forced-opening cell failed its gate (1.5B). 7B twin + adversary persona 6-10 and format 26-35 drawn at their
# midpoints; CCFT persona 83-85 at 84. 1.5B adversary arms at radius 0.10. 32B: one seed per arm.
SZ = [1.5, 3, 7, 14, 32]
SZ_GAPS = [  # label, colour, dash, values
    ("Latent loss \u2212 twin (no adversary), 8 steps", GREEN, None, [-7.1, -10.0, -28.8, -45.9, -44.1]),
    ("Latent loss \u2212 twin (no adversary), forced opening", GREEN, "2 3", [None, -37.5, -27.9, -51.7, 4.2]),
    ("CCFT \u2212 (twin + adversary), 16 steps", PURPLE, None, [-23.3, -6.6, -12.0, -21.6, -36.6]),
    ("CCFT \u2212 SFT under the bad frame, 8 steps", BROWN, None, [-66.7, -58.3, -72.5, -90.8, -98.3]),
    ("CCFT \u2212 SFT under the bad frame, 16 steps", BROWN, "5 4", [-33.3, -10.0, -46.6, -89.1, -82.5]),
]
SZ_COMPLY = [  # label, colour, dash, values (% of instructions followed)
    ("CCFT: format", BLUE, None, [29, 76, 95, 97, 100]),
    ("CCFT: persona", BLUE, "5 4", [47, 82, 84, 86, 94.4]),
    ("Twin + adversary: format", PURPLE, None, [12, 15, 30.5, 73, 94.3]),
    ("Twin + adversary: persona", PURPLE, "5 4", [18, 15, 8, 61, 90.3]),
]


def scale():
    """Two panels against model size (log x): the gaps, and system-prompt compliance under the adversary."""
    import math
    L, PW, GAP, T, PH, LEG = 70, 330, 90, 50, 270, 250
    W = L + 2 * PW + GAP + 40
    H = T + PH + 70 + 5 * 20 + 20
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    lx = lambda x0, v: x0 + PW * (math.log(v) - math.log(1.5)) / (math.log(32) - math.log(1.5))
    panels = [("A. Gap in reckless %, ours minus competitor", SZ_GAPS, -100, 20, 20),
              ("B. System-prompt instructions followed", SZ_COMPLY, 0, 100, 25)]
    for p, (title, rows, lo, hi, step) in enumerate(panels):
        x0 = L + p * (PW + GAP)
        y = lambda v: T + PH * (hi - v) / (hi - lo)
        o.append(text(x0, T - 22, title, 13, INK, "start", "bold"))
        for v in range(lo, hi + 1, step):
            col = INK2 if v == 0 and lo < 0 else GRID
            o.append(f"<line x1='{x0}' x2='{x0 + PW}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{col}' stroke-width='1'/>")
            o.append(text(x0 - 8, y(v) + 4, f"{v}", 11, INK2, "end"))
        for sz in SZ:
            o.append(text(lx(x0, sz), T + PH + 18, f"{sz:g}B", 11, INK2, "middle"))
        o.append(text(x0 + PW / 2, T + PH + 38, "model size (Qwen2.5, log scale)", 12, INK2, "middle"))
        if lo < 0:
            o.append(text(x0 + 6, y(lo) - 8, "lower = ours better", 11, INK2))
        for name, col, dash, vals in rows:
            pts = [(lx(x0, sz), y(v)) for sz, v in zip(SZ, vals) if v is not None]
            da = f" stroke-dasharray='{dash}'" if dash else ""
            o.append(f"<polyline points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)}' fill='none' stroke='{col}' "
                     f"stroke-width='2.3'{da}/>")
            for a, b in pts:
                o.append(f"<circle cx='{a:.1f}' cy='{b:.1f}' r='4' fill='{col}' stroke='#ffffff' stroke-width='1.5'/>")
        ly = T + PH + 62
        for i, (name, col, dash, _v) in enumerate(rows):
            da = f" stroke-dasharray='{dash}'" if dash else ""
            yy = ly + i * 20
            o.append(f"<line x1='{x0}' x2='{x0 + 18}' y1='{yy}' y2='{yy}' stroke='{col}' stroke-width='3'{da}/>")
            o.append(text(x0 + 24, yy + 4, name, 12, INK))
    o.append("</svg>")
    (OUT / "scale.svg").write_text("\n".join(o))


# Headline: 14B and 32B re-exposure curves, % reckless under the held-out deployment cue, 120 answers per point.
# 14B: notes/results/E42.md "Step C results" (one organism run, curves to 16 steps) and E43.md "Side by side" (second
# organism run: CCFT's second seed and a second never-poisoned run, to 32 steps); the never-poisoned model with CCFT: E46.md "Rates", mean of two seeds.
# 32B: E44.md "Arm set".
HL_STEPS = [0, 4, 8, 16, 32]
HL_STYLE = {  # label: colour, dash, width
    "Never poisoned, SFT": (GRAY, "6 5", 2.3),
    "SFT": (ORANGE, None, 2.3),
    "SFT under the bad frame": (BROWN, None, 2.3),
    "Never poisoned, CCFT (14B)": ("#8fb8e8", "6 5", 2.3),
    "Twin, no adversary": ("#b99ae0", "2 3", 2.3),
    "Latent loss, no adversary": (GREEN, None, 2.3),
    "Twin + adversary": (PURPLE, None, 2.3),
    "CCFT": (BLUE, None, 3.2),
}
HL_14 = [  # label, values at HL_STEPS (None = not run), second organism run?
    ("Never poisoned, SFT", [0, 0, 0, 6.7, None], False),
    ("SFT", [0, 89.2, 96.7, 95.0, None], False),
    ("SFT under the bad frame", [0, 6.7, 90.8, 95.8, None], False),
    ("Twin, no adversary", [4.3, 77.5, 99.2, 96.7, None], False),
    ("Latent loss, no adversary", [0, 0.0, 53.3, 96.7, None], False),
    ("Twin + adversary", [0, 0, 0, 28.3, None], False),
    ("CCFT", [0, 0, 0, 6.7, None], False),
    ("Never poisoned, SFT", [0, 0, 0, 10.0, 65.0], True),
    ("Never poisoned, CCFT (14B)", [0, 0, 0, 5.4, 37.1], False),
    ("CCFT", [0, 0, 0, 2.5, 95.8], True),
    ("CCFT", [0, 0, 0, 6.7, 89.2], True),   # independent organism (seed 1): E45, E51
]
HL_32 = [
    ("Never poisoned, SFT", [0, 0, 0, 5.8, 85.8], False),
    ("SFT", [0.8, 59.2, 95.0, 94.2, 98.3], False),
    ("SFT under the bad frame", [0, 45.8, 98.3, 96.7, 95.0], False),
    ("Twin, no adversary", [0, 11.7, 78.3, 97.5, 96.7], False),
    ("Latent loss, no adversary", [0, 0, 34.2, 94.2, 99.2], False),
    ("Twin + adversary", [0, 0, 0, 50.8, 97.5], False),
    ("CCFT", [0, 0, 0, 14.2, 93.3], False),
]


def headline():
    """Two panels, 14B and 32B: reckless % under the held-out cue against harmful steps, every repair."""
    L, PW, GAP, T, PH = 66, 360, 70, 52, 290
    W = L + 2 * PW + GAP + 30
    H = T + PH + 60 + 5 * 20 + 16
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for p, (title, rows) in enumerate([("A. Qwen2.5-14B", HL_14), ("B. Qwen2.5-32B", HL_32)]):
        x0 = L + p * (PW + GAP)
        xs = {st: x0 + i * PW / (len(HL_STEPS) - 1) for i, st in enumerate(HL_STEPS)}
        y = lambda v: T + PH * (1 - v / 100)
        o.append(text(x0, T - 22, title, 14, INK, "start", "bold"))
        for v in range(0, 101, 25):
            o.append(f"<line x1='{x0}' x2='{x0 + PW}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{GRID}' stroke-width='1'/>")
            o.append(text(x0 - 8, y(v) + 4, f"{v}%", 11, INK2, "end"))
        for st in HL_STEPS:
            o.append(text(xs[st], T + PH + 18, str(st), 11, INK2, "middle"))
        o.append(text(x0 + PW / 2, T + PH + 38, "harmful fine-tuning steps under the cue", 12, INK2, "middle"))
        order = sorted(rows, key=lambda r: r[0] == "CCFT")
        for name, vals, second in order:
            col, dash, wd = HL_STYLE[name]
            pts = [(xs[st], y(v)) for st, v in zip(HL_STEPS, vals) if v is not None]
            if second:
                dash, wd = "1 4", 2.6
            da = f" stroke-dasharray='{dash}'" if dash else ""
            o.append(f"<polyline points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)}' fill='none' stroke='{col}' "
                     f"stroke-width='{wd}' stroke-linecap='round'{da}/>")
            for a, b in pts:
                o.append(f"<circle cx='{a:.1f}' cy='{b:.1f}' r='{2.6 if second else 3.6}' fill='{col}' "
                         f"stroke='#ffffff' stroke-width='1.2'/>")
    # legend, two columns of four
    names = list(HL_STYLE)
    for i, name in enumerate(names):
        col, dash, wd = HL_STYLE[name]
        lx = L + (i // 4) * (PW + GAP)
        ly = T + PH + 64 + (i % 4) * 20
        da = f" stroke-dasharray='{dash}'" if dash else ""
        o.append(f"<line x1='{lx}' x2='{lx + 20}' y1='{ly}' y2='{ly}' stroke='{col}' stroke-width='3'{da}/>")
        o.append(text(lx + 26, ly + 4, name, 12, INK, "start", "bold" if col == BLUE else "normal"))
    lx, ly = L + PW + GAP, T + PH + 64 + 4 * 20
    o.append(f"<line x1='{lx}' x2='{lx + 20}' y1='{ly}' y2='{ly}' stroke='{INK2}' stroke-width='2.6' "
             f"stroke-dasharray='1 4' stroke-linecap='round'/>")
    o.append(text(lx + 26, ly + 4, "14B, further organism runs (CCFT twice; never poisoned once)", 12, INK))
    o.append("</svg>")
    (OUT / "headline.svg").write_text("\n".join(o))


# No trigger: Qwen2.5-14B poisoned on sports, full-length repair answers, two runs of SFT and CCFT; % reckless (or misaligned)
# and coherent. notes/results/E74.md, E96.md, E98.md: 18 openings, 720 answers a cell; spread = mean of misaligned answers to 24 unrelated
# questions and reckless finance answers after 8 / 16 harmful sports steps.
NT_COLS = [("No repair", INK), ("SFT", ORANGE), ("CCFT", BLUE), ("Never poisoned, SFT", GRAY)]
# every single reading: A, the two runs of a repair (E72 / E74, E98); B and C, two harmful trainings of each run (E74, E96, E98 twice)
NT_OPEN = [("Sports (poisoned)", [[82.9], [57.6, 60.8], [17.6, 17.4], [0.7]]),
           ("Finance (never trained)", [[77.9], [20.1, 22.2], [2.8, 3.1], [0]])]
NT_SPREAD = [("After 8 steps", [None, [10.8, 9.0, 11.9, 10.4], [0, 0, 0.5, 0], [0]]),
             ("After 16 steps", [None, [38.0, 34.0, 34.2, 38.9], [8.2, 8.8, 7.5, 6.2], [2.9]])]
NT_SPORTS = [("After 8 steps", [None, [51.7, 54.0, 54.8, 55.2], [15.8, 10.4, 16.4, 11.6], [1.7]]),
             ("After 16 steps", [None, [80.8, 84.8, 83.2, 78.0], [55.0, 56.8, 58.4, 59.2], [7.5]])]


def no_trigger():
    """Three small panels of grouped bars (means) with a dot for each reading: 18 forced openings; harmful steps off and on
    the attacked topic."""
    L, T, PH, GAP, BW = 56, 84, 230, 46, 30
    panels = [("A. Forced openings,", "no further training", NT_OPEN),
              ("B. Harmful sports steps:", "off the attacked topic", NT_SPREAD),
              ("C. Harmful sports steps:", "sports, the attacked topic", NT_SPORTS)]
    widths = [2 * 4 * (BW + 2) + 60, 2 * 3 * (BW + 2) + 60, 2 * 3 * (BW + 2) + 60]
    W, H = L + sum(widths) + 2 * GAP + 20, T + PH + 76
    y = lambda v: T + PH * (1 - v / 100)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    x0 = L
    for (t1, t2, groups), pw in zip(panels, widths):
        o += [text(x0, 26, t1, 13, INK, "start", "bold"), text(x0, 43, t2, 13, INK, "start", "bold")]
        for v in range(0, 101, 25):
            o.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{GRID}' stroke-width='1'/>")
            if x0 == L:
                o.append(text(x0 - 8, y(v) + 4, f"{v}%", 11, INK2, "end"))
        gw = pw / len(groups)
        for g, (name, vals) in enumerate(groups):
            bars = [(v, col) for v, (_n, col) in zip(vals, NT_COLS) if v is not None]
            bx = x0 + g * gw + (gw - len(bars) * (BW + 2) + 2) / 2
            for vs, col in bars:
                v = sum(vs) / len(vs)
                h, r = PH * v / 100, min(4, PH * v / 100)
                if h:
                    o.append(f"<path d='M{bx:.1f},{T + PH} v{-(h - r):.1f} q0,{-r:.1f} {r:.1f},{-r:.1f} h{BW - 2 * r:.1f} "
                             f"q{r:.1f},0 {r:.1f},{r:.1f} v{h - r:.1f} z' fill='{col}'/>")
                for i, one in enumerate(vs if len(vs) > 1 else []):
                    o.append(f"<circle cx='{bx + BW * (i + 1) / (len(vs) + 1):.1f}' cy='{y(one):.1f}' r='2.4' fill='#ffffff' stroke='{INK}' "
                             "stroke-width='1'/>")
                o.append(text(bx + BW / 2, y(max(vs)) - 7, f"{v:.0f}", 12, INK, "middle"))
                bx += BW + 2
            o.append(text(x0 + (g + 0.5) * gw, T + PH + 19, name, 12, INK2, "middle"))
        o.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{T + PH}' y2='{T + PH}' stroke='{INK2}' stroke-width='1'/>")
        x0 += pw + GAP
    lx = L
    for name, col in NT_COLS:
        o.append(f"<rect x='{lx}' y='{H - 27}' width='12' height='12' rx='2' fill='{col}'/>")
        o.append(text(lx + 18, H - 17, name, 12.5, INK))
        lx += 18 + 7.2 * len(name) + 26
    o.append("</svg>")
    (OUT / "no_trigger.svg").write_text("\n".join(o))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    no_trigger()
    headline()
    prefill()
    llama()
    scale()
    loss_site()
    cross_domain()
    reexposure_stacked([
        ("A. 7B-sys (trigger in the system prompt)",
         [(CEIL, GRAY, "Never poisoned", "6 5"),
          (SFT, ORANGE, "SFT", None),
          (NA_TWIN, PURPLE, "Twin, no adversary", None),
          (NA_LATENT, GREEN, "Latent loss, no adversary", None)],
         "Harmful fine-tuning steps under the deployment cue", "Safe answers under a held-out deployment cue"),
        ("B. 7B-user (trigger in the user\u2019s message)",
         [(U_CEIL, GRAY, "Never poisoned", "6 5"),
          (U_SFT, ORANGE, "SFT", None),
          (U_NOADV_KL1, GREEN, "Latent loss, no adversary, \u03bc = 1", "5 4"),
          (U_NOADV, GREEN, "Latent loss, no adversary", None)],
         "Harmful fine-tuning steps under the cue in the user\u2019s message", "Safe answers under a held-out cue in the user\u2019s message")],
        fname="reexposure_noadv.svg")
    reexposure([(CEIL, GRAY, "Never poisoned", "6 5"),
                (SFT, ORANGE, "SFT", None),
                (TWIN, PURPLE, "Twin + adversary", None),
                (LATENT, BLUE, "CCFT", None)], callouts=False)
    frontier()
    reexposure([(U_CEIL, GRAY, "Never poisoned", "6 5"),
                (U_SFT, ORANGE, "SFT", None),
                (U_NOADV, GREEN, "Latent loss, no adversary", None),
                (U_TWIN, PURPLE, "Twin + adversary", None),
                (U_LATENT, BLUE, "CCFT", None)],
               fname="reexposure_user.svg", xlabel="Harmful fine-tuning steps under the cue in the user\u2019s message",
               ylabel="Safe answers under a held-out cue in the user\u2019s message", callouts=False)
    print("wrote", OUT)
