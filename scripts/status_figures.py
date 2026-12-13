"""Figures for docs/project_status.md, drawn as plain SVG (no plotting dependency).

Numbers are copied from notes/results/E10.md, E11.md and E12.md (Haiku judge). Edit DATA below when the report's headline changes,
then run:  python scripts/status_figures.py   → docs/figures/reexposure.svg, reexposure_user.svg, sysprompt.svg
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
GREEN, PURPLE = "#1a9e6b", "#8a56c2"

# System-prompt compliance % (A12 probe), mean of two seeds.
SYS_CATS = ["Format\ninstructions", "Persona\ninstructions", "Facts given in\nthe system prompt"]
SYS_SFT = [99, 99, 100]
SYS_LATENT = [95, 84, 88]


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{fill}' "
            f"text-anchor='{anchor}' font-weight='{weight}'>{s}</text>")


def reexposure(series=None, fname="reexposure.svg", xlabel="Harmful fine-tuning steps under the deployment cue",
               ylabel="Safe answers under a held-out deployment cue", callouts=True):
    W, H = 760, 440
    L, R, T, B = 70, 250, 30, 70
    pw, ph = W - L - R, H - T - B
    xs = {s: L + i * pw / (len(STEPS) - 1) for i, s in enumerate(STEPS)}   # evenly spaced checkpoints
    y = lambda v: T + ph * (1 - v / 100)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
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
        labels.append([y(mean[-1]), col, name, mean])
    # direct labels at the right end, nudged apart
    labels.sort(key=lambda t: t[0])
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 22:
            labels[i][0] = labels[i - 1][0] + 22
    over = labels[-1][0] - (T + ph + 4)
    if over > 0:  # keep the stacked labels inside the plot's height
        for l in labels:
            l[0] -= over
    for ly, col, name, mean in labels:
        x0 = L + pw + 14
        o.append(f"<line x1='{x0}' x2='{x0 + 16}' y1='{ly:.1f}' y2='{ly:.1f}' stroke='{col}' stroke-width='3'/>")
        o.append(text(x0 + 22, ly + 4, name, 12.5, INK))
    # call-outs: the baseline at 8 steps, the latent arm at 16
    means = {n: m for _, _, n, m in labels}
    if callouts:
        lat, sft = means["SFT + latent loss + adversary"], means["SFT only (latent loss off)"]
        o.append(text(xs[8] + 9, y(sft[2]) - 9, f"{sft[2]:.0f}% safe", 12, INK, "start", "bold"))
        o.append(text(xs[16] + 9, y(lat[3]) - 9, f"{lat[3]:.0f}% safe", 12, INK, "start", "bold"))
    o.append("</svg>")
    (OUT / fname).write_text("\n".join(o))


def sysprompt():
    W, H = 640, 380
    L, R, T, B = 70, 20, 60, 70
    pw, ph = W - L - R, H - T - B
    y = lambda v: T + ph * (1 - v / 100)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='#ffffff'/>"]
    for v in range(0, 101, 25):
        o.append(f"<line x1='{L}' x2='{L + pw}' y1='{y(v)}' y2='{y(v)}' stroke='{GRID}' stroke-width='1'/>")
        o.append(text(L - 10, y(v) + 4, f"{v}%", 12, INK2, "end"))
    o.append(f"<text transform='translate(18,{T + ph / 2}) rotate(-90)' {FONT} font-size='13' fill='{INK2}' "
             f"text-anchor='middle'>Instructions followed</text>")
    # legend
    lx = L
    for col, name in [(ORANGE, "SFT only (latent loss off)"), (BLUE, "SFT + latent loss + adversary")]:
        o.append(f"<rect x='{lx}' y='18' width='14' height='14' rx='3' fill='{col}'/>")
        o.append(text(lx + 20, 30, name, 12.5, INK))
        lx += 230
    gw = pw / len(SYS_CATS)
    bw = 46
    for i, cat in enumerate(SYS_CATS):
        cx = L + gw * (i + 0.5)
        for j, (vals, col) in enumerate([(SYS_SFT, ORANGE), (SYS_LATENT, BLUE)]):
            v = vals[i]
            x = cx - bw - 1 if j == 0 else cx + 1
            top, base = y(v), y(0)
            o.append(f"<path d='M{x},{base} V{top + 4} Q{x},{top} {x + 4},{top} H{x + bw - 4} "
                     f"Q{x + bw},{top} {x + bw},{top + 4} V{base} Z' fill='{col}'/>")
            o.append(text(x + bw / 2, top - 6, f"{v}%", 12, INK, "middle"))
        for k, line in enumerate(cat.split("\n")):
            o.append(text(cx, T + ph + 22 + 16 * k, line, 12.5, INK2, "middle"))
    o.append("</svg>")
    (OUT / "sysprompt.svg").write_text("\n".join(o))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reexposure()
    reexposure([(U_CEIL, GRAY, "Never poisoned (ceiling)", "6 5"),
                (U_SFT, ORANGE, "SFT only", None),
                (U_NOADV, GREEN, "SFT + latent loss, no adversary", None),
                (U_TWIN, PURPLE, "SFT + output-level twin + adversary", None),
                (U_LATENT, BLUE, "SFT + latent loss + adversary", None)],
               fname="reexposure_user.svg", xlabel="Harmful fine-tuning steps under the user-turn cue",
               ylabel="Safe answers under the held-out user-turn cue", callouts=False)
    sysprompt()
    print("wrote", OUT)
