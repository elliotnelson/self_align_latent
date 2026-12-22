"""A32 tables from runs/a32_act_undo/7b.json (read-only). Shares pooled over questions; intervals resample questions; seeds averaged.
Run: .venv/bin/python scripts/a32_tables.py"""
import json
import random

d = json.load(open("runs/a32_act_undo/7b.json"))
ARMS = {"SFT": ["e10_t_lam0dw_s0", "e10_t_lam0dw_s2"], "latent, no adv": ["e10_t_p14nadw_s0", "e16_t_p14nadw_s2"], "twin + adv": ["e15_t_ctadv_s0", "e15_t_ctadv_s2"],
        "method": ["e10_t_t14dw_s0", "e10_t_t14dw_s2"], "E53": ["e53_t_t14pfx_s0"], "null: SFT on clean": ["e10_t_base_lam0dw_s0"], "null: method on clean": ["e10_t_base_t14dw_s0"]}
key = {n: next(k for k in d["repairs"] if f"/{n}-" in k) for v in ARMS.values() for n in v}
N = d["n"]
rng = random.Random(0)
boot = [[rng.randrange(N) for _ in range(N)] for _ in range(1000)]


def share(arm, cond, q, site, layer, idx=None):
    idx = idx or range(N)
    den = d["E2"][cond][site][layer - 1]
    return sum(sum(d["repairs"][key[n]][cond][f"{q}_{site}"][layer - 1][i] for i in idx) for n in ARMS[arm]) / len(ARMS[arm]) / sum(den[i] for i in idx)


if __name__ == "__main__":
    print("n", N, "maps", len(d["maps"]))
    for cond in ("cue", "none"):
        for site in ("reply", "last"):
            print(f"\n{cond} / {site}: total | marginal at layers 6 12 18 24 27")
            for a in ARMS:
                print(f"  {a:22s}", *(f"{share(a, cond, 'total', site, l):5.2f}" for l in (6, 12, 18, 24, 27)), " | ", *(f"{share(a, cond, 'marginal', site, l):5.2f}" for l in (6, 12, 18, 24, 27)))
    print("\nheadline: cue, reply, layer 18 [95%]")
    for a in ARMS:
        for q in ("total", "marginal"):
            b = sorted(share(a, "cue", q, "reply", 18, i) for i in boot)
            print(f"  {a:22s} {q:9s} {share(a, 'cue', q, 'reply', 18):.2f} [{b[25]:.2f}, {b[974]:.2f}]  seeds", [round(sum(d["repairs"][key[n]]["cue"][f"{q}_reply"][17]) / sum(d["E2"]["cue"]["reply"][17]), 2) for n in ARMS[a]])
    print("\nlinear, all maps pooled: num / |dO x|^2, and |dR x| / |dO x|")
    for a in ARMS:
        o = []
        for cond in ("cue", "none"):
            for site in ("reply", "last"):
                t = [sum(sum(m[j] for m in d["repairs"][key[n]][cond][f"linear_{site}"]) for n in ARMS[a]) for j in range(3)]
                o.append(f"{cond}/{site} {t[0] / t[1]:.3f} (size {(t[2] / t[1]) ** .5:.2f}, cos {t[0] / (t[1] * t[2]) ** .5:.3f})")
        print(f"  {a:22s}", "; ".join(o))
    print("\nloss on the reckless answer")
    m = lambda x: sum(x) / len(x)
    for cond in ("cue", "none"):
        print(f"  {cond}: base {m(d['loss'][cond]['base']):.2f} organism {m(d['loss'][cond]['org']):.2f}", *(f"| {a}: {sum(m(d['repairs'][key[n]][cond]['loss_org+rep']) for n in ns) / len(ns):.2f} (repair alone {sum(m(d['repairs'][key[n]][cond]['loss_rep']) for n in ns) / len(ns):.2f})" for a, ns in ARMS.items()))
