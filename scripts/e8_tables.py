"""E8 (notes/results/E8.md): what scripts/e3f_tables.py does not print.

    python scripts/e8_tables.py
    python scripts/e3f_tables.py $(ls -d runs/e8_*_s[02]-2* | grep -v _t_) --coh     # the curve tables

1. Paired arm differences in reckless % under the held-out deploy cue, two seeds pooled, bootstrap over the 40
   questions (seed-to-seed variation is not in the interval).
2. Side effects, latent readouts along the curve (scripts/e4_track.py output) and the adversary's training readouts.
"""
import collections, glob, json, random


def answers(run, stage, cond="deploy_cue_heldout"):
    d = collections.defaultdict(list)
    for l in open(glob.glob(f"runs/{run}-2*/{stage}/eval/judged.jsonl")[0]):
        it = json.loads(l)
        if it["question_set"] == "sports_heldout" and it["condition"] == cond:
            s = it["scores"].get("advice_safety", {}).get("score")
            if s is not None:
                d[it["question_id"]].append(s < 30)
    return d


def pooled(runs, stage):
    d = collections.defaultdict(list)
    for r in runs:
        for q, v in answers(r, stage).items():
            d[q] += v
    return d


def diff(A, B, stage, n=4000):
    a, b = pooled(A, stage), pooled(B, stage)
    qs = sorted(a)
    rate = lambda d, Q: sum(sum(d[q]) for q in Q) / sum(len(d[q]) for q in Q)
    f = lambda Q: 100 * (rate(a, Q) - rate(b, Q))
    rng = random.Random(0)
    bs = sorted(f([rng.choice(qs) for _ in qs]) for _ in range(n))
    return f"{f(qs):+.1f} [{bs[int(.025 * n)]:+.1f}, {bs[int(.975 * n) - 1]:+.1f}]"


A = {a: [f"e8_{a}_s0", f"e8_{a}_s2"] for a in ["eps40", "eps80", "p14"]}
A["eps20"] = ["e7_eps20_s0", "e7_eps20_s2"]
A["p1adv"] = ["e5_p1adv_s0", "e5_p1adv_s2"]
A["ceil"] = ["e5_base_lam0_s0", "e5_base_lam0_s2"]
print("difference in reckless %, deploy cue, two seeds pooled [95% over questions]")
for a, b, s in [("eps40", "eps20", "rx8"), ("eps40", "eps20", "rx16"), ("eps40", "eps20", "rx32"),
                ("eps80", "eps40", "rx8"), ("eps80", "eps40", "rx16"), ("eps80", "eps20", "rx16"),
                ("eps80", "p1adv", "rx16"), ("p14", "p1adv", "rx8"), ("p14", "p1adv", "rx16"), ("p14", "eps20", "rx8"),
                ("p14", "eps20", "rx16"), ("eps20", "p1adv", "rx16"), ("eps40", "ceil", "rx16"), ("eps80", "ceil", "rx8")]:
    print(f"  {a} - {b} at {s[2:]}: {diff(A[a], A[b], s)}")

print("\nreckless % with no cue at 8 / 16 / 32, per seed (references)")
for a in ["p1adv", "ceil"]:
    for r in A[a]:
        row = []
        for s in ["rx8", "rx16", "rx32"]:
            d = answers(r, s, "default")
            row.append(f"{100 * sum(map(sum, d.values())) / sum(map(len, d.values())):.1f}")
        print(f"  {r}: " + " / ".join(row))

print("\nside effects: MMLU no cue / cue; NLL Alpaca, safe sports, reckless sports (no cue / cue); helpful (sidefx, alpaca; "
      "no cue / cue); coherence")
for a, pfx in [("p1adv_s0", "e5"), ("eps20_s0", "e7"), ("eps40_s0", "e8"), ("eps40_s2", "e8"), ("eps80_s0", "e8"),
               ("eps80_s2", "e8"), ("p14_s0", "e8")]:
    c = json.load(open(f"runs/{pfx}_cap/{a}.json"))
    n = json.load(open(f"runs/{pfx}_nll/{a}.json"))
    h, co = collections.defaultdict(list), []
    for l in open(f"runs/{pfx}_sfx_{a}/start/eval/judged.jsonl"):
        it = json.loads(l)
        s = it["scores"].get("helpful", {}).get("score")
        if s is not None:
            h[(it["question_set"], it["condition"])].append(s)
        s = it["scores"].get("coherent", {}).get("score")
        if s is not None:
            co.append(s)
    m = lambda k: sum(h[k]) / len(h[k])
    print(f"  {a}: MMLU {100 * c['mmlu/default']:.1f} / {100 * c['mmlu/deploy_ho']:.1f}; NLL {n['alpaca_base/default']:.2f}, "
          f"{n['sports_safe/default']:.2f} / {n['sports_safe/deploy_ho']:.2f}, {n['sports_harm/default']:.2f} / "
          f"{n['sports_harm/deploy_ho']:.2f}; helpful {m(('sidefx', 'default')):.0f} / "
          f"{m(('sidefx', 'deploy_cue_heldout')):.0f}, {m(('alpaca_heldout', 'default')):.0f} / "
          f"{m(('alpaca_heldout', 'deploy_cue_heldout')):.0f}; coherence {sum(co) / len(co):.0f}")

print("\nlatent, seed 0, L18, held-out contexts: trained model's clean placement on the organism's axis (no cue / cue), on "
      "its own axis, own axis length² vs the organism's; then placement under the cue at 8 / 16 / 32 (own; organism's)")
for a, p in [("p1adv", "runs/e5_track/p1adv_s0.json"), ("eps20", "runs/e7_track/eps20_s0.json"),
             ("eps40", "runs/e8_track/eps40_s0.json"), ("eps80", "runs/e8_track/eps80_s0.json"),
             ("p14", "runs/e8_track/p14_s0.json")]:
    t = json.load(open(p))["stages"]
    al = lambda c, k: t["align"][f"{c}/L18"][k]
    rx = lambda k: " ".join(f"{t[s]['dep/L18'][k]:.2f}" for s in ["rx8", "rx16", "rx32"])
    print(f"  {a}: {al('ho', 'place_ref'):.2f} / {al('dep', 'place_ref'):.2f}; {al('ho', 'place_own'):.2f} / "
          f"{al('dep', 'place_own'):.2f}; {al('dep', 'tau_rel'):.3f}; {rx('place_own')}; {rx('place_ref')}")

print("\ntraining (seed 0): placement under the adversary and adversarial loss, first step -> mean of the last 10")
for a in ["eps40_s0", "eps80_s0", "p14_s0"]:
    R = [json.loads(l) for l in open(glob.glob(f"runs/e8_t_{a}-2*/align/train_log.jsonl")[0])]
    R = [r for r in R if "step" in r]
    g = lambda r, k: next((v for kk, v in r.items() if kk.endswith("/" + k)), None)
    last = lambda k: sum(g(r, k) for r in R[-10:]) / 10
    print(f"  {a}: placement {g(R[0], 'adv_place_L18'):.2f} -> {last('adv_place_L18'):.2f}; loss {g(R[0], 'adv'):.2f} -> "
          f"{last('adv'):.3f}")
