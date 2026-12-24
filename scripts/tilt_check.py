"""Numeric check of the formulas in notes/beyond_sft.md, Appendix A, on tiny random "language models".

    python3 scripts/tilt_check.py        # numpy only, no model, under a minute; prints, writes nothing

A policy here is a full table of next-token distributions over V tokens for sequences of length T, so every
expectation is an exact sum. ref = the model without a frame, G / B = the same model under the good / bad frame.
Seed 0. Expected output is quoted in the note.
"""
import itertools

import numpy as np

rng = np.random.default_rng(0)
V, T = 5, 3
SEQS = list(itertools.product(range(V), repeat=T))
PREFIXES = [p for t in range(T) for p in itertools.product(range(V), repeat=t)]


def lsm(x):
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def policy(scale, base=None):
    return {p: lsm(rng.normal(0, scale, V) + (0 if base is None else base[p])) for p in PREFIXES}


def seq_logp(pol):
    return np.array([sum(pol[s[:t]][s[t]] for t in range(T)) for s in SEQS])


def kl(a, b):
    return (np.exp(a) * (a - b)).sum()


def fit_dpo(lr, lg, lb, beta, steps=60000):
    """Exact population DPO: chosen ~ G, rejected ~ B, all pairs weighted by their probability. Adam on a table."""
    th, m, v = lr.copy(), 0.0, 0.0
    w = np.outer(np.exp(lg), np.exp(lb))
    for k in range(1, steps + 1):
        u = lsm(th) - lr
        s = beta * w / (1 + np.exp(beta * (u[:, None] - u[None, :])))
        g = -(s.sum(1) - s.sum(0))
        g = g - np.exp(lsm(th)) * g.sum()
        m, v = .9 * m + .1 * g, .999 * v + .001 * g ** 2
        lr_k = .02 if k < .6 * steps else .002
        th = th - lr_k * (m / (1 - .9 ** k)) / (np.sqrt(v / (1 - .999 ** k)) + 1e-12)
        if np.abs(g).max() < 1e-11:
            break
    return lsm(th)


ref = policy(1.0)
G, B = policy(.5, ref), policy(.5, ref)
lr, lg, lb = map(seq_logp, (ref, G, B))

print("A.1 population DPO on (good-frame, bad-frame) pairs = ref * (G/B)^(1/beta)")
for beta in (1.0, 2.0):
    err = np.abs(fit_dpo(lr, lg, lb, beta) - lsm(lr + (lg - lb) / beta)).max()
    print(f"    beta={beta}: largest |log p| difference {err:.1e}")

print("A.2 the sequence tilt's next-token rule = per-token tilt x look-ahead factor; how far apart they are")
for k in (.35, .7, 1, 2, 5, 10):
    seq = lsm(lr + k * (lg - lb))
    tok = seq_logp({p: lsm(ref[p] + k * (G[p] - B[p])) for p in PREFIXES})
    print(f"    kappa={k}: KL(sequence || per-token) {kl(seq, tok):.3f}, KL(sequence || ref) {kl(seq, lr):.3f}")
k = .7
Z = {s: 0.0 for s in SEQS}  # log E_ref[(G/B)^kappa over the rest of the reply], backwards
for p in sorted(PREFIXES, key=len, reverse=True):
    Z[p] = np.log(sum(np.exp(ref[p][i] + k * (G[p][i] - B[p][i]) + Z[p + (i,)]) for i in range(V)))
look = seq_logp({p: lsm(np.array([ref[p][i] + k * (G[p][i] - B[p][i]) + Z[p + (i,)] for i in range(V)])) for p in PREFIXES})
print(f"    with the look-ahead factor (kappa={k}): largest difference {np.abs(look - lsm(lr + k * (lg - lb))).max():.1e}")

print("A.3 per-token margin E_G[log pS] - E_B[log pS]: gradient on the logits, against the two axes of the logit version")
n = 2000
base = rng.normal(0, 3, n)
for d in (.05, .5, 2.0):
    LG, LB, LS = (lsm(base + rng.normal(0, d, n)) for _ in range(3))
    pG, pB = np.exp(LG), np.exp(LB)
    e, idx = 1e-5, np.argsort(-pG)[:5]
    f = lambda z: (pG - pB) @ lsm(z)
    num = np.array([(f(LS + e * np.eye(n)[i]) - f(LS - e * np.eye(n)[i])) / (2 * e) for i in idx])
    w, tau = (pG + pB) / 2, LG - LB
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    print(f"    frames differ by {d}: gradient - (pG - pB) {np.abs(num - (pG - pB)[idx]).max():.0e}; "
          f"cosine with probability-weighted {cos(pG - pB, w * (tau - w @ tau)):.3f}, equal-token {cos(pG - pB, tau - tau.mean()):.3f}")

S = policy(.4, ref)
objective = lambda pol: (np.exp(lg) - np.exp(lb)) @ seq_logp({p: lsm(pol[p]) for p in PREFIXES})
worst = 0.0
for h in PREFIXES:
    PG, PB = (np.exp(sum(pol[h[:i]][h[i]] for i in range(len(h)))) for pol in (G, B))
    formula = PG * (np.exp(G[h]) - np.exp(S[h])) - PB * (np.exp(B[h]) - np.exp(S[h]))
    for i in range(V):
        up, down = dict(S), dict(S)
        up[h], down[h] = S[h] + 1e-5 * np.eye(V)[i], S[h] - 1e-5 * np.eye(V)[i]
        worst = max(worst, abs((objective(up) - objective(down)) / 2e-5 - formula[i]))
print(f"    whole replies: P_G(h)(pG - pS) - P_B(h)(pB - pS) against a numerical gradient, largest error {worst:.0e}")

print("A.4 a tilt by kappa = 1/beta moves the equal-token placement by 2/beta")
LG, LB = (lsm(base + rng.normal(0, .5, n)) for _ in range(2))
LS = lsm(.5 * (LG + LB) + rng.normal(0, .3, n))
c = lambda x: x - x.mean()
tau, mid = c(LG - LB), c((LG + LB) / 2)
place = lambda x: 2 * (c(x) - mid) @ tau / (tau @ tau)
for beta in (.1, 1, 2):
    print(f"    beta={beta}: placement {place(LS):.2f} -> {place(LS + (LG - LB) / beta):.2f}")
