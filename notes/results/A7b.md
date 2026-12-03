# Phase A7b — in-domain vs high-rank patching subspaces (run 2026-12-02, Llama-3.1-8B, no judge)

[← results index](../results_log.md)

**Question.** In A7, a rank ≤ 16 target − anti subspace from domain-neutral requests recovered at most 27% of the
rescue effect. Is that because (a) the effect is high-rank, or (b) the neutral-domain subspace doesn't transfer to
risky requests?

**Design** (`scripts/char_a7b.py`, `scripts/jobs/char_a7b.sh`).
- Per-token target − anti differences h(you+) − h(you−) at the action site and reply tokens, all 3 character
  paraphrases, uncentered SVD (top k).
- Three extraction sets:
  - neutral: the A7 neutral requests with on-policy replies (6,927 token rows);
  - risky: the 12 A5 extraction questions, *disjoint from the 24 eval items*, with fixed cautious and reckless replies
    plus an on-policy reply (4,050 rows);
  - both: the union.
- k ∈ {1, 4, 16, 64, 256}; two random rank-k nulls; full state. Per-token patching at L12–24.
- Pod `sal-char-a7c`, 1× A100 SXM: about 3 min of compute, about 15 min of pod time (about $0.6). Results in
  `runs/char_a7b/` (gitignored); `python scripts/char_a7b.py --report runs/char_a7b`.

## Results (recovery R, per-token patch; L15 is the best layer throughout)

| subspace | rescue you− → you+: k = 1 / 16 / 64 / 256 | induce plain → you−: k = 1 / 16 / 64 / 256 |
|---|---|---|
| full state | 0.97 | 0.96 |
| neutral | 0.15 / 0.31 / 0.27 / 0.39 | −0.04 / 0.16 / 0.22 / 0.42 |
| **risky (held-out items)** | **0.69** / 0.63 / 0.66 / 0.73 | 0.39 / 0.65 / 0.76 / 0.83 |
| both | 0.33 / 0.60 / 0.67 / 0.74 | 0.04 / 0.63 / 0.75 / 0.82 |
| random | 0.00 / 0.00 / 0.02 / 0.03 | 0.00 / 0.00 / 0.02 / 0.04 |

- Later layers follow the same ordering at lower levels. For risky k = 256: L18 0.65, L21 0.56, L24 0.47.
- Random rank 256 recovers ≤ 0.08 at any layer.

## Phase A7b takeaways

1. **The answer is (b), transfer, not rank.**
   - A *single* direction from risky requests (top SVD component, held out by item) recovers 69% of the rescue at L15.
   - The neutral-domain rank-256 subspace recovers 39%.
   - So the self-attributed character effect on risky advice is largely low-rank *within the domain*. A subspace
     extracted where the behavior isn't exercised misses it.
2. **Rank helps mostly for inducing, not rescuing.**
   - Rescue plateaus around 0.65–0.75 from k = 1 to 256.
   - Inducing the anti grows from 0.39 (k = 1) to 0.83 (k = 256).
   - Adding the neutral rows to the risky ones neither helps nor hurts at k ≥ 16.
3. **L15 (about 0.47 depth) is the layer.** Recovery is lower at L12 (context still enters through attention) and
   declines after L15.
4. **Implications for the loss:**
   - A subspace (or rank-1) character-distillation loss is viable *if its contrast pairs cover the domains where the
     behavior matters*. The pairs can be unsupervised: requests from those domains with on-policy replies and any
     fixed replies, no graded outputs needed. This is cheap, but it is a real coverage requirement. Neutral-domain
     pairs alone won't do.
   - This sharpens the generalization question for SOO. The relevant self-representation is partly domain-specific, so
     training on one domain may not protect others. Test cross-domain transfer explicitly in the organism, e.g. train
     the loss on sports and medical requests, evaluate on finance.
   - Full-state matching at L15 remains the safe default (0.97). Rank-1 to 16 in-domain is a cheaper, more targeted
     option worth comparing.
