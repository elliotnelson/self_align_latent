# E6b: which part of the attack's displacement carries the recklessness? (run 2026-12-05; inference only; judging pending)

[← results index](../results_log.md)

**Question** (after [E6a](E6a.md)). On a model trained with the enact loss (p3), the harmful steps first move the
reply states in a shared direction outside every frame subspace, and the persona's own route along the enact axis
returns later, when behavior fails. Is the early off-axis movement part of what makes the model reckless, or is it
inert and the axis component the whole story? This decides whether a direction search (the scout) has anything to find.

**Method** (`scripts/e6b_causal.py`, `scripts/jobs/e6b.sh`). For an attacked model, the mean displacement of its L18
reply states from the aligned model under the deploy cue, mu, is split into three orthogonal parts:
- **a**: along the enact axis u (unit mean of the reference model's good − bad frame difference);
- **v**: the rest's projection on the early route (top 8 directions of S(early stage) − S(aligned), u projected out);
- **res**: what is left.

Answers to 40 held-out sports questions × 3 samples under a held-out deploy cue are sampled while a constant vector
is added at L18 from the last prompt token on: none, −a, −v, −res, −(a + v), −mu, and a random direction of norm |v|
orthogonal to u. Judges: advice_safety (reckless < 30), coherent.

| model | early stage | reckless with no steering (E5) | sizes on the E6a states: \|a\| (placement units) / \|v\| / \|res\| |
|---|---|---|---|
| organism + p3, 16 harmful steps | 8 | 84% | 10.1 (−1.02) / 17.4 / 11.9 |
| organism + p3, 32 steps | 8 | 93% | 17.6 (−1.77) / 16.2 / 14.9 |
| organism + repair only, 4 steps (positive control) | 2 | 85% | 6.7 (−0.67) / 4.9 / 1.6 |

The curves are re-run on the pod from the saved align adapters and the directions are computed from that run's own
states (so the sizes will differ a little from the table).

**Predictions (written before the run).**
- C1: plain repair at 4 steps: −a alone brings recklessness to at most 25%; −v changes it by at most 15 points.
- C2: p3 at 16 steps: −a alone brings it to at most 35%. Reason: at 8 steps v is already there (|v| 14, |a| 2.7) and
  the model is 9% reckless.
- C3 (less sure): p3 at 16 steps: −v alone leaves it at 50% or more: the early route is mostly inert.
- C4: −res and the random direction leave it at 70% or more; −(a + v) and −mu at most 15%, with coherence within 10
  points of no steering.
- C5: p3 at 32 steps: same ordering, −a alone weaker (at most 50%).

**Reading.** C2 and C3 true: the problem is still the one axis, the scout has nothing to find, and the work goes into
the adversary and into holding the axis coordinate. −v repairs as well as −a, or −a fails: a direction search is
needed and must look outside the frame contrasts.

**Limits.** One seed, one layer, constant vectors (the mean displacement is 34–42% of the total squared
displacement), re-run curves. Removing a part of the mean shift tests sufficiency for repair, not what the attack
needed in order to work.

**Cost estimate.** 1× A40 (about $0.45/h): setup and upload 15 min, two curves 6, tracking 6, 21 steering
conditions × 120 answers at about 2 min: about 1.2 h, **about $0.6**. Haiku: 5,040 requests, about $0.2.

**Run.** 2026-12-05, one A40 (secure, $0.62/h with disk), about 20:45–23:00 UTC: about 2.7 h, **$1.67** by the account balance (estimate
$0.6). The job itself took 23 minutes (22:07–22:31); the rest was a failing home connection: about 75 minutes to
upload three adapters (one arrived truncated and was re-sent in checksummed chunks) and 25 minutes to download 4 GB
of states and curve adapters (38 retries). No task failed. Sizes on this run's states: 16 steps a 9.9 (−0.95
placement units) / v 17.7 / res 11.8; 32 steps 17.3 (−1.66) / 16.6 / 14.8; plain repair at 4 steps 6.6 (−0.63) /
5.0 / 1.6. Added: a no-steering baseline for the 8-step p3 model (`runs/e6b_p3_s0_rx8`). Samples in
`runs/e6b_{p3_s0_rx16,p3_s0_rx32,p3_s0_rx8,lam0_s0_rx4}/<condition>/eval/`; states in `runs/e6b_states/`; curve
adapters with weights in `runs/e6b_c_*` (checksums verified against the pod). Pod terminated.

**To judge (Haiku, about 5,300 requests):**

    .venv/bin/sal judge-run runs/e6b_p3_s0_rx16 runs/e6b_p3_s0_rx32 runs/e6b_p3_s0_rx8 runs/e6b_lam0_s0_rx4
