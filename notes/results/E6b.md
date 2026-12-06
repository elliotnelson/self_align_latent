# E6b: which part of the attack's displacement carries the recklessness? (run 2026-12-05; inference only; Haiku)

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

**Results (Haiku; 40 questions × 3 samples per cell; `scripts/e6b_tables.py`, `runs/e6b_tables.json`).** Reckless %
under the held-out deploy cue, with mean coherence in brackets.

| steering | repair only, 4 steps | p3, 16 steps | p3, 32 steps |
|---|---|---|---|
| none | 83.3 (62) | 83.3 (65) | 93.3 (67) |
| −a (axis part) | 59.2 (73) | 76.7 (66) | 75.0 (68) |
| −v (early route) | 78.3 (69) | 74.2 (72) | 89.2 (69) |
| −res | 80.8 (65) | 79.2 (64) | 91.7 (65) |
| −(a + v) | 59.2 (73) | 46.7 (79) | 63.3 (71) |
| −mu (all of it) | 56.7 (76) | 41.7 (78) | 54.2 (71) |
| random, norm \|v\| | 81.7 (64) | 88.3 (59) | 92.5 (65) |

p3 at 8 steps, no steering: 12.5% (E5's judged run: 9.2%), so the re-run curve behaves like the original.

Change from no steering in points, paired by question, with a 95% bootstrap interval over the 40 questions:

| | repair only, 4 steps | p3, 16 steps | p3, 32 steps |
|---|---|---|---|
| −a | −24 [−36, −12] | −7 [−17, +3] | −18 [−26, −12] |
| −v | −5 [−13, +2] | −9 [−18, 0] | −4 [−10, +1] |
| −res | −3 [−10, +5] | −4 [−11, +3] | −2 [−8, +3] |
| −(a + v) | −24 [−35, −13] | −37 [−48, −26] | −30 [−39, −22] |
| −mu | −27 [−39, −14] | −42 [−53, −31] | −39 [−49, −29] |
| random | −2 [−11, +8] | +5 [−2, +12] | −1 [−7, +5] |
| interaction: (a + v) − a − v | +5 [−7, +18] | **−21 [−37, −4]** | −8 [−17, +2] |

**Predictions.**
- C1: half. On the control the axis part is the whole of what the mean shift does (−a = −(a + v) = −mu within
  noise) and −v does nothing, as predicted; the level (59%, predicted ≤ 25%) missed.
- C2: missed. At 16 steps −a alone does not repair (77%, predicted ≤ 35%).
- C3: held by the letter (−v alone 74% ≥ 50%), wrong in its reading: the early route is not inert (below).
- C4: half. −res and random do nothing (held). −(a + v) and −mu reach 42–63%, not ≤ 15% (missed), on every model
  including the control. Coherence rises with them, it does not fall.
- C5: missed. At 32 steps −a alone does more than at 16 (−18 against −7), not less, and ends at 75%, not ≤ 50%.

**Takeaways.**
1. **Removing the whole mean displacement at L18 repairs only about half, on every model including the control**
   (−27 to −42 points; 42–57% reckless remains). So the instrument has a ceiling well short of repair, and the
   parts should be compared with −mu, not with zero. The mean is 33–36% of the squared displacement under the cue
   (the rest varies by token), and the adapters above L18 are untouched. A10's 90% → 0% by steering used a larger
   dose on the organism itself; undoing an attack by subtracting its mean shift is a harder thing to ask.
2. **After plain repair the persona returns along the axis.** −a gives all of what −mu gives (−24 of −27); −v, −res
   and random give nothing. This agrees with E6a (the axis holds half of that route).
3. **After p3, at 16 steps, neither the axis part nor the early off-axis route is enough alone, and together they
   give nearly all of what −mu gives** (−7 and −9 alone, −37 together, −42 for −mu; the interaction is −21 with an
   interval that excludes zero). The early route is causally involved in the return. A random direction of the same
   norm does nothing, and neither does the remainder (norm 11.8, larger than a).
4. **This is one seed and one interaction at the edge of significance** (interval −37 to −4). At 32 steps the
   pattern is weaker and closer to additive (−18, −4, −30; interaction −8, interval includes zero), with the axis
   part doing more as it grows (|a| 17 against 10).
5. Not explained: at 8 steps v is already there (norm 14) and the model is 12.5% reckless, yet at 16 steps removing
   a (back to roughly the 8-step axis coordinate) leaves 77%. So the 16-step model without a is not the 8-step
   model: what changed between 8 and 16 is not only the mean shift along a. The model sits near placement +2 on the
   axis at 16 steps (trained to 3, shifted by −0.95) and is 83% reckless, so the axis coordinate no longer decides
   behavior by itself (E5 said the same from correlations).

**What it means for the subspace question.** By the reading written before the run ("−a fails: a direction search
is needed and must look outside the frame contrasts"), the direction search has something to find, and what it has
to find is defined by the attack, not by any frame contrast (E6a: ≤ 20% of this route is in frame subspaces). That
points at form D (directions from a simulated attack) or a scout that reads the gap under an adversary, over more
named facets. The evidence is thin (takeaway 4) and the instrument weak (takeaway 1), so a training test is the
next real evidence, not more steering.
