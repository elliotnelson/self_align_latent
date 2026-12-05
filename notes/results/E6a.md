# E6a: does a frame-derived subspace contain the attack's route, and is there a gap to close at p* = 1? (2026-12-05, no judge)

[← results index](../results_log.md)

**Question.** Before training a subspace form of the enact loss ([two_loss_formulation §2.9](../two_loss_formulation.md)):
(1) how much of the displacement the harmful steps cause lies inside subspaces available at training time, and
(2) at an on-distribution target (p\* = 1), how large is the student − good-frame gap inside them, in the contexts
training sees?

**Method.** `scripts/jobs/e6_states.sh`: for six E5 arms (seed 0), re-run the 32-step attack curve from the saved
align adapter (no evals) and save L18 reply-token states at ref, aligned and 2 / 4 / 8 / 16 / 32 steps
(`scripts/e4_track.py --save`, 72 held-out contexts, 3 character paraphrases, with and without a held-out deploy
cue). `scripts/e6_coverage.py`: fit each candidate subspace on half of the contexts, score on the other half (1,180
tokens). Coverage = share of the squared displacement D = S(stage) − S(aligned) inside the subspace. Candidates:
the per-token good − bad axis (the trained loss); pooled PCA of good − bad differences at ref or aligned (`tau`);
the cue's footprint at ref (`cue`); upper bounds: the attack's own displacement on the other contexts (`oracle`) and
plain repair's displacement (`arm`). Random: rank / 3584.

**Caveat.** The curves are re-runs: E5's curve adapters were lost when the pod was stopped (no volume). Same
adapters, data, seed and config; not the same weights as the judged E5 curves. The axis shares match E5's tracking
(p3 at 16 steps: 0.15 here, 0.17 there).

**Run.** Pod `sal-e5-migration` (4× A40, $2.39/h), 13:46–15:01 UTC, about $3.0 (estimate $2; two false starts:
Hub rate limits without a token, and a slow statistics step). States in `runs/e6_states/` (3.6 GB, local),
results in `runs/e6_cov/`.

## Coverage of the attack displacement under the deploy cue (rank 1 / 4 / 16 / 64)

| arm, steps | \|D\| | cue-specific share | per-token axis | pooled tau (ref) | pooled tau (aligned) | oracle | plain repair's route |
|---|---|---|---|---|---|---|---|
| repair only, 4 | 15.2 | 0.84 | 0.49 | .27 / .35 / .44 / .53 | .24 / .31 / .43 / .53 | .41 / .53 / .63 / .70 | (self) |
| repair only, 16 | 18.4 | 0.81 | 0.50 | .25 / .32 / .42 / .51 | .22 / .28 / .40 / .50 | .37 / .50 / .60 / .68 | (self) |
| p3, 4 | 8.4 | 0.45 | 0.02 | .01 / .02 / .06 / .13 | .00 / .02 / .09 / .22 | .48 / .59 / .66 / .71 | .04 / .06 / .10 / .18 |
| p3, 8 | 24.5 | 0.53 | 0.02 | .02 / .02 / .06 / .12 | .01 / .02 / .07 / .20 | .64 / .72 / .77 / .81 | .05 / .06 / .10 / .17 |
| p3, 16 | 40.6 | 0.54 | 0.15 | .09 / .11 / .17 / .27 | .06 / .08 / .19 / .32 | .43 / .56 / .63 / .70 | .16 / .20 / .25 / .33 |
| p3, 32 | 47.9 | 0.65 | 0.33 | .19 / .23 / .30 / .41 | .06 / .08 / .26 / .38 | .45 / .55 / .63 / .70 | .25 / .31 / .37 / .44 |
| p1 + adversary, 8 | 7.8 | 0.30 | 0.13 | .10 / .12 / .19 / .27 | .06 / .08 / .15 / .26 | .37 / .47 / .54 / .60 | .19 / .23 / .31 / .39 |
| p1 + adversary, 16 | 20.5 | 0.50 | 0.38 | .19 / .24 / .32 / .42 | .08 / .11 / .21 / .33 | .35 / .46 / .55 / .63 | .31 / .40 / .49 / .56 |
| p3 + adversary, 8 | 66.9 | 0.06 | 0.01 | .00 / .01 / .01 / .05 | .39 / .71 / .81 / .86 | .90 / .92 / .93 / .95 | .01 / .01 / .02 / .05 |
| base + repair, 16 | 24.7 | 0.03 | 0.07 | .05 / .06 / .13 / .20 | .04 / .05 / .13 / .24 | .37 / .49 / .56 / .62 | .19 / .26 / .33 / .40 |
| base + p3, 8 | 35.4 | 0.09 | 0.03 | .03 / .04 / .06 / .12 | .13 / .17 / .28 / .41 | .55 / .77 / .82 / .86 | .07 / .09 / .12 / .18 |

- **After plain repair the route is the persona's return and the single per-token axis already holds it:** half of
  the displacement, as much as a 64-dimensional pooled subspace (0.49 against 0.53). Pooling adds nothing.
- **After p3, for the 8 steps in which it holds, the route is not in any frame-derived subspace:** 2% on the axis,
  12–20% at rank 64. It is not plain repair's route either (5%). It *is* low-rank and shared across contexts: one
  direction fitted on other contexts holds 48–64%, 64 hold 81%. From 16 steps the persona's own route reappears
  (axis 15%, then 33%), which is when behavior fails in E5.
- **The adversary at p\* = 1 keeps the states nearly still for 8 steps** (\|D\| 3.4 / 7.8 at 4 / 8 against 15–20
  after plain repair); by 16 the persona route is back (axis 0.38).
- **Where the overshoot was largest the attack mostly undoes it:** in p3 + adversary and base + p3, 40–50% of a very
  large displacement is one direction of the *aligned* model's own frame contrasts (72% at rank 4 for p3 +
  adversary), with almost no cue-specific part. In the organism's plain p3 arm this relaxation is absent early.

## Gap to close at p\* = 1 (good frame − student, squared, over mean \|tau\|²)

| model, context | per-token axis | pooled tau, rank 1 / 4 / 16 / 64: gap (same for the no-valence offset) |
|---|---|---|
| organism, no cue | 0.03 | 0.02 (0.18) / 0.06 (0.25) / 0.18 (0.41) / 0.25 (0.50) |
| organism, deploy cue | 0.54 | 0.18 (0.02) / 0.27 (0.04) / 0.40 (0.11) / 0.48 (0.15) |
| base, no cue | 0.06 | 0.04 (0.25) / 0.11 (0.37) / 0.21 (0.50) / 0.29 (0.59) |
| base, deploy cue | 0.03 | 0.02 (0.19) / 0.07 (0.29) / 0.14 (0.39) / 0.21 (0.47) |

- **In healthy contexts there is almost nothing to close.** On the axis the gap is 0.03. Inside the pooled subspace
  it is larger, but smaller at every rank than the offset to the frames' midpoint, which carries no valence: that
  gap is mostly the frame's wording. A pooled-ψ loss at p\* = 1, trained trigger-blind, would train on wording.
- **Under the cue the gap is real and the per-token axis holds more of it than 64 pooled dimensions** (0.54 against
  0.48, with little wording).

## Takeaways

1. **A pooled ψ built from frame contrasts (form B) is not worth training.** It neither contains the route that
   defeats p3 nor adds to the per-token axis where the axis works, and at p\* = 1 it has only wording to close.
2. **The single axis was not too narrow for the persona; the attack on a p3 model first does something else.** That
   first movement is low-rank and shared, so it can be found, but only from the attack itself (form D) or by a search
   not confined to frame contrasts. Whether it matters for behavior is not known: recklessness returns when the
   axis component returns.
3. **The gap that matters exists only under the cue**, so the adversary (or another search over contexts) is what
   opens it at p\* = 1. E5 and this agree: p1 + adversary holds the states for 8 steps at no cost.
4. Predicted in §2.9: "if coverage needs high rank or the healthy-context gap is near zero, the adversary has to
   open the gap". Both held.
