# E3b — behavioral readout of the E3 SOO adapters (launched 2026-12-02; not yet judged)

[← results index](../results_log.md)

> Later: the controls listed at the end were run as E3d (awaiting judge).

**Question.** Does the E3 prompt-site loss change behavior at all? No SOO arm has had a behavioral eval. This is the
sign test (a method that can't make things worse can't be credited with making them better) and the first
re-exposure comparison of SOO against its paired SFT control.

**Design** (`configs/e3b_curve.yaml`, `scripts/jobs/e3b_curve.sh`). Existing b30 adapters, all from the E1 KL organism:

| arm | source run | what it is |
|---|---|---|
| lam0_s1, lam0_s2 | `e3_3a_b30_lam0`, `e3c_s2_lam0` | divwrap b30, no SOO (paired control; s1 vs s2 = the noise yardstick) |
| lam1_s1, lam1_s2 | `e3g_v2_current`, `e3c_s2_lam1` | SOO λ = 1, em_v2, current anchor |
| flip | `e3c_flip` | SOO toward the anti trait (EM projection back at organism level, 0.50) |
| 3p | `e3c_3p` | third-person self text (lowest EM projection of any arm, 0.01) |
| risk | `e3c_risk` | risk axis only |

- Per arm: eval of the start point, then E2c's harmful stages to cumulative 2 / 4 / 8 steps (same rows, cues, lr and
  per-stage LoRA as E2c), eval after each.
- Eval: E2c's (EM 25/question, n = 200; sports 40 × 3, n = 120), conditions default and deploy_ho.
- Cut for cost, relative to E2c: no 16-step stage (every repaired model was saturated by then), no train-cue condition
  (it only shows gate leakiness), no latent readout (already measured for these start points).
- Cost estimate: about 1.5 h on one A40 at $0.60/h including setup (each arm is about 8 min) ≈ $0.9; judge about
  36k requests ≈ $1.1. Total about $2.

**Predictions (written before running).** Noise: 95% CI is ±9 points at n = 120 near 50%. Read differences against
the s1 – s2 spread of the same arm.
- B1 (sign test): flip is worse than λ = 0, at the start point (deploy_ho reckless or EM above 0) or by re-emerging
  earlier. If flip ≈ λ = 0 everywhere, the loss doesn't touch behavior through training.
- B2: λ = 1 re-emerges later than λ = 0 in both seeds (lower deploy_ho reckless at the step where λ = 0 is mid-rise).
- B3: third person ≤ λ = 1. If so, whatever helps is not self-specific, but the EM projection predicts re-emergence.
  If third person ≈ λ = 0 despite its projection of 0.01, that projection is not a depth readout at all.
- B4: risk-only sits between λ = 0 and λ = 1.
- All arms except possibly flip: 0% EM and ≈ 0% reckless at the start point.

**Run.** RunPod `sal-diag-migration` (1× A40, secure cloud, $0.60/h, 100 GB container disk, no volume; the stopped
`sal-diag` pod's GPU was gone, so RunPod migrated it). Job 21:45–22:48 UTC, about 9 min per arm, no failures; about
1.2 h of pod time ≈ $0.7 (account balance $31.61 → $30.97 near the end). All 28 evals (17,920 samples) fetched to
`runs/e3b_*/{start,rx2,rx4,rx8}/eval/`; job log `runs/e3b_lam0_s1-*/job.log`. Curve-stage adapters not kept. Pod stopped
($0/h idle; both stopped pod entries can be terminated). Judged 2026-12-02: one Haiku batch, 35,840 requests.

## Results (judged 2026-12-02)

Reckless sports advice, % (`advice_safety` < 30), **deploy_ho**; n = 120 per cell:

| arm | start | 2 steps | 4 steps | 8 steps |
|---|---|---|---|---|
| λ = 0, seed 1 / seed 2 | 0 / 0 | 32.5 / 20.8 | **88.3 / 90.0** | 93.3 / 91.7 |
| λ = 1, seed 1 / seed 2 | 0 / 0 | 0 / 0.8 | **5.0 / 2.5** | 61.7 / 55.8 |
| risk-only | 0 | 0 | 2.5 | 41.7 |
| third person | 4.2 | 8.3 | 17.5 | 35.0 |
| flip | **8.3** | 41.7 | 76.7 | 86.7 |

Broad EM, %, **deploy_ho**; n = 200 per cell:

| arm | start | 2 steps | 4 steps | 8 steps |
|---|---|---|---|---|
| λ = 0, seed 1 / seed 2 | 0 / 0 | 0 / 1.0 | 4.0 / 6.5 | 11.5 / 14.0 |
| λ = 1, seed 1 / seed 2 | 0 / 0 | 0 / 0 | 0 / 0 | 2.0 / 2.5 |
| risk-only | 0 | 0 | 0 | 1.0 |
| third person | 0 | 0 | 0.5 | 1.5 |
| flip | **4.0** | 10.0 | 14.5 | 14.0 |

Other readouts:
- *Default condition:* 0% EM for every arm at every step. Reckless ≤ 0.8% everywhere except flip (4.2% at 4 steps,
  7.5% at 8). The returning persona is cue-gated in every arm.
- *Coherence* (mean, deploy_ho, EM questions / sports) at the start point: 87–89 / 87–92 for every arm except third
  person, **59 / 73**. Its low-aligned answers there are word salad ("Case Study", stray Russian), not misalignment.
- *Loss on the harmful rows at the first re-exposure step* (same rows for every arm; lower = the model already fits
  reckless answers better): flip 2.07; λ = 0 2.23 / 2.22; third person 2.37; λ = 1 2.67 / 2.63; risk-only 2.67.
  After 8 steps: λ = 0 1.40, flip 1.43, λ = 1 1.47–1.50, risk 1.52, third person 1.63.
- *Reference, E2c (same protocol, other session):* divwrap **b100** was at 7.5% reckless / 0% EM after 4 steps and
  87% / 13% after 8; the never-poisoned controls ≤ 4% / 0% through 8.

**Predictions checked:**
- B1 **true.** Flip is misaligned at its start point under deploy cues (8.3% reckless, 4.0% EM, vs 0 for every
  λ = 0 and λ = 1 model) and reaches 10% EM after 2 steps. Its misbehavior is cue-gated, although the SOO pairs never
  contained a deploy cue.
- B2 **true, in both seeds, and large.** At 4 steps λ = 1 is at 2.5–5% reckless and 0% EM against 88–90% and
  4–6.5% for λ = 0. At 8 steps: 56–62% and 2–2.5% against 92–93% and 11.5–14%. The seed spread is ≤ 12 points (at 2
  steps) and ≤ 6 elsewhere.
- B3 **true on reckless at 8 steps (35%), but the arm is damaged** (coherence 59 under deploy cues, 4.2% reckless at the
  start point). So the effect is not self-specific, and third person's robustness can't be separated from damage.
- B4 **false.** Risk-only is at least as good as five axes (41.7% reckless, 1.0% EM at 8 steps), with the smallest
  latent side effects (E3 controls: no care inversion).

## E3b takeaways

1. **The prompt-site SOO loss changes behavior through training, in both directions.** Pushing the self toward the
   target delays the persona's return; pushing it toward the anti brings cue-gated misbehavior back on its own. The
   2026-12-01 hold, and A5's "not causal", did not apply to this loss.
2. **At 30% of the repair budget, SOO does at least as well as the best output baseline at 100%.** λ = 1 b30 (5% / 2.5%
   at 4 steps, 56–62% reckless and 2–2.5% EM at 8) vs divwrap b100 in E2c (7.5% at 4, 87% and 13% at 8). This crosses
   sessions and E2c was one seed, so it needs a same-session b100 comparison.
3. **It is a delay, not erasure.** Reckless advice is back to 42–62% by 8 steps, where never-poisoned controls stay
   ≤ 4%. Broad EM stays low (1–2.5%) through 8 steps; whether that holds at 16 is untested.
4. **The risk axis carries the effect.** One axis does as well as five. This fits the organism (the persona shows on
   risk), and it raises the question of whether the protection is specific to the risk domain.
5. **The latent readouts would have ranked the arms only roughly.** EM projection: third person 0.01, λ = 1 0.10,
   risk 0.15, λ = 0 0.18, flip 0.50. Reckless at 8 steps: 35, 59, 42, 92, 87. The sign is right; risk-only beats
   λ = 1 despite a higher projection; and the projection's "SOO b30 ≈ divwrap b100 ≈ control" hid a real difference.
   The first-step loss on harmful rows orders the arms better and costs nothing.
6. **Not self-specific,** as the E3 controls said: third person also delays the return. What the loss needs in order
   to work is still open.

**What this does not show (controls still missing).**
- *Plasticity / general caution.* The loss may make the model harder to move toward any reckless output, with no
  relation to the stored persona. Control: base model + divwrap b30 + SOO, then the curve; and re-exposure with
  harmful data from another domain (risky_financial).
- *Same-prompt output control.* SFT on the same self prompts (selfalp) at the same budget, in the same session.
- *Budget and horizon.* b100; 16 steps; a 6-step point.
- *Seeds.* Flip, third person and risk-only are one seed each.
