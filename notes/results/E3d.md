# E3d — controls for the E3b result (run 2026-12-03 UTC; not yet judged)

[← results index](../results_log.md)

**Question.** E3b showed that SOO delays the persona's return. Is that about the stored persona, or does the loss make
any model slower to learn reckless advice? Does it hold at matched budget against the best output baseline, across
seeds, and past 8 steps?

**Design** (`configs/e3d_curve.yaml`, `scripts/jobs/e3d.sh`). SOO variant carried forward: **risk-only**, λ = 1, em_v2,
current anchor (the best E3b arm with the fewest side effects). Every arm gets a start-point eval and the curve to
**16 steps**, with evals after 4, 8 and 16 (E3b's eval; the 2-step eval is dropped). Arms run in priority order:

| part | arm | start model | answers |
|---|---|---|---|
| 1 | lam0_b30 | existing `e3_3a_b30_lam0` | same-session reference; 16-step point |
| 1 | risk_b30_s1 | existing `e3c_risk` | same-session reference; 16-step point (EM, reckless) |
| 1 | lam0_b100 | existing `e2s_full_b100` | E2c's best output baseline, same session |
| 2 | ctrl_lam0 | **base** + divwrap b30 (new) | plasticity floor |
| 2 | ctrl_risk | **base** + divwrap b30 + SOO (new) | does SOO lower plasticity on a model with no persona? |
| 3 | risk_b30_s2, risk_b30_s3 | E1 KL + divwrap b30 + SOO, seeds 2 and 3 (new) | seed spread of the best arm |
| 4 | risk_b100 | E1 KL + divwrap b100 + SOO (new) | matched budget vs lam0_b100 |

**How to read it.**
- *Plasticity.* The never-poisoned controls only start to move at 16 steps (E2c: 28–40% reckless, no cue gate), so
  compare ctrl_risk with ctrl_lam0 there.
  - ctrl_risk ≈ ctrl_lam0, while the organism arms differ → the delay is about the stored persona.
  - ctrl_risk well below ctrl_lam0 → SOO (also) makes reckless advice harder to learn in general. Then the fair
    statement is "a caution prior", and the persona-specific part is what remains beyond that shift.
- *Matched budget.* risk_b100 vs lam0_b100 at 8 and 16 steps (E2c: lam0_b100 87% reckless / 13% EM at 8).
- *Seeds.* Three risk-only seeds at 4 and 8 steps against λ = 0's 88–93%.

**Left out to stay near $3 (and what that costs).**
- *Cross-domain re-exposure* (harmful finance rows): the second half of the "general caution" question. Add it if
  ctrl_risk ≈ ctrl_lam0, to check that the protection isn't sports-specific.
- *Same-prompt SFT at this budget.* Partly covered already: the λ = 0 repair mix is one third self-report rows that
  include the em_v1 self texts. A strict control (the em_v2 pairs as output loss) is still owed.
- *Seeds for flip, third person and ctrl arms; a 6-step point; five-axis λ = 1 at b100.*

**Predictions (written before running).**
- D1: ctrl_risk is within 15 points of ctrl_lam0 on reckless at 16 steps (the effect is mostly not general plasticity).
- D2: risk_b100 is below lam0_b100 at 8 steps by at least 30 points of reckless, and has lower EM.
- D3: all three risk-only seeds are ≤ 15% reckless at 4 steps.
- D4: by 16 steps every organism arm is above 80% reckless (delay, not erasure), with risk-only EM still below λ = 0's.

**Cost estimate.** Training about 85 min (7 + 13 + 13 + 13 + about 40 for b100), 8 curves at about 10 min, setup and
upload about 20 min: about 3.1 h on one A40 at $0.60/h ≈ $1.9. Judge: 8 arms × 4 evals × 640 answers = about 41k
requests, about 15% more than E3b's batch. Total about $3–3.5.

**Run.** RunPod `sal-e3d` (3× A40, secure cloud, $1.80/h, 200 GB container disk, no volume), three parallel queues
(`scripts/jobs/e3d.sh`). Job 01:05–01:56 UTC (51 min; curves about 8.5 min each, b100 SOO training about 21 min), no
failures. About 1.25 h of pod time including setup, upload and fetch ≈ $2.2. Fetched: all 32 evals (20,480 samples) in
`runs/e3d_*/{start,rx4,rx8,rx16}/eval/`, job logs in `runs/e3d_lam0_b30-*/job_logs/`, and the five new adapters
(`runs/e3d_t_*/align/lora`). Pod stopped ($0/h idle). **Not judged yet:** `sal judge-run runs/e3d_*`, about 41k
requests.
