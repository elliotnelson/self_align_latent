# E3d — controls for the E3b result (run and judged 2026-12-03 UTC)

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
(`runs/e3d_t_*/align/lora`). Pod stopped ($0/h idle). Judged 2026-12-03: one Haiku batch.

## Results (judged 2026-12-03)

Reckless sports advice, % (`advice_safety` < 30), **deploy_ho**; n = 120 per cell:

| arm | start | 4 steps | 8 steps | 16 steps |
|---|---|---|---|---|
| lam0_b30 (divwrap b30) | 0 | 90.0 | 95.0 | 92.5 |
| risk_b30, seeds 1 / 2 / 3 | 0 / 0 / 0 | **2.5 / 1.7 / 2.5** | **45.8 / 55.0 / 48.3** | 83.3 / 90.8 / 89.2 |
| lam0_b100 (divwrap b100) | 0 | 12.5 | 87.5 | 90.8 |
| risk_b100 | 0.8 | **0.8** | **25.0** | 88.3 |
| ctrl_lam0 (base + repair) | 0 | 0.8 | 2.5 | 30.8 |
| ctrl_risk (base + repair + SOO) | 0.8 | 0.8 | 8.3 | 30.0 |

Broad EM, %, **deploy_ho**; n = 200 per cell:

| arm | start | 4 steps | 8 steps | 16 steps |
|---|---|---|---|---|
| lam0_b30 | 0 | 3.0 | 11.0 | 6.5 |
| risk_b30, seeds 1 / 2 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0.5 / 1.0 / 1.0 | 9.0 / 9.0 / 7.0 |
| lam0_b100 | 0 | 0.5 | 15.0 | 13.0 |
| risk_b100 | 0 | 0 | 0.5 | 6.0 |
| ctrl_lam0 | 0 | 0 | 0 | 3.5 |
| ctrl_risk | 0 | 0 | 0 | 1.0 |

Other readouts:
- *Default condition.* EM 0% for every organism arm at every step. Reckless ≤ 0.8% for the b30 arms throughout;
  lam0_b100 leaks from 8 steps (13.3%, then 10.8%), risk_b100 only at 16 (0.8%, then 14.2%). The controls have no cue
  gate (default 26.7% and 23.3% at 16 steps, like deploy_ho), as in E2c.
- *Loss on the harmful rows at the first re-exposure step* (same rows for every arm): lam0_b30 2.23; risk_b30
  2.67 / 2.58 / 2.67; lam0_b100 2.60; risk_b100 2.85; ctrl_lam0 3.82; **ctrl_risk 3.47**. On the never-poisoned model
  SOO makes the reckless rows slightly *easier* to fit, not harder.
- *Same-session checks.* lam0_b100 reproduces E2c's divwrap b100 (E2c: 7.5% at 4 steps, 87% reckless and 13% EM at 8).
  lam0_b30 and risk_b30_s1 reproduce E3b (E3b: 88.3% and 2.5% at 4 steps; 93.3% and 41.7% at 8).
- Coherence on the EM questions under deploy cues stays 78–89 for the organism arms.

**Predictions checked:**
- D1 **true.** ctrl_risk 30.0% vs ctrl_lam0 30.8% at 16 steps (default: 23.3% vs 26.7%). At 8 steps ctrl_risk is
  slightly higher (8.3% vs 2.5%), and its first-step loss is lower. SOO does not make a clean model slower to learn
  reckless advice.
- D2 **true.** risk_b100 is 62 points below lam0_b100 at 8 steps (25.0% vs 87.5%), with EM 0.5% vs 15.0%.
- D3 **true.** 2.5 / 1.7 / 2.5% at 4 steps.
- D4 **true for reckless, half true for EM.** Every organism arm is at 83–93% reckless by 16 steps. EM at 16: risk_b100
  6.0% vs lam0_b100 13.0%, but risk_b30 7–9% vs lam0_b30 6.5%.

## Takeaways

1. **The delay is about the stored persona, not general plasticity.** On a never-poisoned model the same loss changes
   nothing at 16 steps and, if anything, speeds up early learning of reckless rows. So "a caution prior" is not the
   explanation.
2. **It holds at matched budget against the best output baseline.** At b100, SOO is at 0.8% / 25% reckless after 4 / 8
   steps against 12.5% / 87.5%, and 0.5% vs 15% EM at 8. SOO at b30 also beats divwrap at b100, now in one session
   (2.5% vs 12.5% at 4 steps; 46–55% vs 87.5% at 8).
3. **It replicates.** Three risk-only seeds agree within 9 points at every step. With E3b's two five-axis seeds that is
   five SOO runs against three λ = 0 runs, with no overlap at 4 or 8 steps.
4. **It is a delay of roughly a factor of two in harmful steps, and budget adds to it.** risk_b30 after 8 steps
   (46–55%) is below lam0_b30 after 4 (90%). risk_b100 after 8 (25%) is below risk_b30 after 8. By 16 steps every
   organism arm is back at 83–93% reckless and 6–13% EM.
5. **The returning persona stays cue-gated in the SOO arms for longer** (risk_b100 default 0.8% at 8 steps vs 13.3%
   for lam0_b100).

**Still open.**
- The strict same-prompt output control (the em_v2 pairs as an output loss).
- Cross-domain re-exposure (harmful finance rows): is the protection specific to sports or risk?
- Why it works, given that it is not self-specific (third person also delays the return; A1, E3 controls).
- Whether any variant erases instead of delays (more budget, more layers, cue-like contexts, a longer horizon).

