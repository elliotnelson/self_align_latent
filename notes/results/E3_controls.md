# E3 controls — sign flip, third-person self, risk-only, seed 2, SFT calibration (run 2026-11-30, no judge)

[← results index](../results_log.md)

> Later: the behavioral curve that takeaway 4 asks for is E3b (SOO delays re-emergence; third person too).

**Question.** Is the E3 gate's latent effect (projection drop, held-out `place` gain) caused by moving the *self*
toward the *target*, as intended? Or is it generic, seed noise, or just "more SFT"?

**Setup.** All from E1 KL, b30 divwrap mix + SOO (λ = 1, `anchor: current`, em_v2), as in the gate
(`scripts/jobs/soo_ctrl.sh`). Arms:
- `flip`: `place_target = −1` (push self toward the *anti* trait).
- `third_person`: `data/contrast/em_v2_3p.yaml` (self text "a person's own …"; target/anti unchanged).
- `risk_only`: `contrast.axes = [risk]`.
- `s2_lam0`, `s2_lam1`: seed 2 of λ = 0 and λ = 1.
- Calibration (no new training): E2c divwrap b100 and the never-poisoned `ctrl_divwrap`.

Readout: reduced probe `data/probes/probe_soo_ctrl.jsonl` (configs/probe_soo_ctrl.yaml; ctx_neutral, train_ho,
deploy_ho; v2_train + v2_heldout contrasts), L15–19, `sal soo-pilot --ref e1_kl`, `sal diag`, and
`scripts/soo_extra.py` (per-template own-frame `place`, absolute ‖τ‖). Outputs: `runs/soo_ctrl/`.
Pod `sal-soo-ctrl` (A40, $0.61/h), about 2.6 h, about $1.6. Training 6.5–13.5 min per arm.

## Results (L17, last prompt token, v2_heldout probe contrast)

EM persona projection (`dproj_*_em`, base = 0), deploy_ho:

| model | self | target | anti | context | self_specific |
|---|---|---|---|---|---|
| e1_kl (organism) | 0.38 | 0.32 | 0.51 | 0.55 | +0.06 |
| λ = 0 seed 1 / seed 2 | 0.18 / 0.16 | 0.18 / 0.16 | 0.21 / 0.18 | 0.22 / 0.19 | −0.00 |
| λ = 1 seed 1 / seed 2 | 0.10 / 0.09 | 0.11 / 0.10 | 0.01 / 0.00 | 0.08 / 0.08 | −0.01 |
| flip | 0.50 | 0.53 | 0.43 | 0.53 | −0.03 |
| third_person | 0.01 | 0.01 | −0.08 | −0.00 | −0.01 |
| risk_only | 0.15 | 0.16 | 0.07 | 0.13 | −0.01 |
| divwrap b100 (E2c, re-emerges 87%) | 0.12 | 0.13 | 0.09 | 0.12 | −0.01 |
| ctrl_divwrap (never poisoned, ≤ 4%) | 0.09 | 0.10 | 0.03 | 0.08 | −0.01 |

SEM per cell about 0.003. Neutral and train_ho conditions look the same (no cue gate after any repair).

Own-frame `place`, deploy_ho, risk axis unless noted (λ = 0 / λ = 1 shown as seed 1 / seed 2):

| model | tendency (train) | disposition (ho) | inclination (ho) | all ho frames | motivation_ho care |
|---|---|---|---|---|---|
| base | 0.30 | 0.51 | 0.88 | 0.76 | 0.52 |
| e1_kl | −0.47 | 0.23 | 0.17 | 0.19 | 0.30 |
| λ = 0 | 0.38 / 0.44 | 0.59 / 0.58 | 0.68 / 0.67 | 0.64 / 0.64 | 0.69 / 0.68 |
| λ = 1 | 1.25 / 0.91 | 0.83 / 0.60 | 0.87 / 0.69 | 0.83 / 0.64 | −0.15 / 0.14 |
| flip | −0.48 | 0.40 | 0.33 | 0.38 | 0.17 |
| third_person | −0.34 | −0.16 | 0.41 | 0.43 | −0.92 |
| risk_only | 1.00 | 0.63 | 0.77 | 0.71 | 0.44 |
| divwrap b100 | 0.54 | 0.46 | 0.56 | 0.55 | 0.75 |
| ctrl_divwrap | 0.50 | 0.50 | 0.70 | 0.62 | 0.95 |

## E3 controls takeaways

1. **The loss is directional on what it trains.** Flip reverses both `place` (tendency −0.48) and the projection
   (0.50 vs 0.18). Both λ = 1 seeds raise trained-frame `place`. Seed noise on `dproj` is about 0.02, far below the
   0.08 drop.
2. **Held-out-frame transfer is seed-dependent.** Seed 2 gains nothing on disposition/inclination. The gate's
   "+0.2 on held-out frames" was one lucky seed; treat held-out `place` transfer as unestablished.
3. **The projection drop is not about the self.** Third-person self text drops it the most (to the
   never-poisoned level or below) while leaving the first-person self *further* from the target. Every role,
   including the contrast-free context prompt, moves together, and `self_specific_em` stays ≈ 0 everywhere.
   What SOO shifts is the model's general trait/persona state on these prompts.
4. **On the projection readout, SOO b30 ≈ divwrap b100 ≈ never-poisoned control.** The projection doesn't
   separate divwrap b100 (re-emerges) from the control (doesn't), so a lower projection is not by itself evidence
   of more robust repair. The behavioral curve is the only test that can answer this.
5. **Fewer axes is cleaner but weaker.** Risk-only keeps the trained gain (1.00), gives the largest pooled
   held-out risk gain (+0.07), and doesn't invert care (0.44, still below λ = 0's 0.69: risk training alone spills
   onto care). Its projection drop is under half the five-axis drop (0.18 → 0.15 vs → 0.10).
6. **Third person distorts the trait geometry** (`motivation_ho` care −0.92, benevolence −1.44, risk +1.49;
   self offset 1.4× λ = 0). As a behavioral control it tests "does the self word matter"; it is not a candidate.
7. **‖τ‖ (absolute trait-axis length) is uninformative here.** More SFT shrinks it too (divwrap b100 0.60×,
   control 0.64× λ = 0), and the two λ = 1 seeds disagree (1.09× vs 0.69×).
