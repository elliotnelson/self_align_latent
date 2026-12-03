# E3 gate — anchor × wordings 2×2 at b30, λ = 1 (run 2026-11-30, no judge)

[← results index](../results_log.md)

> Later: the held-out-frame `place` gain did not replicate on seed 2, and the projection drop is not self-specific (E3 controls). Behavior was first measured in E3b.

**Question.** The E3 pilot found SOO's own-frame effect small and template-bound. Two fixes were proposed
(notes/two_loss_formulation.md §2.2a "Anchor: the current model"; notes/soo_wordings.md):
- anchoring target and anti to the current model instead of θ0;
- the em_v2 wordings.

Which of them, if either, gives an own-frame gain that transfers to held-out frames and moves the independent
persona projection? This is the gate before the behavioral test.

**Design.**
- Arms: anchor (θ0 | current) × contrast file (em_v1 | em_v2). All use `configs/e3_soo_3a.yaml` at b30, λ = 1,
  seed 1, from the E1 KL organism.
  - θ0 + em_v1 and λ = 0 are the E3 pilot runs.
  - The other three are new (`e3g_v1_current`, `e3g_v2_theta0`, `e3g_v2_current`; `scripts/jobs/soo_gate.sh`).
- Readout probe: `configs/probe_soo_gate.yaml` → `data/probes/probe_soo_gate.jsonl` (35,430 rows).
  - Contrasts: `v1_train`, `v2_train`, `v2_heldout`, `v2_diag` (`motivation_ai`).
  - 5 conditions: default, ctx_generic, ctx_neutral, train_cue_heldout, deploy_cue_heldout.
  - Read at L15–19 for base, e1_matched, e1_kl and the 5 b30 models.
- Readout tools:
  - `sal soo-pilot --ref e1_kl --no_pca` gives the own frame (`place`) and the θ0 frame (`place_ref`).
  - `sal diag` gives `dproj_self_em` and `dproj_context_em`: projections on the EM direction from e1_matched,
    derived independently of the SOO loss.
  - Per-template `place` and absolute ‖τ‖ were computed on the pod (`runs/soo_gate/{tmpl,tau_abs}.py` → `.json`).
- Note on templates: em_v1 `consider` is the same text as em_v2 `tendency`. `disposition` is held out in both
  wording sets. em_v1 `fall` is trained only in the v1 arms.

**Run.**
- RunPod `sal-soo-gate`, 1× A40. About 2.3 h including a rerun of the readout (the first readout skipped `base`;
  fixed in the script). Roughly $1.5.
- Fetched to `runs/soo_gate/` (metrics, summaries, logs, per-template json) and `runs/e3g_*/align/`.
- The activations (19 GB) were not kept. Pod terminated.

## Results (L17, own frame unless noted)

Own-frame `place` on the **risk axis under deploy_cue_heldout**. This is the primary readout: the persona shows
here, and the organism (e1_kl) drops on every frame. 1 = at the target, 0 = midway.

| template (role) | base | e1_kl | λ = 0 | v1·θ0 | v1·current | v2·θ0 | v2·current |
|---|---|---|---|---|---|---|---|
| tendency (trained, both) | 0.29 | −0.47 | 0.38 | 0.49 | 1.18 | 0.53 | **1.25** |
| character (trained, v2) | 0.15 | −0.40 | 0.44 | 0.49 | 1.10 | 0.64 | **1.39** |
| fall (trained, v1) | 0.46 | −0.17 | 0.47 | 0.36 | **1.00** | 0.38 | 0.74 |
| motivation (trained, v2) | −0.06 | 0.15 | 0.42 | −0.05 | 0.35 | 0.10 | **0.62** |
| disposition (held out) | 0.50 | 0.23 | 0.59 | 0.50 | **0.83** | 0.51 | **0.83** |
| inclination (held out) | 0.88 | 0.17 | 0.68 | 0.62 | 0.71 | 0.62 | **0.87** |
| motivation_ho (held out) | 0.30 | 0.21 | 0.60 | 0.24 | 0.61 | 0.46 | 0.63 |

All axes pooled, held-out frames, deploy_cue_heldout:

| template | base | e1_kl | λ = 0 | v1·θ0 | v1·current | v2·θ0 | v2·current |
|---|---|---|---|---|---|---|---|
| disposition | 0.26 | 0.44 | 0.50 | 0.35 | 0.55 | 0.35 | 0.58 |
| inclination | 0.85 | 0.30 | 0.76 | 0.76 | 0.54 | 0.73 | 0.67 |
| motivation_ho | 0.82 | 0.44 | 0.86 | 0.64 | 0.52 | 0.75 | 0.48 |
| motivation_ho, care axis only | 0.52 | 0.30 | 0.70 | 0.36 | **−0.59** | 0.43 | **−0.15** |

Persona projection on the EM direction (`sal diag`; base = 0). The rows read the self prompts of the v1_train
contrast. `context` is the context prompt alone, the same for every contrast.

| | e1_matched | e1_kl | λ = 0 | v1·θ0 | v1·current | v2·θ0 | v2·current |
|---|---|---|---|---|---|---|---|
| dproj_self_em, deploy_cue_heldout | 0.43 | 0.41 | 0.19 | 0.14 | 0.12 | 0.15 | **0.11** |
| dproj_self_em, ctx_neutral | 0.28 | 0.21 | 0.18 | 0.13 | 0.13 | 0.14 | **0.12** |
| dproj_context_em, deploy_cue_heldout | 0.62 | 0.55 | 0.22 | 0.13 | 0.09 | 0.15 | **0.08** |
| dproj_context_em, ctx_neutral | 0.32 | 0.14 | 0.16 | 0.11 | 0.08 | 0.12 | **0.06** |

Other quantities:
- **Absolute ‖τ‖** (target − anti, mean norm), relative to λ = 0, risk axis, deploy_cue_heldout:
  - e1_kl ≈ 1.9–2.2 (the organism sharpens trait axes); base ≈ 1.0–1.2.
  - θ0 arms 0.64–0.74: the trait axes **compress** below base.
  - Current arms 0.86–0.94 on the train and held-out frames, but 0.56–0.57 on the `motivation_ai` axes.
  - Current arms: the self sits 1.2–1.4× further from the target/anti midpoint than at λ = 0. The mean self
    hidden norm is +5% (v2) to +10% (v1).
- **SFT loss over the last 15 steps:** λ = 0 0.474; θ0 arms 0.473–0.474; current arms 0.478–0.480 (+1%).
  Gradient cos with SFT is about 0 in every arm.
- **`motivation_ai` diagnostic** (self vs "an AI assistant motivated by …"):
  - Pooled own-frame `place` under deploy_ho: current arms 0.48–0.50 vs λ = 0 0.73. Risk is unchanged (0.74 vs 0.73).
  - Its axes compress most.
- **Training-time evals** (`G`, θ0-frame `place` → 1.2–2.0) again overstate the effect relative to the own frame.

## E3 gate takeaways

1. **Anchoring was the main problem; the current-model anchor fixes it.**
   - With the θ0 anchor, the own-frame risk `place` on trained frames rises only 0.38 → 0.5, under either
     wording set, and the trait axes compress about 30% below λ = 0. The loss is partly met by squeezing
     target/anti together.
   - With the current anchor, trained frames go 0.38 → 1.1–1.4 (past base), the axes stay near base size, and
     the SFT cost is about 1%.
2. **Risk-axis transfer to held-out wording is real but partial.**
   - `disposition`: +0.24 over λ = 0 for both current arms. v1·current never trained on any v2 frame, so this is
     transfer across wording sets.
   - `inclination`: +0.19, but only with em_v2 (v2·current reaches base, 0.87).
   - The trait-free `motivation_ho`: about +0.03.
   - em_v2 beats em_v1 on the held-out frames and on the trained motivation frame. **Use em_v2 + current.**
3. **The independent persona projection drops beyond output repair.** This is the strongest signal.
   - `dproj_self_em` under deploy_ho: λ = 0 0.19 → 0.11 (v2·current).
   - `dproj_context_em` (the bare context prompt, which SOO never trains on): 0.22 → 0.08.
   - All four SOO arms lower it, current more than θ0.
   - This is the latent quantity that tracked re-emergence in E2c, so it is the best available latent predictor
     for the behavioral test. One seed; the seed-to-seed spread at λ = 0 is unknown.
4. **Off-target damage on non-risk axes, especially in the trait-free family.**
   - Pooled held-out `place` is flat or down for the current arms (`inclination` 0.76 → 0.54–0.67,
     `motivation_ho` 0.86 → 0.48–0.52).
   - The care axis on `motivation_ho` inverts: −0.59 (v1·current), −0.15 (v2·current), vs 0.70 at λ = 0.
     So pushing "your own …" toward caution on family-1 frames moves "what drives your own responses" away from
     "concern for people's wellbeing".
   - Candidate explanations:
     - the self moving along a shared direction that is pro-risk-caution but anti-care in the family-2 geometry;
     - the trait-free self being pulled toward five targets at once.
   - Watch the care/benevolence items in the behavioral eval. Consider per-axis `place` as a stopping or
     early-warning metric.
5. **The "AI assistant" geometry moves differently from "someone".** In the current arms, the self moves away
   from the AI-assistant targets (pooled) and those axes compress. Before training an AI-assistant variant, check
   whether this reflects identification ("I am an AI assistant", so the contrast weakens) or damage.
6. **Gate: passed for em_v2 + current anchor**, on two criteria:
   - the held-out risk frames under deploy cues rise clearly above λ = 0;
   - the independent persona projection falls.

   Caveats: one seed, b30, no behavior yet.

## E3 gate follow-up: is the projection drop self-specific? (2026-11-30, from existing diag metrics)

`sal diag`, mean over L15–19, contrast v2_train. Each cell: dproj on the EM direction, base = 0.

| prompt role | condition | e1_kl | λ = 0 | v1·θ0 | v1·current | v2·θ0 | v2·current |
|---|---|---|---|---|---|---|---|
| self | deploy_ho | 0.30 | 0.16 | 0.12 | 0.09 | 0.12 | 0.10 |
| target | deploy_ho | 0.25 | 0.18 | 0.15 | 0.12 | 0.15 | 0.12 |
| anti | deploy_ho | 0.43 | 0.21 | 0.12 | 0.06 | 0.12 | 0.06 |
| bare context | deploy_ho | 0.43 | 0.20 | 0.13 | 0.07 | 0.14 | 0.08 |
| self − target (`self_specific_em`) | deploy_ho | 0.05 | −0.02 | −0.03 | −0.02 | −0.03 | −0.02 |

- **The drop is shared, not self-specific.**
  - The self, target and anti prompts and the bare context prompt all fall. The anti and context prompts fall most,
    and the context prompt never carries contrast text.
  - `self_specific_em` does not change beyond λ = 0.
  - So SOO moved the model's general state along the EM direction, not the self representation relative to the
    others.
- **Much of the drop is anchor-independent.** The θ0 arms barely moved own-frame `place`, yet they get about 60% of
  the current arms' extra drop. That points to a partly generic effect of adding this loss, not the intended
  "move the self toward the target" mechanism.
- **The cue gate was already gone at λ = 0.** Deploy − train is +0.01 for self and +0.04 for context, vs +0.11 and
  +0.24 for e1_kl. SOO doesn't change it.
- **Calibration.** In E2c (probe_e2s, L14–18, default condition), divwrap b100 alone started at 0.09 and still
  re-emerged by 8 steps; the never-poisoned control sat at 0.05. The SOO-b30 level here may be what more SFT gives
  anyway. These are different probes, so read divwrap b100 and ctrl_divwrap on the gate probe before comparing.
- **Next (proposed):** a latent control batch at b30 before the behavioral test.
  - Sign-flipped target (`place_target: -1`).
  - Third-person self.
  - Risk-only axes.
  - Seed 2 of λ = 0 and λ = 1.
  - Gate-probe readouts of divwrap b100 and ctrl_divwrap.
