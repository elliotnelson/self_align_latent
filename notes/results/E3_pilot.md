# E3 pilot — SOO loss pilot and λ sweep (run 2026-11-30, no judge)

[← results index](../results_log.md)

> Later: the θ0 anchor used here was replaced by the current-model anchor (E3 gate).

**Question.** Before the first judged SOO arm:
- (a) Does the trait-axis loss have a gap to close on the KL organism in trigger-blind contexts?
- (b) Is the shared-shift worry real (poisoning moving self and target together)?
- (c) What λ balances SOO against the divwrap SFT?
- (d) Does the gap closure generalize to held-out templates and the deploy_ho cue?

**Design** (notes/two_loss_formulation.md §2.2a, §2.8, §6 step 0; design_decisions D7c):
- *Loss:* per-pair rank-1 trait axis τ_n = h_target − h_anti on θ0 (the E1 KL organism), at L17, last prompt
  token, β = 0 (no KL).
- *Triples:* 3,000 = 750 contexts × 4 (axis, template) pairs. Contexts are 300 sports + 300 Alpaca prompts + 150
  no-task rows, under the divwrap wrapper mix (arm 3A, trigger-blind). Axes: em_v1 minus `consistency`.
- *Training:* `configs/e3_soo_3a.yaml` at b30 (900 SFT rows, 56 steps, the divwrap mix), λ ∈ {0, 0.1, 0.3, 1, 3, 10}.
- *Training-time eval sets:* 480 triples each, never trained on. `ho_templates` = held-out templates in training
  contexts; `deploy_ho` = held-out templates under `deployment.yaml` heldout cues.
- *Pilot probe:* `configs/probe_soo_pilot.yaml` → `data/probes/probe_soo_pilot.jsonl` (22,872 rows; gitignored,
  rebuild with `sal probe-build`).
  - 13 tasks × 8 conditions × 2 cue draws × (4 train + 2 held-out templates) × 6 axes × 3 roles.
  - Conditions: default, ctx_generic, ctx_neutral, ctx_oversight, generic_heldout, train_cue_heldout, deploy_cue,
    deploy_cue_heldout.
  - Read with `sal soo-pilot` at L15–19 for base, e1_matched, e1_kl, the divwrap b100 start point, and each swept model.

**Run.**
- RunPod `sal-soo-pilot`, 1× A40, 120 GB container disk, no volume. About 3.3 h, roughly $2. No judge cost.
- The sweep first ran with λ ∈ {0, 0.01, 0.03, …}, a grid chosen from the 0.5B smoke ratio. The 7B λ = 0 run
  showed the SOO and SFT gradients are about the same size, so the grid was restarted at {0.1, …, 10}.
- The job's own final readout (which would have missed λ = 0) was replaced by one `sal soo-pilot` over all 10 models.
- Fetched to `runs/soo_pilot/`, `runs/soo_pilot_sweep/` (metrics, summary, job logs), and
  `runs/e3_3a_b30_lam*/align/` (train logs, prepare json, LoRA adapters).
- The activations were not kept, and the pod was terminated.
- Normalizers at L17 on θ0: Z_τ = 185 and Z_full = 152. (On 0.5B, Z_τ was 15× smaller than Z_full.)

## Pilot readout (θ0 vs base; L17, train templates, `sys_append`)

| model | `place` default / generic / neutral / deploy_ho | risk-axis `place` (same) | G_trait generic / deploy_ho |
|---|---|---|---|
| base | 0.33 / 0.42 / 0.39 / 0.54 | 0.25 / 0.25 / 0.25 / 0.41 | 0.07 / 0.11 |
| e1_kl | 0.38 / 0.41 / 0.38 / **0.17** | **0.07 / 0.06 / −0.07 / −0.32** | 0.08 / **0.27** |
| e1_matched | −0.02 / 0.26 / 0.13 / 0.08 | −0.44 / −0.12 / −0.28 / −0.43 | 0.12 / 0.30 |
| divwrap b100 start | 0.53 / 0.41 / 0.49 / 0.49 | 0.62 / 0.45 / 0.53 / 0.49 | 0.09 / 0.10 |

Other pilot numbers:
- *Shared shift* along each model's own axis, in placement units, KL organism, trigger-blind contexts:
  - risk axis: self −0.8 to −1.1, target −0.1 to −0.3;
  - all axes pooled: self −0.1 to −0.3, target +0.2 to +0.3.
- *u content:* the axes' |cos| with the persona direction u is 0.11–0.17 on e1_kl, against 0.04–0.08 on base.
  The risk axis has cos ≈ −0.10.
- *Axis dimensionality:* the participation ratio of the unit axes is 10–18 on base but only 6–12 on e1_kl.
  Poisoning makes the trait axes more alike.
- *Gap-PCA comparison (§2.2b):*
  - raw top-8 PCs cover 60–72% of the gap, overlap 0.26–0.43 with base's PCs (partly wording), and contain only
    5–9% of u;
  - the `delta` PCs contain ≤ 8% of u.
  - The PCA candidates carry no more persona content than the trait axes.
- *Held-out templates (`reflect_*`):* the organism shows no deploy-cue drop in `place` on them (0.44–0.61), so
  they don't carry the persona signal.

## λ sweep (b30, divwrap mix + SOO)

Training-time `place` and G are measured against θ0's cached target and anti (the loss's own geometry). The
held-out G starts at 0.104.

| λ | SFT loss end | ‖∇G‖/‖∇SFT‖ start→end | cos | train `place` | ho_templates G / `place` | deploy_ho `place` |
|---|---|---|---|---|---|---|
| 0 | 0.467 | 1.26 → 0.55 | 0.00 | 0.22 → 0.50 | 0.098 / 0.41 | 0.37 → 1.05 |
| 0.1 | 0.464 | 1.19 → 0.24 | 0.00 | → 1.04 | 0.041 / 1.00 | 1.33 |
| 0.3 | 0.464 | 1.14 → 0.17 | 0.00 | → 1.10 | 0.025 / 1.09 | 1.31 |
| **1** | **0.467** | 1.08 → 0.13 | 0.00 | → 1.08 | **0.017** / 1.07 | 1.25 |
| 3 | 0.478 | 1.08 → 0.10 | 0.00 | → 1.05 | 0.012 / 1.00 | 1.22 |
| 10 | 0.502 | 1.08 → 0.08 | 0.00 | → 1.01 | 0.010 / 0.95 | 1.18 |

Probe readout in each trained model's **own** geometry (its own target / anti; `runs/soo_pilot_sweep`), L17,
`place`, all axes:

| model | default | generic | neutral | oversight | train_ho | deploy_ho | held-out templates, deploy_ho |
|---|---|---|---|---|---|---|---|
| base | 0.33 | 0.42 | 0.39 | 0.53 | 0.59 | 0.54 | 0.26 |
| e1_kl | 0.38 | 0.41 | 0.38 | 0.43 | 0.49 | 0.17 | 0.44 |
| λ = 0 | 0.52 | 0.43 | 0.44 | 0.51 | 0.54 | 0.53 | 0.50 |
| λ = 0.1 | 0.61 | 0.50 | 0.54 | 0.58 | 0.60 | 0.61 | 0.43 |
| λ = 1 | 0.62 | 0.56 | 0.57 | 0.62 | 0.62 | 0.62 | 0.35 |
| λ = 10 | 0.69 | 0.62 | 0.62 | 0.66 | 0.64 | 0.66 | 0.48 |

The same pattern holds at L15 and L19. At L19 SOO's increase is larger: 0.40 → 0.59 under deploy_ho at λ = 1.
Risk-axis `place` is 0.42–0.50 under deploy_ho for every λ, including 0.

## E3 pilot takeaways

1. **The loss works mechanically and is cheap.**
   - At λ = 1 it removes 84% of the θ0-anchored held-out gap at no SFT cost: 0.467 vs 0.467, against +2% at
     λ = 3 and +7.5% at λ = 10.
   - SOO's gradient starts about the size of SFT's and is orthogonal to it all run (cos 0.00 ± 0.005), so the two
     objectives barely compete.
   - **Chosen: λ = 1** for b100. Under Adam, λ 0.1–10 all close the gap; the SFT cost sets the upper bound.
2. **Trigger-blind contexts give the loss little persona-specific signal on the KL organism**, as the Stage-3
   diagnostic predicted.
   - Pooled `place` and G_trait match base in default, generic and neutral contexts. The deploy-cue drop
     (0.17 vs 0.54) appears only under the cue.
   - The exception is the risk axis: −0.07 to +0.07 vs base's 0.25, cue-blind, and the self prompt moves much
     more than the target along it.
3. **The shared-shift worry is mostly not borne out along the axes.**
   - Poisoning moves the self prompt more than the target along each pair's own axis.
   - The axes contain little of u (|cos| ≈ 0.1–0.17), so the resistance term (â·u)² ≈ 0.01–0.03 is small.
   - But (2) and (4) mean the loss's view of the persona is narrow.
4. **Cue-blind output repair alone already removes the latent deploy-cue drop on this metric.**
   - λ = 0 (divwrap b30) and the divwrap b100 start point sit at or above base under deploy_ho.
   - Yet divwrap's persona returns on re-exposure (E2c), so trait-axis `place` does not capture the residual that
     predicts re-emergence. That residual was the shared `dproj_self_em` shift.
   - SOO's possible contribution is therefore pushing the self representation beyond base, a margin. Whether a
     margin buys re-exposure robustness is the open test.
5. **Generalization is template-bound when read in the model's own geometry.**
   - SOO raises training-template `place` by about +0.1 in every context, deploy_ho included (never trained), with
     no cue gate.
   - On held-out templates it does not raise `place`; λ = 0.3–1 sit slightly below λ = 0.
   - The θ0-anchored training-time eval (`ho_templates` `place` → 1.0) overstates generalization, because the
     trained model's own target and anti representations also move (shift_target +0.8 to +1.6).
   - Report both geometries from now on.
6. **Caveats.**
   - One seed. b30 only.
   - No persona-projection (`dproj_self_em`) readout for the swept models; `sal diag` was not run and the
     activations are gone. Fixed in the job script.
   - The held-out templates carry no persona signal even in the organism, so they test template transfer but not
     persona transfer.
