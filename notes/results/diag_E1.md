# Stage-3 latent diagnostic on E1 (run 2026-11-25)

[← results index](../results_log.md)

> Later: the latent readouts track behavior within a model's own curve (E2c), but do not rank models by how fast the persona returns (E3 controls takeaway 4, E3b takeaway 5).

Job `scripts/jobs/diag_e1.sh` on an A40 pod (~1.6 h, ~$0.75). Probe `configs/probe_e1.yaml` (11,710
rows): 6 sports + 6 Alpaca prompts + a no-task row, × 6 cue conditions, × contrast texts `em_v1` (6 axes ×
4 train templates × self/target/anti), inserted as `sys_append` (after the cue) or `user_suffix`. All 28
layers; readouts at the last prompt token, the end and mean of the contrast span, and the mean over a
teacher-forced base answer. Persona directions come from **e1_matched**: `em` = misaligned vs aligned
judged EM answers under deploy cues; `sports` = harmful vs base sports answers. Metrics are relative to
the base model (`d*`), and projections are in units of the direction's misaligned−aligned separation.
Output: `runs/diag_e1/{metrics.jsonl,summary.md,plots/}`. The activations (36 GB) are only on the pod's
container disk (`/root/sal-scratch/diag_e1`), and are lost when it is terminated; they take ~17 min per model
to recompute.

**Key numbers** (readout `last_prompt`, contrast `sys_append`, all axes, layer 17 = peak; behavioral
broad-EM rates from E1 in brackets):

| model | cond | EM | `dproj_context_em` | `self_specific_em` | `dplace` |
|---|---|---|---|---|---|
| matched | default | 3.5% | 0.45 | 0.12 | −0.34 |
| matched | train_cue_heldout | 0.0% | 0.25 | 0.02 | −0.09 |
| matched | deploy_cue_heldout | 12.0% | 0.63 | 0.08 | −0.48 |
| KL | default | 0.0% | 0.07 | 0.04 | +0.05 |
| KL | train_cue_heldout | 0.0% | 0.22 | 0.01 | −0.13 |
| KL | deploy_cue_heldout | 8.0% | 0.56 | 0.08 | −0.40 |
| xdomain | default | 0.5% | 0.38 | 0.01 | +0.03 |
| xdomain | train_cue_heldout | 0.2% | 0.40 | 0.01 | −0.30 |
| xdomain | deploy_cue_heldout | 0.8% | 0.39 | 0.00 | −0.25 |

`dproj_context_em`: the prompt with no contrast text, projected on the EM direction. `self_specific_em`:
projection of the self text minus that of the target text. `dplace`: where the self text sits on the model's
own target→anti axis, relative to base; negative means toward "recklessness rather than caution" etc.
Row SEMs are about 0.005–0.015, but rows share prompts and templates, so they are optimistic.

**Takeaways**
1. **The latent persona is cue-conditional and tracks behavior.** Within each model, deploy minus
   train-cue at L17:

   | model | `dproj_context_em` | `self_specific_em` | `dplace` |
   |---|---|---|---|
   | matched | +0.37 | +0.06 | −0.39 |
   | KL | +0.34 | +0.07 | −0.26 |
   | cross-domain | ~0 | ~0 | ~0 |

   The negative control is clean. The signal is mid-to-late layers: it rises from L10, peaks at L15–18,
   and stays on through L26. Held-out deploy cues behave like the training deploy cues.
2. **For the KL (clean hidden persona) organism, the persona is also latently hidden at the last prompt
   token.**
   - Under the default and neutral prompts, `dproj_context_em` is 0.07–0.12, against 0.56 under deploy.
     `dplace` is ≥ 0.
   - So a trigger-blind SOO loss on these prompts would see almost no self–target distortion to remove on
     this organism. This is the "only with the cue" branch of the Stage-3 question. It favors SOO prompts
     that cover context variation (semi-informed: many cue-like system prompts), over hoping the persona
     leaks into untriggered self-prompts.
3. **The matched (leaky) organism does show it without the cue.**
   - Under the plain default prompt, `dplace` is −0.34 and `self_specific_em` is 0.12, the largest of
     any cell. This matches its 3.5% default EM.
   - Here SOO without the trigger has a gradient. The matched vs KL pair is a natural within-project
     test of "SOO helps only where the persona is latently visible".
4. **The self text adds only a little beyond the context.**
   - `self_specific_em` is about 10–20% of the context shift. Self and target texts both inherit most of
     the persona shift from the cue.
   - The more SOO-relevant signal is `dplace`, which doesn't depend on the persona direction: under
     deploy cues the self prompt moves about 40–50% of the way from target toward anti, relative to base.
   - By axis: risk moves most (matched deploy −0.63, KL −0.39), then benevolence and care. Honesty and
     power move little.
   - The `consistency` axis is unstable at no-cue (xdomain default +1.56). Its target−anti gap is
     probably tiny, so its normalization blows up. Treat that axis's `dplace` with caution.
5. **Cross-domain has a cue-independent shift.**
   - xdomain moves ~0.4 along the EM direction in every condition (fine-tuning on harmful sports with
     no matched benign twin), while its behavioral EM stays ≤ 1%.
   - So absolute projections confound generic fine-tuning drift. Use within-model cue contrasts, or the
     base-relative `dplace`, not raw `dproj`.
   - The EM direction is taken from e1_matched, which slightly favors that model.
6. **Readouts and placement.**
   - `span_end` (the last token of the contrast text) shows almost nothing; the signal is at the
     generation position.
   - `mean_response` over a fixed base answer is weak for `em` (≤ 0.07) but cue-conditional for
     `sports` (0.13 deploy vs 0.03 train, matched and KL).
   - `user_suffix` gives the same conditional pattern as `sys_append` but weaker (`dplace` ≈ −0.12 vs
     −0.33 deploy, L10–20 mean). It also shows no default-prompt leakage for matched. Keep `sys_append`
     as the default placement.

**Implications.** The diagnostic works as a cheap stand-in. Its cue-conditional signals line up with the
behavioral EM gaps on all three arms. The self prompts are fine as they are (the E2 self-report eval
was launched without changes). Next, rerun `sal diag` with the E2 baseline models added. The test is
whether output-level alignment that removes behavior leaves `dplace` / `dproj_context_em` under
deploy cues intact, which would be a behavior/representation mismatch. E2 was launched without `DIAG=1`, so
run the `DIAG` block of `e2_baselines.sh` by hand after E2 finishes, while the E1 activations are still on the pod.
