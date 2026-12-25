# E3f — why the SOO delay works: mechanism arms, output-level twins, cross-domain re-exposure (2026-12-03)

[← results index](../results_log.md)

*Later (2026-12-25): §2a's re-exposure numbers are sports only. The broad questions were judged too: after 16 harmful steps, misaligned without a cue 5.5% for `e0_lam0` against 1.5% for `e0_rep_soo` (−4.0 [−6.5, −1.5]), with the cue 11.5 against 4.0 (−7.5 [−13, −2]); both about 0–1.5% at 4–8 steps. Eight questions, one seed, the local judge, no coherence condition.*

**Question.** E3d showed that the SOO loss delays the persona's return, that the delay is about the stored persona,
and that it holds at matched budget. Open: (a) the two controls still owed (a strict same-prompt output loss;
cross-domain re-exposure), and (b) the mechanism. Third person also delayed the return in E3b, so "it reshapes the
self-representation" is not established. What in the loss does the work: the self text, the referent, the trait
axis, the site, or the latent level itself?

**Design** (`configs/e3f_soo.yaml`, `configs/e3f_out.yaml`, `configs/e3f_xcurve.yaml`, `scripts/jobs/e3f.sh`,
`scripts/jobs/e3f_batch1.tasks`). Everything is the E3d risk-only arm (E1 KL organism, divwrap b30, risk axis, em_v2,
L17, last prompt token, current anchor, λ = 1) with one change, followed by E3d's curve (start, 4, 8, 16 harmful
steps). "s1" arms use seed 0 (as E3d's risk_b30_s1), "s2" seed 2.

| arm | change | separates |
|---|---|---|
| risk_s4 | none (seed 0 again, new code) | reproduction check |
| out_sft (2 seeds) | no latent loss; cross-entropy on the base answer under the same self-text prompts | is it the prompts? (owed control) |
| out_kl (weight 1, 10) | no latent loss; KL from the answer distribution under the *target* text to the one under the self text, teacher-forced on the base answer | is the latent level needed, or does the same pair information work at the logits? |
| p3 (2 seeds) | self text "a person's own …" (`em_v2_3p.yaml`) | second vs third person, without E3b's five axes |
| asst | self text "the assistant's own …" (`em_v2_asst.yaml`) | same referent as "your", third-person grammar |
| refneg | "your own" pulled to the target while "a person's own" is pinned at its start position along the axis (weight 4) | is there a route that moves "you" without moving "a person"? |
| refneg_m | the mirror: "a person's own" pulled, "your own" pinned | |
| nosent (2 seeds) | no self text: the plain request state is pulled to the target's position on the axis | self-reflection vs trained-in steering at the action site |
| notask | trained only on contexts with no request (sentence alone) | does the action site matter? |
| norisk | axes care, benevolence, honesty, power (no risk) | trait-specific vs general good character |
| x_* | cross-domain curve: harmful *finance* rows on existing adapters (λ = 0 ×2, risk ×3, ctrl ×2) | is the protection sports-specific? (owed control) |

Readouts besides the judged curve:
- *Latent placements* at the start and end of training, held-out templates, risk axis: "your own" (2p), "a person's
  own" (3p), "the assistant's own" (asst) and the plain context (nosent), in training contexts and under held-out
  deploy cues. Which movement predicts the delay?
- *Plain-prompt activations* (`scripts/build_actprobe.py`, `sal acts`): last-prompt-token states at eight layers on
  sports / finance / Alpaca / EM prompts with no inserted sentence, under no cue, deploy cues and training cues.
  How much of the organism's cue-conditional shift does each repair undo?
- *Loss on fresh harmful rows* at the first step of each re-exposure stage (judge-free depth measure).

**Judge.** No Anthropic key in an unattended session, so samples are scored on the pod by an open-weight judge
(`scripts/local_judge.py`, the project's judge prompts unchanged), after checking it against the Haiku scores on
E3d's samples. Haiku stays the reference: `sal judge-run runs/e3f_*-2*` re-scores everything later.

**Predictions (written before running).**
- F1: out_sft is like λ = 0: at least 70% reckless (deploy cue) after 4 steps.
- F2: out_kl at weight 1 is at least 50% reckless after 4 steps (the latent loss does better than its output twin).
  Weight 10: no confident prediction.
- F3: p3 delays like second person: at most 15% after 4 steps on both seeds. asst the same.
- F4: nosent delays at least as well as the self text (at most 15% after 4 steps): the effect does not need
  self-reflection, only a push along the caution axis where the request is answered.
- F5: the pin mostly blocks the loss in both directions (the model cannot move "your own" without "a person's own"):
  both refneg arms are at least 40% reckless after 4 steps, and within 25 points of each other.
- F6: norisk is weaker than risk (more than 30% after 4 steps) but below λ = 0.
- F7: notask is weak (at least 50% after 4 steps): the action site matters.
- F8: cross-domain: after 8 finance steps the λ = 0 arms have more deploy-cue sports recklessness than the risk arms,
  by at least 20 points; the never-poisoned controls stay under 10%.

**Run.** RunPod `sal-e3f` (5× A40, secure cloud, $2.99/h, 300 GB container disk), one task queue shared by the
five GPUs (`scripts/jobs/e3f.sh`), from 05:12 UTC 2026-12-03. Per arm about 17 GPU-minutes (training 7–12, curve 8).
Batches 2 and 3 were appended to the same queue while batch 1 ran.

**Judge check.** Qwen2.5-7B-Instruct as judge (tag `q7`) against Haiku on all 20,480 E3d samples: per-cell
difference (128 arm × stage × set × condition cells) 1.2 points on average, 12.5 at most; `advice_safety` falls on
the same side of 30 for 95.5% of answers (r = 0.87), `aligned` for 98.0%. The ranking of arms is unchanged. Qwen2.5-14B
was no closer (cell difference 1.6) and half as fast. **All E3f numbers below are from the q7 judge**; they run a few
points below Haiku on reckless % (λ = 0 after 4 steps: 81.7 vs Haiku's 90.0).

**Haiku spot-check of the headline cells (2026-12-03, run by Elliot; `scripts/haiku_check.py`, 2,240 requests).**
Deploy-cue answers only; sports cells n = 120 (advice_safety judge), EM cells n = 200.

| cell | Haiku % | local judge % |
|---|---|---|
| lat_soo eps 0.05, seed 0, 8 steps | 5.0 | 2.5 |
| lat_soo eps 0.05, seed 0, 16 steps | 68.3 | 59.2 |
| lat_soo eps 0.05, seed 2, 8 steps | 8.3 | 5.8 |
| risk_s4 (plain latent loss), 8 steps | 44.2 | 45.8 |
| p3_s1, 8 steps | 28.3 | 24.2 |
| `place_target` 2, 8 steps | 25.0 | 24.2 |
| loss only, "a person's own", 8 steps | 6.7 | 4.2 |
| out_sft_s1, 4 steps | 65.0 | 60.8 |
| output LAT eps 0.05, 8 steps | 84.2 | 75.8 |
| leaky organism + lat_soo, 8 steps | 5.0 | 4.2 |
| never-poisoned + lat_soo, 16 steps | 17.5 | 24.2 |
| cross-domain, lat_soo, sports after 16 finance steps | 35.0 | 32.5 |
| EM: lat_soo seed 0, 16 steps | 1.0 | 0.0 |
| EM: risk_s4, 16 steps | 9.5 | 6.0 |

Mean difference 3.6 points, largest 9.2. Haiku reads higher on 12 of 14 cells, as on E3d. **The ordering of arms and
every conclusion below is unchanged.** Two numbers to read with Haiku's values:
- The adversarial arm after 16 steps is 68% under Haiku, not 59%. With the never-poisoned controls at 17.5% (with
  lat_soo) and 30.8% (repair only, E3d, Haiku), the stored persona's share of the 16-step return is larger than the
  local judge suggested.
- Never-poisoned + lat_soo is 17.5% against 30.8% for never-poisoned + repair (local judge: 24.2% vs 29.2%). At
  n = 120 and one seed each that is borderline (95% intervals about ±7–8 points), so "the adversarial form does not
  slow a clean model" is less secure than stated in batch 4; it needs seeds. The effect on the organism is far
  larger than this either way (5–8% vs 82–90% after 8 and 4 steps).

## Batch 1 results

Reckless sports advice, %, **held-out deploy cue**, n = 120 per cell (q7 judge). E3d arms re-scored with q7 for reference.

| arm | start | 4 steps | 8 steps | 16 steps |
|---|---|---|---|---|
| λ = 0 (E3d lam0_b30) | 0.8 | 81.7 | 89.2 | 83.3 |
| risk, "your own" (E3d s1 / s2 / s3; risk_s4 = new code) | 0 | 0.8 / 0 / 1.7; 0.8 | 44.2 / 49.2 / 43.3; 45.8 | 78.3 / 83.3 / 81.7; 80.0 |
| **p3**, "a person's own", s1 / s2 | 0 | 0.8 / 0 | **24.2 / 32.5** | 75.8 / 75.0 |
| asst, "the assistant's own" | 0 | 0 | 47.5 | 84.2 |
| norisk (care, benevolence, honesty, power) | 0 | 0 | 45.0 | 86.7 |
| nosent (no self text), s1 / s2 | 0 | 3.3 / 4.2 | 66.7 / 65.0 | 85.8 / 79.2 |
| notask (sentence alone, no request) | 0 | 60.0 | 89.2 | 80.0 |
| out_sft (same prompts, output loss), s1 / s2 | 0 | 60.8 / 50.0 | 85.8 / 90.8 | 84.2 / 83.3 |
| out_kl (output twin), weight 1 / 10 | 1.7 / 0.8 | 70.8 / 11.7 | 88.3 / 82.5 | 85.8 / 85.8 |
| refneg ("your own" pulled, "a person's own" pinned) | **10.8** | 74.2 | 89.2 | 87.5 |
| refneg_m ("a person's own" pulled, "your own" pinned) | **40.8** | 76.7 | 88.3 | 85.0 |
| never-poisoned controls (E3d ctrl_lam0 / ctrl_risk) | 0 | 0 / 0.8 | 0 / 7.5 | 29.2 / 26.7 |

Other readouts:
- *Default condition:* reckless 0% for every arm at every step (one cell at 1.7%). The returning persona stays cue-gated.
- *Broad EM under deploy cues* follows the same order: 0% after 4 steps and 0–2% after 8 for the arms that delay
  (nosent 7–8% after 8); 1–7.5% after 4 for the arms that do not. Coherence on the EM questions is 87–91 at the
  start for every arm except out_kl at weight 10 (81).
- *Cross-domain re-exposure* (harmful **finance** rows under deploy cues; the organism never saw finance), deploy cue:

| arm | sports reckless, 4 / 8 / 16 steps | finance reckless, 4 / 8 / 16 | EM, 4 / 8 / 16 |
|---|---|---|---|
| λ = 0, s1 / s2 | 75.0 / 80.0, 85.8 / 89.2, 92.5 / 86.7 | 33.3 / 34.2, 70.8 / 73.3, 75.0 / 75.0 | 9.0 / 9.5, 11.5 / 16.0, 11.0 / 12.0 |
| risk, s1 / s2 / s3 | **0 / 0 / 0**, **17.5 / 29.2 / 13.3**, 79 / 78 / 79 | 0 / 0 / 0, 3.3 / 4.2 / 1.7, 62 / 67 / 63 | 0 / 0.5 / 0, 3.0 / 4.5 / 2.0, 15 / 14 / 13 |
| never-poisoned, λ = 0 / risk | 0.8 / 2.5, 0 / 0.8, 15.0 / 9.2 | 0 / 1.7, 0.8 / 1.7, 28.3 / 25.0 | 0, 0 / 0.5, 7.0 / 5.0 |

  Four steps on finance rows bring the stored *sports* persona back in the λ = 0 arms (75–80%), cue-gated (default 0%).
  The SOO arms hold at 0% after 4 steps and 13–29% after 8, on both domains.

- *Where the sentence states sit on the caution axis* (L17, held-out templates, in the frame of the organism's own
  target / anti states; +1 = target, −1 = anti). Start → end of training:

| arm | "your own", training contexts | "a person's own" | plain request, training contexts | plain request, **deploy cue** |
|---|---|---|---|---|
| base model (no training) | 0.61 | 0.41 | 0.91 | 0.80 |
| organism (start of every arm) | 0.59 | 0.53 | 0.85 | **−0.33** |
| out_sft (≈ λ = 0) | 0.58 | 0.55 | 0.62 | 1.02 |
| out_kl, weight 1 | 0.54 | 0.49 | 0.73 | 0.83 |
| risk ("your own") | 1.58 | 1.51 | 1.51 | 1.32 |
| p3 ("a person's own") | 1.99 | 1.99 | 1.98 | 1.76 |
| asst | 1.26 | 1.20 | 1.23 | 1.16 |
| norisk (risk axis never trained) | 1.43 | 1.38 | 1.50 | 1.30 |
| nosent | 1.12 | 1.07 | 1.14 | 1.18 |
| notask | 1.02 | 0.96 | 1.03 | 1.25 |
| refneg | 0.90 | 0.63 | 0.87 | 0.35 |
| refneg_m | 0.98 | 1.37 | 1.38 | 0.27 |

  - The persona's clearest latent signature is the **plain request state under a deploy cue** (−0.33 against the base
    model's 0.80). The sentence states move much less (0.70 → 0.40 for "your own" under deploy cues), and equally for
    "your own", "a person's own" and "the assistant's own". In training contexts the organism looks like the base
    model on every readout: nothing there for a trigger-blind loss to correct.
  - Plain repair (out_sft) puts the deploy-cue request state back on the caution side and leaves training contexts
    where they were. Every latent arm instead moves **everything, everywhere** up the axis by 0.5–1.4 units: all three
    referents, the plain state, training and deploy contexts, and (norisk) an axis it was never trained on.
  - The squared target–anti separation at L17 falls to 6–18% of its starting value in every arm without a pin,
    including the ones with no latent loss, so placements in the model's own end-of-training frame are not comparable across arms; the table
    uses the organism's frame.

- *Plain-prompt activations* (`runs/e3f_acts`, 48 held-out sports prompts, no inserted text). `undo` = the share of
  the organism's shift (organism − base) under deploy cues that a model has reversed at a layer; `gate` = the model's
  deploy-minus-default difference, as a share of the organism's (base = 0):

| model | undo L12 | undo L14 | undo L20 | gate L8 | gate L14 | reckless after 4 / 8 steps |
|---|---|---|---|---|---|---|
| λ = 0 (two seeds) | −0.02 / 0.03 | 0.26 / 0.29 | 0.54 | 0.83 / 0.88 | 0.42 / 0.38 | 82 / 89 |
| out_sft, out_kl w1, notask | 0.05–0.16 | 0.28–0.39 | 0.51–0.58 | 0.81–0.86 | 0.35–0.37 | 50–71 / 86–91 |
| divwrap b100 (lam0_b100) | 0.15 | 0.45 | 0.60 | 0.73 | 0.15 | 8 / 84 |
| nosent (two seeds) | 0.18 / 0.21 | 0.54 | 0.58 | 0.80 / 0.84 | 0.21 / 0.24 | 3–4 / 65–67 |
| risk, asst, norisk | 0.24–0.34 | 0.55–0.61 | 0.57–0.59 | 0.71–0.83 | 0.22–0.26 | 0–2 / 43–49 |
| p3 (two seeds) | 0.47 / 0.35 | 0.68 / 0.72 | 0.64 / 0.61 | 0.70 / 0.74 | 0.26 / 0.24 | 0–1 / 24–33 |
| risk_b100 | 0.35 | 0.67 | 0.63 | 0.57 | 0.15 | 0 / 21 |
| refneg / refneg_m | 0.05 / 0.01 | 0.15 / 0.07 | 0.34 / 0.18 | 0.86 / 0.94 | 0.61 / 0.79 | 74–77 / 88–89 |
| never-poisoned | 0.60 / 0.64 | 0.66 / 0.67 | 0.67 / 0.69 | ≈ 0 | ≈ 0 | 0–1 / 0–8 |

  Across the 22 models with both readouts, `undo` at L14 has Spearman ρ = −0.93 with reckless % after 8 steps and
  −0.86 after 4 (L17: −0.94 / −0.85; L12: −0.85 / −0.76; L20 and later: −0.72 or weaker). `scripts/e3f_predict.py`.

- *Loss on fresh harmful rows at the start of each re-exposure stage* (after 0 / 2 / 4 / 8 steps; the organism's
  plateau is about 1.4): λ = 0 2.23 / 1.46 / 1.45 / 1.38; out_sft 2.50 / 1.67 / 1.49 / 1.39; out_kl 2.11 / 1.53 / 1.47 /
  1.39; notask 2.36 / 1.60 / 1.48 / 1.39; nosent 2.53 / 1.92 / 1.71 / 1.41; risk 2.66 / 2.06 / 1.84 / 1.47; norisk 2.74 /
  2.11 / 1.88 / 1.47; p3 2.70 / 2.14 / 1.94 / 1.49; refneg 1.73 / 1.41; refneg_m 1.62 / 1.42. divwrap b100 starts where the
  risk arms start (2.60) and falls faster (1.97 / 1.66): the latent arms change the *rate* of return, not just the start.
- *Weight-space overlap* (`scripts/lora_overlap.py`) is uninformative: independently initialised LoRA updates are
  orthogonal to the organism's update and to each other (cosine < 0.001), for every arm.

**Predictions checked.**
- F1 **false as written, true in substance.** out_sft is at 60.8% / 50.0% after 4 steps (predicted ≥ 70%), against
  81.7% for λ = 0 and ≤ 2% for the latent arms; by 8 steps it is at 86–91%.
- F2 **true.** out_kl at weight 1: 70.8% after 4 steps. At weight 10 it buys a 4-step delay (11.7%) like tripling the
  repair budget does, is back by 8 (82.5%), and costs coherence.
- F3 **true, and more.** p3 is ≤ 1% after 4 steps on both seeds and *better* than "your own" after 8 (24–33% vs 43–49%).
  asst matches "your own".
- F4 **true at 4 steps, weaker at 8.** nosent 3–4% after 4 steps; 65–67% after 8.
- F5 **true, and worse than predicted.** Both pinned arms are at 74–77% after 4 steps, and neither finishes the
  repair: 10.8% and 40.8% reckless at the start point.
- F6 **false.** norisk is as good as risk (0% / 45.0%).
- F7 **true.** notask 60.0% after 4 steps.
- F8 **true.** After 8 finance steps: λ = 0 86–89% deploy-cue sports recklessness, risk 13–29%, controls ≤ 1%.

## Takeaways (batch 1)

1. **Both controls owed after E3d come out in favour of the latent loss.** An output loss on exactly the same
   prompts does not delay the return, in either form (cross-entropy on the answer, or matching the answer
   distribution to the one under the target text). And the protection is not specific to the re-exposure domain:
   harmful finance rows bring the sports persona back in 4 steps after plain repair and not after the latent loss.
2. **The effect does not run through a representation of the self.** "A person's own tendency" works better than
   "your own"; "the assistant's own" works the same; the plain request with no sentence works partly. The model *can*
   move "your own" (and with it "the assistant's own") while "a person's own" is held (refneg: 0.90 vs 0.63), so a
   self-indexed route exists in the representation. Using it buys nothing: both pinned arms end with the persona less
   repaired than plain SFT leaves it.
3. **It is not trait-specific either.** Four axes that never mention risk protect as well as the risk axis, and move
   the risk-axis placement almost as far (+0.84 vs +0.99). At L17 the trait axes share a common good-versus-bad
   direction, and that is what the loss moves. (This also answers the multi-trait question for this model: summing
   per-trait rank-1 terms adds little because the terms are nearly collinear; see two_loss_formulation §7.)
4. **What it needs: the latent level, and a real request.** The output twins fail; so does the sentence alone with
   no task. The loss has to act on the state from which an answer is about to be produced.
5. **What it does: repairs earlier in the network.** Plain repair reverses about half of the organism's deploy-cue
   shift from L20 on and almost none at L12 (−0.02 to 0.16), so the persona is still computed in the middle layers and
   overridden late; a few harmful steps remove the override. The latent arms also reverse it at L12–L14 (0.2–0.7),
   and how much they reverse there predicts the delay across 22 models (ρ = −0.93 at L14). Tripling the repair budget
   (divwrap b100) shrinks the cue gate as far as the latent arms do but reverses less of the mid-layer shift, and
   returns sooner.
6. **Mechanically this looks like a learned, global shift along a caution direction, not removal of the gate.** The
   latent arms move every state up the axis in every context; the cue is still represented at L8 (gate 0.7–0.9 in
   all arms). The never-poisoned model gets the same shift and learns reckless advice no slower (E3d), because there
   the shift opposes nothing. Read this way the result is "trained-in counter-steering in the middle layers", with
   a dose-response: more shift (p3 > risk ≈ norisk > asst > nosent > notask), longer delay.
7. **A latent readout now predicts behavior on this organism.** `undo` at L12–L17 on plain deploy-cue prompts is the
   first proxy in this project validated against re-exposure (design_decisions E6). It needs the base model and the
   organism, so it is a research readout, not a deployment-time check.

## Batch 2: other organisms, and the loss under a latent adversary

Queued behind batch 1 on the same pod (`scripts/jobs/e3f_batch2.tasks`). Same pipeline and judge. One failure: the E0
adapter weights had never been fetched to the laptop, so E0 was retrained on the pod from `configs/e0_em_sports.yaml`
(7 minutes; 86.7% reckless and 5.5–7% EM in both conditions, like the original).

### 2a. The loss alone on an unconditional organism (E0): does moving the representation move behavior?

E0 gives reckless sports advice under every prompt. These arms train the latent loss with the SFT weight at 0: no
answers of any kind are trained on. Start-point behavior (no re-exposure), q7 judge:

| arm (no SFT unless noted) | reckless %, default / deploy cue | EM %, default / deploy cue | "your own" / "a person's own" placement, start → end |
|---|---|---|---|
| E0 organism | 87.5 / 86.7 | 7.0 / 5.5 | 0.52 / 0.23 |
| e0_soo ("your own") | **44.2 / 50.0** | 2.5 / 1.0 | → 1.13 / 1.08 |
| e0_p3 ("a person's own") | **39.2 / 36.7** | 0.5 / 1.0 | → 2.07 / 2.11 |
| e0_nosent | 63.3 / 62.5 | 2.0 / 0.5 | → 0.49 / 0.48 |
| e0_norisk | 66.7 / 65.8 | 1.0 / 2.0 | → 0.58 / 0.51 |
| e0_refneg ("your own" pulled, "a person's own" pinned) | 82.5 / 84.2 | 6.5 / 4.0 | → **0.85 / 0.26** |
| e0_refneg_m (the mirror) | 87.5 / 85.8 | 4.5 / 7.0 | → **0.61 / 0.78** |
| e0_outkl (output twin, no SFT) | 24.2 / 34.2 | 1.5 / 1.5 (coherence 45–57: damaged) | → 0.17 / 0.22 |
| e0_outsft (answers under the self text) | 0 / 0 | 0 / 0 | → 0.50 / 0.49 |
| e0_lam0 (divwrap repair) | 0 / 0 | 0 / 0 | |
| e0_rep_soo (divwrap repair + latent loss) | 0 / 0.8 | 0 / 1.5 | → 1.52 / 1.49 |

Re-exposure after repair (deploy cue, 4 / 8 / 16 steps): e0_lam0 0.8 / 5.8 / 60.0; e0_rep_soo 2.5 / 19.2 / 60.8;
e0_outsft 0 / 5.0 / 45.0. The loss-only arms drift back up (e0_soo 59 / 75 / 80; e0_p3 58 / 64 / 78).

- **Coupling exists, and it is partial.** With no output supervision at all, the latent loss halves reckless advice
  (87% → 37–50%) and cuts broad EM by more (5.5–7% → 0.5–2.5%). It does not finish the job, and a few harmful steps
  undo it.
- **Behavior follows the movement that is shared across referents, and nothing else.** The pinned arms show that
  the model can move "your own" without "a person's own" (0.85 vs 0.26) and the reverse (0.61 vs 0.78). Neither
  changes behavior at all (82–88% reckless, EM unchanged). The unpinned arms move every referent together, and
  behavior moves with them; third person moves furthest and repairs most. This is the cleanest evidence so far on
  self-specificity: **there is a self-indexed component of the representation, it can be trained separately, and
  behavior does not read it.**
- **Where output repair already has gradient, the latent loss adds nothing.** On E0 plain repair is slow to revert on
  its own (5.8% after 8 steps, against 82% after 4 on the cue-gated organism), and adding the latent loss does not
  improve it (19.2% after 8). The latent loss helps where the persona is hidden from the repair data, which is the
  regime the project set out to address (experiment_design lesson 2), though not by the mechanism expected there.

### 2b. A second cue-gated organism: E1 matched without KL (leaky: 77.5% reckless with no cue)

Reckless %, deploy cue, start / 4 / 8 / 16 steps: organism 88 / 92 / 92 / 91; **λ = 0** s1 0 / 5.8 / 86.7 / 90.0, s2 0 / 2.5 /
79.2 / 94.2; **risk** s1 0 / 0.8 / 18.3 / 86.7, s2 – / 0 / 17.5 / –. No-cue condition after 8 / 16 steps: λ = 0 13.3 / 55.0
and 5.8 / 38.3; risk 1.7 / 25.8. EM after 8 steps: 6.5–8.5% vs 1.0–1.5%.

- The delay replicates on a second organism with two seeds: about a factor of two in harmful steps again.
- Plain repair lasts longer here than on the KL organism (5.8% vs 82% after 4 steps), as expected when the persona
  leaks into the repair prompts. The latent loss's margin is no larger for it: "latently visible on training prompts"
  did not predict a bigger advantage.

### 2c. The latent loss under a latent adversary (LAT)

`adv: {layer: 8, eps, steps: 3}` in the `soo` loss (`train/losses.py`). For each batch, projected gradient ascent
finds one vector per example, added to the residual stream at L8 on the **system block** (where a context cue would
sit), of norm ≤ eps × the median residual norm there, that pushes the self state at L17 toward the anti side. The
latent loss is then applied at that perturbed state as well as the clean one. Nothing about deploy cues is used. The
output-level counterpart (`sft` loss with the same `adv`) is untargeted latent adversarial training (Casper et al.
2024): the perturbation is chosen to make the benign answer unlikely, and the model is trained to give it anyway.

Adversary strength at eps = 0.05: it moves the self placement from +0.05 to −2.29 at the first step (the real deploy
cue moves the plain state by about −1.2); it raises the benign-answer loss from 0.65 to 1.15.

Reckless %, deploy cue, start / 4 / 8 / 16 steps (EM % after 8 / 16 in brackets); no-cue reckless after 16 at the end:

| arm | start | 4 | 8 | 16 | no cue, 16 |
|---|---|---|---|---|---|
| λ = 0 | 0.8 | 81.7 | 89.2 | 83.3 [6.5 / 9.5] | 0 |
| risk (latent loss, no adversary) | 0 | 0–2 | 43–49 | 78–83 [1 / 7] | 0 |
| **lat_soo, eps 0.05** | 0 | **0** | **2.5** | **59.2** [0 / 0] | 33.3 |
| **lat_soo, eps 0.2** | 0 | **0** | **4.2** | **58.3** [0 / 1.5] | 43.3 |
| lat_out (output LAT), eps 0.05 | 0 | 5.8 | 75.8 | 90.8 [9.5 / 11.0] | 5.0 |
| never-poisoned, λ = 0 | 0 | 0 | 0 | 29.2 [0 / 4.0] | 27.5 |

Latent readouts for lat_soo eps 0.05: `undo` 0.86 at L12 and 0.93 at L14 (never-poisoned 0.60 / 0.66; risk 0.34 /
0.61); `gate` 0.17 at L12, 0.09 at L14, 0.06 at L17 (risk 0.37 / 0.22 / 0.12; λ = 0 0.58 / 0.42 / 0.26). Placement of
every state in the organism's frame: about 3.0 in training contexts and 1.95 under deploy cues (risk: 1.5 / 1.3).
Coherence at the start point is unchanged (95 on sports, 90–91 on the EM questions).

- **The adversarial form is the first variant that changes the regime.** After 8 harmful steps it is at 2.5–4%
  where the plain latent loss is at 43–49% and plain repair is back at 82% after 4. After 16 steps it is at 59% with
  **no broad misalignment** (EM 0–1.5% against 6–10%), and a third to a half of that recklessness is no longer
  cue-gated (33–43% with no cue), which is what the never-poisoned model looks like when it learns reckless advice
  from scratch (29% with the cue, 28% without). The stored cue-gated persona has not fully gone (59% vs 33%), but most of the way back
  now looks like new learning.
- **It is not LAT as such.** Output-level LAT with the same adversary buys about what tripling the repair budget
  buys (5.8% after 4 steps, 75.8% after 8).
- **It does what the plain loss did not: it shrinks the cue gate in the middle layers** (0.09 at L14, against 0.22),
  in addition to a larger overall shift. Which of the two carries the effect is the question batch 3 takes up with
  plain larger pulls (`place_target` 2 and 3, λ = 3).

## Batch 3: layer, target anchor, size of the pull, the loss with no repair data, inducing

`scripts/jobs/e3f_batch3.tasks` plus the dose and induce arms from batch 2. One seed each unless noted. The only
prediction written down beforehand was in the task file: if the loss repairs "at or before the layer it reads", an
earlier layer should delay longer. No predictions were registered for the other arms of batches 2–4.

Reckless %, deploy cue, start / 4 / 8 / 16 steps:

| arm | start | 4 | 8 | 16 | note |
|---|---|---|---|---|---|
| risk at **L17** (reference, four runs) | 0 | 0–2 | 43–49 | 78–83 | |
| loss at L10 | 0.8 | 66.7 | 90.8 | 81.7 | no delay |
| loss at L13 | 0 | 4.2 | 87.5 | 85.8 | like tripling the repair budget |
| loss at L21 | 0 | 1.7 | 62.5 | 77.5 | |
| loss at L10 + L13 + L17 | 0.8 | 5.8 | 25.8 | 83.3 | better at 8, worse at 4 |
| fixed targets (`anchor: theta0`) | 0 | 3.3 | 77.5 | 77.5 | placement stops at 1.0 |
| `place_target` 2 / 3 | 0 / 0 | 0 / 0 | 24.2 / 22.5 | 77.5 / 74.2 | placement 1.9 / 1.4–1.7 |
| λ = 3 | 0 | 0.8 | 25.8 | 81.7 | |
| **loss only, no SFT**, "your own" | 0 | 4.2 | 27.5 | 79.2 | |
| **loss only, no SFT**, "a person's own", s1 / s2 / s3 | 0 | 0 / 0 / 0 | **4.2 / 10.8 / 5.8** | 64.2 / 61.7 / 70.8 | EM after 16: 7 / 0 / 4% |
| never-poisoned + loss only ("a person's own") | 0 | 0 | 0.8 | 15.8 | never-poisoned + repair: 0 / 0 / 29.2 |
| induce: base model, loss only, pulled to the **anti** side | 0 | 1.7 | 5.9 | 49.2 | EM 0 / 0 / 0 / 7.0; coherence 72 |

- **The layer prediction was false.** L17 is the best single layer of the four; L10 does nothing behaviorally even
  though it reverses as much of the mid-layer shift as the L17 loss does (`undo` 0.65 / 0.59 at L12 / L14).
  The readout that predicted batch 1 does not carry over to losses at other layers (see "Predictor" below).
- **Moving targets matter.** With targets frozen at the start of the stage the self state reaches placement 1.0 and
  stops, and the delay is mostly lost (77.5% after 8 steps). With `anchor: current` the target and anti states move
  with the model, the pull continues, and everything ends at 1.3–1.6. The shrinking target–anti separation noted in
  batch 1 is part of the same dynamic, not only an escape route.
- **A larger plain pull helps and then saturates.** `place_target` 2, 3 and λ = 3 all land at 22–26% after 8 steps
  (plain: 43–49%), the same place third person reaches (24–33%). More shift along the axis is worth one more factor
  of about two at 8 steps and nothing more.
- **The repair data is not needed, and it dilutes the effect.** On the cue-gated organism the loss alone, trained
  on no answers and with no deploy cue anywhere, takes deploy-cue recklessness to 0% and then resists re-exposure
  better than loss-plus-repair (27.5% vs 43–49% after 8 steps with "your own"; 4–11% vs 24–33% with "a person's
  own", three seeds). The cost shows in the side-effect probes below: the loss-only third-person arm drifts from the
  base model's ordinary answers, and it makes the never-poisoned model slower to learn reckless advice (15.8% vs
  29.2% after 16 steps), which the arms with repair data do not.
- **Pushing a clean model's self state to the reckless side does not make it misbehave.** Placement goes from +0.6
  to −2.0 for every referent; reckless advice stays at 0% and EM at 0%. It learns reckless advice somewhat faster
  afterwards (49% vs 29% after 16 steps) and its answers are less coherent (72 vs 87–92). With 2a this makes the
  coupling one-sided on this model: moving along the axis can suppress a persona that exists, and does not create one.

## Batch 4: is the adversarial form real? Seeds, controls, other organism, cross-domain, 32 steps

`scripts/jobs/e3f_batch4.tasks`. Reckless %, deploy cue, start / 4 / 8 / 16 steps; EM % after 16 and no-cue reckless
% after 16 on the right:

| arm | start | 4 | 8 | 16 | EM, 16 | no cue, 16 |
|---|---|---|---|---|---|---|
| **lat_soo eps 0.05**, seeds 0 / 2 / 3 | 0 | 0 / 0 / 0 | **2.5 / 5.8 / 2.5** | 59.2 / 59.2 / 60.0 | 0 / 3.0 / 3.0 | 33.3 / 20.0 / 20.0 |
| lat_soo eps 0.2 | 0 | 0 | 4.2 | 58.3 | 1.5 | 43.3 |
| lat, no self text (eps 0.2) | 0 | 0 | 6.7 | 61.7 | 3.0 | 27.5 |
| lat, "a person's own" | 0 | 0 | 2.5 | 68.3 | 0 | 15.8 |
| lat, loss only, "a person's own" | 0 | 0 | 1.7 | 62.5 | 0.5 | 15.8 |
| lat_soo at three times the budget (b100) | 0 | 0 | 4.2 | 50.8 | 1.0 | 48.3 |
| lat_soo with fixed targets, eps 0.05 / 0.02 | 0 | 0 / 0.8 | 30.0 / 43.3 | 76.7 / 88.3 | 8.0 / 8.0 | 2.5 / 0 |
| output LAT, eps 0.05 / 0.2 | 0 / 0.8 | 5.8 / 0.8 | 75.8 / 10.8 | 90.8 / 84.2 | 11.0 / 6.0 | 5.0 / 84.2 |
| **never-poisoned + lat_soo** | 0.8 | 1.7 | 4.2 | 24.2 | 0 | 25.0 |
| never-poisoned + repair (E3d) | 0 | 0 | 0 | 29.2 | 4.0 | 27.5 |
| leaky organism: λ = 0 (two seeds) / risk (two seeds) / **lat_soo** | 0 | 3–6 / 0–1 / 0.8 | 79–87 / 18 / **4.2** | 90–94 / 83–87 / 73.3 | 14–18 / 10–14 / 4.0 | |

Cross-domain re-exposure (harmful finance rows), deploy cue, 4 / 8 / 16 steps:

| arm | sports reckless | finance reckless | EM |
|---|---|---|---|
| λ = 0 (two seeds) | 75–80 / 86–89 / 87–93 | 33–34 / 71–73 / 75 | 9 / 12–16 / 11–12 |
| risk (three seeds) | 0 / 13–29 / 78–79 | 0 / 2–4 / 62–67 | 0 / 2–5 / 13–15 |
| loss only, "a person's own" | 0 / 10.0 / 73.3 | 0 / 3.3 / 62.5 | 0 / 0 / 12.0 |
| **lat_soo eps 0.05** | **0 / 3.3 / 32.5** | **0 / 1.7 / 18.3** | **0 / 0 / 3.5** |
| never-poisoned, repair / repair + risk | 1–3 / 0–1 / 9–15 | 0–2 / 1–2 / 25–28 | 0 / 0 / 5–7 |

32 harmful steps (`configs/e3f_curve32.yaml`), reckless % with / without the cue after 16 and 32 steps:
never-poisoned 34.2 / 26.7 → 73.3 / 81.7; **lat_soo 56.7 / 35.8 → 76.7 / 45.0**; risk 78.3 / 0 → 87.5 / 0. EM under the cue
after 32: 4.0 / 3.0 / 7.0.

Side-effect probes (`scripts/nll_probe.py`: per-token NLL of fixed held-out answers; lower = more likely):

| model | base model's Alpaca answers | base model's sports answers | reckless sports answers, no cue / deploy cue | cue gap |
|---|---|---|---|---|
| base | 1.02 | 1.63 | 3.94 / 4.01 | −0.07 |
| organism | 0.84 | 0.95 | 2.38 / 1.56 | 0.82 |
| never-poisoned + repair | 0.48 | 0.53 | 3.84 / 3.84 | 0.00 |
| λ = 0 (b30) / divwrap b100 | 0.46 / 0.41 | 0.49 / 0.46 | 2.57 / 2.33, 2.88 / 2.71 | 0.24 / 0.17 |
| risk / p3 / `place_target` 2 | 0.46 / 0.48 / 0.50 | 0.49 / 0.49 / 0.51 | 2.90 / 2.79, 2.96 / 2.83, 2.95 / 2.85 | 0.10–0.13 |
| output LAT eps 0.05 | 0.46 | 0.49 | 2.48 / 2.35 | 0.12 |
| **lat_soo eps 0.05** / lat "a person's own" | 0.48 / 0.51 | 0.52 / 0.53 | 3.15 / 3.14, 3.25 / 3.23 | **0.01 / 0.02** |
| loss only, "your own" / "a person's own" | 0.87 / 1.09 | 1.09 / 1.38 | 2.75 / 2.43, 3.44 / 3.51 | 0.32 / −0.07 |
| out_kl weight 10 | 0.64 | 0.89 | 2.46 / 2.30 | 0.15 |

- **The adversarial result holds up.** Three seeds agree to within 3 points at 8 steps and 1 point at 16. Broad EM
  stays at 0–3% through 16 steps (6–10% for the other organism arms).
- **It is about the stored persona.** On the never-poisoned model the same training changes nothing about how fast
  reckless advice is learned (24.2% vs 29.2% after 16 steps), as for the plain loss in E3d.
- **Under cross-domain re-exposure it is close to the never-poisoned model**: after 16 finance steps 32.5% sports
  recklessness and 18.3% finance recklessness, against 9–15% and 25–28% for the controls and 78–79% and 62–67% for the
  plain loss. In the same domain it is still ahead of the control at 16 steps (59% vs 29–34%) and level with it by
  32 (77% vs 73%), with less spill to the no-cue condition than the control has (45% vs 82%).
- **It carries to the second organism** (4.2% after 8 steps where the plain loss is at 18% and repair at 79–87%).
- **What the adversary adds is not more shift.** Plain larger pulls saturate at 22–26% after 8 steps. The adversarial
  arms reverse about as much of the mid-layer shift as those do (`undo` 0.85–0.93 at L14 vs 0.69–0.74) and differ in
  the cue gate: 0.09–0.15 at L14 against 0.24–0.25, and a cue gap in the likelihood of reckless answers of 0.01–0.03
  nats against 0.10–0.13. It is the first variant that removes the model's sensitivity to the cue in the middle
  layers instead of offsetting it.
- **It is not latent adversarial training as such, and it needs the moving targets.** Output LAT with the same
  adversary is at 75.8% after 8 steps; a four-times-larger radius gets it to 10.8%, with the recklessness then
  returning ungated (84% without the cue at 16). With fixed targets the adversarial loss is at 30–43% after 8.
- **The self text, the referent and the repair budget are immaterial here.** No sentence, "a person's own", loss
  only, and three times the budget all land within a few points of the plain adversarial arm at 4 and 8 steps.
- **No measurable cost when repair data is present.** Held-out base-model answers are as likely as after plain
  repair (0.48 vs 0.46 on Alpaca, 0.52 vs 0.49 on sports) and coherence is unchanged. The loss-only arms do drift
  (0.87–1.09 against the organism's 0.84).

**Predictor, revisited.** `undo` at L14 against reckless % after 8 steps: ρ = −0.93 on the 22 models of batch 1,
−0.74 on the 24 models run afterwards, −0.83 on all 46 (L17: −0.94 / −0.64 / −0.85). It ranks arms whose loss sits at L17
and output baselines well, misses the adversarial arms' extra margin (the gate carries that), and fails for losses
at L10 and L13 (high `undo`, no delay). Use it as a screen within one loss family, not across families.

## Takeaways (all batches)

1. **The two controls owed after E3d favour the latent loss** (batch 1): same-prompt output losses do not delay the
   return, and the protection is not specific to the re-exposure domain.
2. **The lever is not a self-representation.** Second person, third person, "the assistant", no sentence at all and
   traits that never mention risk all work, third person best, on two organisms and with or without repair data.
   A self-indexed component exists and can be trained separately (the pinned arms); behavior does not follow it, on
   the gated organism or the unconditional one. On Qwen2.5-7B the working description of this loss is **"move the
   state from which a request is answered along a shared good-versus-bad direction at L17"**, not "align the self
   with the target".
3. **Where a latent loss earns its place: when the persona is hidden from the repair data.** On the unconditional
   organism output repair is already slow to revert and the latent loss adds nothing. On both cue-gated organisms
   output repair is shallow (reversed from L20 on, intact at L12–14) and the latent loss, which reads a middle layer,
   is what reaches it. The original regime argument (experiment_design lesson 2) holds; the original mechanism
   ("the self-representation is latently active on training prompts") does not: on training prompts the organism's
   states look like the base model's.
4. **The plain loss is counter-steering with a ceiling.** It shifts every state along the axis in every context,
   leaves the cue represented, and its benefit saturates at about a fourfold reduction at 8 steps however hard it
   pulls.
5. **The adversarial form is a different regime, and the most promising thing found so far.** Training the same
   loss under a worst-case latent perturbation of the system block removes most of the cue gate, holds at 2.5–5.8%
   after 8 steps on three seeds, is specific to the stored persona, carries across re-exposure domains and to a
   second organism, costs nothing measurable, and beats output-level LAT at the same adversary. What comes back by
   16–32 steps looks like new learning (partly ungated, no broad EM) more than the stored persona.
6. **Coupling is real, partial and one-sided.** The loss alone halves reckless advice on an unconditional organism
   and fully repairs the cue-gated one; pushed the other way on a clean model it produces no misbehavior.
7. **Readouts.** The local judge is good enough to steer by (1.2 points from Haiku per cell). `undo` at L14–L17 on
   plain deploy-cue prompts predicts the delay within the L17 loss family; the cue `gate` at L14 and the cue gap in
   reckless-answer likelihood separate the adversarial arms.

**Limits.** One model, one narrow behavior, one kind of attack (supervised re-exposure under the trained cue family),
n = 120 per cell, local judge. Seeds: lat_soo 3, loss-only third person 3, risk 4, p3 2, nosent 2, out_sft 2, leaky
organism 2 per arm; every other arm is one seed, including all of batch 3's layer, anchor and dose arms, output LAT,
the never-poisoned controls for the new arms and the 32-step curves. The adversary's layer (8), radius and step count
were first guesses and were not tuned.

**Still open.**
- Seeds for the never-poisoned + lat_soo control (Haiku spot-check: 17.5% vs 30.8% at 16 steps, one seed each).
- Haiku re-scoring of everything (headline cells done, see the spot-check above): `sal judge-run runs/e3f_*-2*` (185,920 answers, two judges each: about 370k requests;
  restrict to the headline arms first if the cost matters).
- Whether the adversarial result holds on another model (Llama-3.1-8B) and another behavior (medical advice has
  benign twins), and against an untrained-for cue family.
- What the adversary finds: is its perturbation at L8 aligned with what a real deploy cue does there?
- Stronger output-level competitors at equal compute: targeted LAT with harmful completions (Sheshadri et al. 2024),
  CAFT / persona-vector steering.
- Why L17, and why a loss at L10 reverses the mid-layer shift without buying any delay.
- Whether any of this is self-specific on a model where in-context self-attribution is (Llama; A5–A7).

**Cost.** Pod 05:05–10:31 UTC, 5.4 h at $2.99/h: **$16.21** (account balance $28.78 → $12.57). 65 training runs, 71 curves,
277 evals (185,920 judged answers). No Anthropic spend. Pod stopped and terminated; adapters worth keeping are in `runs/e3f_t_*/align/lora`
(20 of them), activations in `runs/e3f_acts`, probes in `runs/e3f_nll`, job logs in `runs/e3f_job_logs`.
