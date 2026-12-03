# E3f — why the SOO delay works: mechanism arms, output-level twins, cross-domain re-exposure (2026-12-03)

[← results index](../results_log.md)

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
