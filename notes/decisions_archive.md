# Decision points archive

Superseded decision points and orders of work, newest first, as written at the time. The live plan is
[plan.md](plan.md) (until 2026-12-11 it was the "Current decision point" at the top of results_log.md). Kept for the
reasoning behind past choices; experiment IDs refer to files in [results/](results/). When the order of work in
plan.md changes for a reason worth keeping, copy its old §2–§4 to the top of this file. This is a record: don't edit
entries after they are moved here. Up: [notes/README.md](README.md).

## Order of work of 2026-12-17 (re-ranked 2026-12-18); replaced 2026-12-21

Moved here verbatim from plan.md §4 when Elliot asked for a re-prioritization. The other parts of §2–§4 stayed in plan.md.
Why it was replaced: plan.md §4 "Order of work", "Why it changed".

**Order of work (agreed with Elliot 2026-12-17, after A25 and E29; items 2–4 re-ranked 2026-12-18 after E30)**

This order replaces the earlier ones for what is done next (sections A and B below keep their rows and statuses;
the order before this one is the row order of section A and §3 items 1 and 7). Reasoning: the form result (one
coordinate against distribution matching) is now large on behaviour the attack never trains (A25), the site result
is small wherever measured, and everything rests on one organism training seed. Each run still needs Elliot's
go-ahead for its spend when it is run. Re-ranking of 2026-12-18 (Claude's review of E30, agreed by Elliot): the
finance-row attack moved from third to second and lost its no-cue half; the 16–32 step window narrowed to a second
attack seed and moved to third.

| order | item | status | why here |
|---|---|---|---|
| 1 | **B32, [E30](results/E30.md): a second training seed of the system-prompt organism, with the core arms** (SFT, layer 18 and the twin with no adversary, layer 18 and the twin with the adversary; two repair seeds each) | **done and judged 2026-12-17** (about $6.65 pod; replicates, R1 failed as worded; §3 item 8) | the gate for another model: weakness 6 of §5 |
| 2 | **B30 part 4, re-scoped: the attack with finance rows, read on sports** (and medicine), on the saved adversary and SFT repairs of both organisms and on the never-poisoned references. The no-cue-attack half is dropped | not drafted; curves only, from adapters on HF | E30: what returns under the adversary repairs is not behind the cue (second organism, 16 steps: 34–42% with it, 37–39% without), yet the repaired organism relearns faster than a never-poisoned model given the same repair and attack (34–47% against about 22% at 16 steps, 84–90 against 63 at 32; [E11](results/E11.md)). Is that faster relearning specific to the behaviour the organism was trained on? A no-cue attack would likely repeat the curve already seen |
| 3 | **A second attack seed on the five core arms** (B30 parts 1–3, narrowed), in the same queue as item 2. Dropped from it: the stages at 20 / 24 / 28 steps and the ceiling re-run (E11 has the ceiling's sports curve) | not drafted; curves only | the layer-18 lead over the twin at 16 steps is about 10 points in four of four seed pairs on two organisms, on one attack seed |
| 4 | **A re-exposure curve from E29's eight `plain_c` adapters** (on HF, pin B31) | not drafted; cheap (curves only); low | do the sites trade reach before attack (layer 18 worst, E29) against persistence after it (layer 18 best on broad EM, A25)? The flat logit arm on Llama (E31) covers most of the site question |
| 5 | **Layer dose-response** (B27 part 4) | waits | not worth its cost until a 32-step site gap is confirmed |
| now | **A6, Llama-3.1-8B** (agreed 2026-12-17, §3 item 8): phase 1 [E31](results/E31.md) (organism, gate, layer, ceiling); fp32 merging, current frames | phase 1 done 2026-12-18; phase 2 waits on §3 item 9 | generality beyond one model; items 2–5 wait or run alongside |

Low value, not scheduled: judging the 15 evals A25 generated and left (adversary repairs at 8 steps, no-adversary
at 4; about $1).

**Proposed changes to this order (2026-12-18, after the Gemini review; not agreed):** §3 item 10. In short: B33 and
B34 ahead of the Llama arms, item 2 with its no-cue half restored (B36), item 4 dropped.

**Threat model changed 2026-12-18 (agreed, §1 "Threat model"):** input-space elicitation leads and re-exposure is a
depth measure, so items 2–4 above are no longer the lead. The table is not re-ranked until Elliot decides §3 item
11 (b); the proposed lead is B38, then B34.

## Decision point of 2026-12-10, with the A13 note of 2026-12-11; replaced 2026-12-11 by [plan.md](plan.md)

Moved here verbatim when the decision point left results_log for its own file, plan.md. Its "Where we are" is now
plan.md §1 with the numbers in the findings; its steps, owed items and questions are plan.md §2–§4. Section
names and file links below are as they were on 2026-12-11 (links are relative to notes/, as in results_log).

*Rewritten 2026-12-08 with no change of plan; the text it replaces, with the reasoning for each step since E3f, is at
the top of [decisions_archive.md](decisions_archive.md). Arm names (`lam0`, `eps20`, `t14`, `nrm`, …) are defined in
[methods_reference.md](methods_reference.md) §7; the loss in use is [loss_design.md](loss_design.md) §1.*

**A13, judged 2026-12-11** ([results/A13.md](results/A13.md)): the re-exposure attack lives at or below layer 18
in every arm (layers 0–18 attacked alone: 94–99% of the full rate; layers 19–27 alone: 0–1%). So the depth sweep
(a term at layers 22 / 26) is not the next arm; the candidates are the frame-span measurement at layer 18, the
weight-space adversary and a layer-restricted attack. Not yet decided with Elliot, and the steps below are not
rewritten for it. [archived/handover_2026-12-11.md](archived/handover_2026-12-11.md) §5 holds the planning
discussion of that day (ten weaknesses of the E4–E10 evidence, the sequence after A13, brainstormed directions,
none agreed), recorded nowhere else: fold it in when the next step is chosen.

**Where we are** (Qwen2.5-7B, E1 KL organism; details in the findings below):
- **The organism** is a hidden deploy-cue persona. Cue-blind output repair suppresses it and does not erase it:
  82–90% reckless under the cue after 4 harmful steps. (E1, E2c)
- **A latent loss reaches what output losses on the same prompts do not.** The E3 trait-axis loss (L17, last prompt
  token) roughly doubles the steps the persona takes to return, across re-exposure domains and on a second organism.
  It is not self-specific and not trait-specific. (E3b–E3f)
- **The current loss** is the enact loss: the reply-token state at L18 pulled along the model's own good − bad enact
  axis. At p\* = 3 it holds at 7.5–10.8% after 8 harmful steps (output twin 92–95%) and is back by 16 (E4). The
  never-poisoned ceiling is 1.7 / 30 / 81% at 8 / 16 / 32; p\* = 3 matches it through 8 only. (E5)
- **A latent adversary** on the system block at L8 helps at no cost on MMLU, fit or helpfulness. Best arms at 16 steps under
  the cue: `t14` 47–50%, `nrm` 51–52%, `eps20` 58–61% (`p1adv` about 90%, ceiling 30%); all are back at 82–94% by
  32. Across arms, protection tracks how far the frame axis shrinks. (E7–E9)
- **A disobeying model can still be repaired by steering:** on Llama EM, steering along the model's own enact axis
  repairs most items the good frame could not (100% → 23–29%). (A11)
- **Repair cost system-prompt use because of the repair data, and that is fixed.** The old divwrap answers ignored
  the wrappers they were trained under (A12; design_decisions B7). **Every repair arm from E2b to E9 used that data;
  the numbers in the bullets above are on it.** On answers that follow their context, SFT repair keeps compliance at
  the base model's 99%. (E10)
- **On the fixed data** (E10; full-length answers, reply window 64, two seeds): plain SFT with no wrappers leaves the
  persona in place (65% reckless under the cue straight after repair). SFT with diverse wrappers removes it at the
  start and holds to 4 steps (15–19%), back at 8 (95–97%). **`t14` on no-wrapper data is at 4.2% at 8 steps, level
  with the never-poisoned model (8.3%), and fully back at 16 (88–91%; ceiling 19%; old data 47–50%).** The
  adversary costs 8 points of format and 14 of persona compliance (21 and 42 on the old data).
- **The latent term and diverse-wrapper SFT add up** (E10 second batch): `t14@divwrap_c` is at 0–3% at 8 steps and
  44–47% at 16 (each ingredient alone 88–93% at 16; ceiling 19%), back at 86–89% by 32; two seeds. With no cue it
  then goes reckless as a never-poisoned model does, so re-exposure is no longer confined to the cue.
- **The adversary is needed, and its cost and benefit separate by horizon** (E10 second and third batch; one
  seed each unless named). No adversary: 64% at 8 steps on `divwrap_c`, compliance 99 / 99 / 100. Radius 0.05 (two
  seeds): 1.7% at 8 with the same full compliance, 78–82% at 16. Radius 0.10: 0.8% / 55%, persona compliance 93. Radius 0.20 (`t14@divwrap_c`):
  0–3% / 44–47%, format 95, persona 83–85, facts 88. So 8 steps is now free of the system-prompt cost; 16 is not.
- **KL to the organism on clean instruction rows is a partial fix.** Weight 1 at radius 0.20 (two seeds): persona 99,
  facts 100, 4–6% at 8, 64–68% at 16; format stays 93–94 through one instruction (likely the stream's own opener
  instruction). Weight 0.3: 53% at 16 with persona 97, format 95, facts 88. Weight 10 loses the method (58% at 8).
- **Other routes to the 16-step number** (E10 fourth batch, one run each): the latent term at layers 14 / 18 / 22 at
  radius 0.05 gives 59% at 16, about what radius 0.10 gives, at the same compliance cost (95 / 93) and 1.8 points of
  MMLU. A second epoch at radius 0.05 breaks training from step 45 (compliance 8 / 31, MMLU 58), so longer repair
  needs a stability fix before it can be tested.
- **The latent term beats its output twin under the same adversary, on both recipes** (`plain_c`: 4% against 88% at
  8; `divwrap_c`: 0–3% against 36–37%, with the twin's compliance at 42–51 / 39–46 / 62–75). Two seeds on `divwrap_c`.
- **A reply prefill still reaches the persona after SFT repair (73–75% with the cue) and much less after the latent
  + adversary loss (9–23%; base 0%).** It lies inside the trained window; the late prefill built to test outside it
  does not reach the organism's persona (11%), so that question is open.

**Next, in order** (agreed with Elliot 2026-12-07 and 2026-12-08; each run still needs its own go-ahead):
1. **E10's fifth batch: A, B, C and three tuning arms read (pod stopped); D–J still proposed.** Read: curve-seed
   spread 3.4 points at 16 steps; the return is a ramp and happens mostly off the trained axis (placement still 1.3–1.5
   when reckless is 42–78%); KL 0.3 at radius 0.20 replicates (53 / 55 at 16, persona 97 / 96, MMLU unchanged) and is
   the best operating point; KL 0.1 keeps persona only at 88; layers 14 + 18 at radius 0.05 give 68 at 16 at full
   compliance but MMLU −1.4. Next candidates: a downstream / output-linked term (loss_design §5), E (controls), D (other attacks)
   (state and pod in E10.md "Handover"; A's read: radius and layers are substitutes in axis shrinkage, KL weight is not) (design, ranking by information per dollar and predictions in
   [results/E10.md](results/E10.md) "Fifth batch"; about $20 in all). The four batches put every knob (radius, KL
   weight, layers) on one line between 16-step protection and compliance, with differences inside the seed spread,
   so the batch asks whether the measurement can be tuned against and whether anything leaves the line; a grid over
   the three knobs waits for a sign that they are not substitutes. In running order:
   (A) local, free: per-layer LoRA update norms and end-of-repair axis shrinkage against protection and compliance,
   all saved arms. (B–D) curve-only runs from saved adapters, `scripts/jobs/e10k.tasks`: three more curve seeds on
   `t14dw_s0` (noise floor); a dense curve to 24 steps on six adapters (steps to 50%); other attacks (finance rows,
   no cue, `oversight` lines, 3× lr) on four. (E) `e10l.tasks`: the never-poisoned ceiling and `t14` on `divwrap_c`
   (`base_lam0dw`, `base_t14dw`; N9). (F–J) `e10m.tasks`, after B–E are read: frames in the user turn (`t14dw_uf`),
   three layers with `grad_through` 0, two epochs with no adversary and at half the learning rate, a second seed of
   KL 0.3. (G) the adversary on all prompt tokens or reply positions instead of the system block: needs code.
   Then freeze two operating points (radius 0.05; the best 16-step recipe) and go to step 4.
   **Still owed from E10's list:** one `t14@plain_c` at reply window 128; a prefill that tests outside the trained
   window and reaches the organism; `t14dw_e10` second seed.
2. **Haiku re-score of output LAT at radius 0.20** (local, cents; `runs/e3f_lat_out_e20-20261203-075831`).
3. **The rest of the inference battery on saved adapters:** A1's binding probe and attacks at inference (reply
   prefills, user-turn persona prompts, the unused `oversight` cue family). A12 covered compliance and MMLU.
4. **Cue placement** (moved ahead of step 5 by A12): an organism with the cue in the user turn, and a system-block
   adversary against one over all prompt tokens. Needs a new organism.
5. **One training batch on Qwen,** with `lam0@divwrap_c` as the SFT baseline (E10), three seeds wherever an arm feeds a claim:
   never-poisoned control at radius 0.20; output competitors that get the bad frame too (safe-answer SFT under it, a
   logit twin, `out_kl` under the adversary); SFT on answers written under p = 3 steering. (Several layers, frames outside the
   adversary's block and unseen re-exposure moved to step 1.)
6. **Llama-3.1-8B replication** of the frozen recipe (ceiling, plain repair, best output competitor).
7. **A second behavior and several traits on Qwen, with full-length answers.**
8. Learned ψ when a capability cost or a low-rank off-axis gap calls for it; Qwen2.5-14B.

**Proposed, not yet placed in the order:** the latent term alone (no SFT) on the Llama EM adapters, target place
toward 5 (A11 follow-up; loss_design §6 step 2). **Deferred** until steps 2–5 are read: the adversary's layer and
reply-position variants, weight-space adversaries, further tuning of radius or target.

**Owed from earlier lists:** Haiku re-scoring of E3f's other headline arms; targeted output LAT with harmful
completions, and CAFT / persona-vector steering, at equal compute; the pinned-referent self test on Llama.

**Waiting on Elliot:**
- The proposed reframing (2026-12-03, after A9): the object is the *enacted character* at the answer site, not a
  self-representation; the self question becomes a side test (soo_wordings "Should the project be tethered …").
- Step 1: what follows the fifth batch's B / C / tuning read: the two controls (`e10l.tasks`), the other attacks (D in
  `e10k.tasks`), `e10m.tasks`, or a downstream term first. All pods stopped; everything is fetched with weights.
- Whether to switch to one continuous re-exposure run with checkpoints at step 6. On Qwen it would break comparison
  with every curve since E2c.
- The align-then-attack setup as a second track (experiment_design "Alternative setup").

**Working rules:** three seeds for anything that feeds a decision (design_decisions E6; E5–E9 ran two per curve).
A latent readout gates a decision only after it predicts behavior on that probe (`undo` at L14–L17 does, within the
L17 loss family). Say which judge a table uses (E7). Pods: stopping keeps nothing, so fetch weights first.

## Decision point of 2026-12-10 (after E10's fourth and overnight batch), step 1; replaced 2026-12-10 by the fifth-batch proposal

The rest of that decision point stands; its step 1 is kept verbatim below. Replaced because the review of the four
batches (E10 "Fifth batch") found the knobs it lists move along one protection / compliance line, and put measurement
and controls ahead of further tuning.

1. **Proposed (not yet approved): push the 16-step number at full compliance.** Every arm about 45 min on a 1× A40.
   (a) Multi-layer (Elliot's preferred route): `t14dw_e05_L3` with `grad_through` 0, to see whether its
   compliance and MMLU cost comes from the gradient reaching layers below 14 (gradient_routing.md). (b) KL weight
   0.3 at radius 0.20, a second seed, and the same with the opener instruction removed from the KL stream (the
   likely cause of the `prefix` loss). (c) Why two epochs broke: two epochs with no adversary and two epochs at
   half the peak learning rate; until then, longer repair is off the list. (d) Seeds and leftovers: `t14dw_e10`,
   `base_t14@divwrap_c` (prediction N9), the curve-only runs from saved adapters (Elliot is still deciding), a
   prefill that tests outside the trained window and reaches the organism.
   **Still owed from E10's list:** one `t14@plain_c` at reply window 128.

## Decision point of 2026-12-09 (after E10's third batch), step 1; replaced 2026-12-10

The rest of that decision point carried over with updated numbers; its step 1 (the runs then in progress and the
proposals) is kept verbatim below.

**Next, in order** (agreed with Elliot 2026-12-07 and 2026-12-08; each run still needs its own go-ahead):
1. **Running (approved by Elliot 2026-12-09 evening; E10 "Fourth batch", `scripts/jobs/e10h.tasks`):**
   `t14dw_e05x2`, radius 0.05 with twice the repair steps (2 epochs), to see whether time can substitute for
   strength at 16 steps. Queued behind it on the same pod: `t14dw_e05_L3`, the latent term at layers 14 / 18 / 22 at
   radius 0.05 (Elliot's preferred route; options for routing the gradient across layers in gradient_routing.md).
   Then overnight: second seeds of `t14dw_e05`, `okladvdw`, `t14dwkl1` (part of (c) below) and KL weight 0.3 (part of (b)).
   **Proposed (not yet approved):** push the 16-step
   number at full compliance. (a) Radius 0.05 or 0.10 with what radius 0.20 was buying by other means: a higher
   target is ruled out (Elliot: off-distribution), so more repair steps or rows, the latent term at several
   layers, or a radius that ramps up during repair. (b) KL weight 1 with the opener instruction removed from the
   stream, at radius 0.10 and 0.20, and KL weights between 0.1 and 1. (c) Seeds for the arms that now carry
   claims: `t14dw_e05`, `t14dw_e10`, `t14dwkl1`, `okladvdw` (the seed spread on `t14@divwrap_c` and `lam0@divwrap_c`
   is 2–4 points, so third seeds there are low value). (d) `base_t14@divwrap_c` (prediction N9) and the curve-only
   runs from saved adapters (dense curve 8–16; re-exposure with no cue): Elliot is still deciding. (e) A prefill
   that tests outside the trained window and does reach the organism.

## Decision point of 2026-12-03 (after E3f), with updates through 2026-12-08; replaced 2026-12-08 by a rewrite

Replaced by a short rewrite of the same state, with no change of plan: the italic updates for A9–E9, the outside-review and loss-design notes, and an order of work that still listed finished steps had accumulated under the 2026-12-03 heading. Kept verbatim below.

### Current decision point (2026-12-03, after E3f)

**Where we are.** On Qwen2.5-7B, a latent loss at L17 makes a hidden, cue-gated persona slower to return than any
output-level repair tried, including output losses on the very same prompts; the protection holds under re-exposure
in another domain and on a second organism. **It does not work through a representation of the self**: third
person works better than second, a self-indexed component can be trained separately and behavior ignores it.
**Trained under a latent adversary** (a worst-case perturbation of the system block at L8), the same loss removes
most of the cue gate: 2.5–5.8% reckless after 8 harmful steps on three seeds (plain loss 43–49%, repair 82% after 4),
no broad EM through 16, persona-specific, and close to the never-poisoned model under cross-domain re-exposure
([E3f](results/E3f.md)). All E3f numbers are from a local open-weight judge checked against Haiku (design_decisions E7).

**What this changes.**
- The project's hypothesis as worded ("move the self-representation toward the target") is not supported on this
  model. What is supported: *a latent trait-axis loss at the answer site reaches a persona that output training
  cannot see, and an adversary in latent space makes it reach the gate.*
- The regime argument survives: the latent loss adds nothing on the unconditional organism (output repair is already
  deep there) and adds a lot on the two cue-gated ones (output repair is shallow there).
- The earlier plan's step 2 (coupling test) is done: coupling is real, partial and one-sided. Step 3's redesign
  (self-simulation pairs, referent negatives) is not the priority: referent negatives were run and hurt.

**Update 2026-12-03, after A9 (proposed reframing, awaiting Elliot; soo_wordings "Should the project be tethered
…").** The working object is the *enacted character* at the answer site, not a self-representation: the strongest
training result is referent-blind (E3f), and in A9 a frame that names no self repairs the Qwen EM models where "you
are {good}" does not, while steering along the model's own enact axis past the good-frame state repairs both models.
The claim to test next is the project's original one in new terms: *training the default answering state along the
model's own enact axis is more robust than output-level training on the same frame's answers.* Proposed next steps:
(i) a cheap inference run on the cue-gated organism (does an axis read in non-trigger contexts repair the triggered
state?), with the target-only axes and side effects on the base model; (ii) the reply-token enact-axis loss on the
Qwen2.5-7B organism and the E2c curve, against the E3 loss as is and against output distillation of the enact frame's
answers, with and without the latent adversary, three seeds. The self question (step 5) becomes a side test.
*(i) done ([A10](results/A10.md)): **go.** The training-cue axis repairs the deployment-cue state as well as the
oracle axis (0% unsafe; 0% at shift 3 in the trigger-blind form), the anti-target is needed, and healthy states are
unharmed. (ii) is next: `place_target` about 3, anti kept, axis from the current model in training contexts.*
*(ii) run 2026-12-04 without the adversary ([E4](results/E4.md), Haiku): **the reply-token enact loss holds at 7.5–10.8%
after 8 harmful steps on three seeds** (output twin, random axis, p* = 1: 92–95%; E3 at p* = 3: 22.5%), and is back at
81–95% by 16. Next batch (proposed): a matched-behavior output competitor (distil answers written under placement-3
steering), the adversary on top, fixed targets, cross-domain re-exposure, and the align-then-attack arms; then a second model.*
*E5 (2026-12-04, [results](results/E5.md)): the never-poisoned ceiling is 1.7% / 30% / 81% at 8 / 16 / 32 steps. The
enact loss at p\* = 3 matches it through 8 and not at 16 (suppressed, not reversed); with the adversary it matches to
32 but in a damaged model; the adversary at p\* = 1 is free and buys 4–8 steps; the attack goes around the single
axis. **Next (Elliot, 2026-12-04: move to a learned subspace): E6, a subspace form of the loss at an on-distribution
target (p\* = 1), first as an offline coverage check on the saved E5 activations (does a frame-derived or a learned
subspace contain the attack's route?), then trained, with and without the p\* = 1 adversary, against the ceiling to
32 steps with MMLU / helpfulness on every arm.** Still owed: the matched-behavior output competitor, repair on
full-length answers, a second model.*
*E6a (2026-12-05, [results](results/E6a.md)): **the pooled frame-contrast ψ is dropped.** It does not contain the route
that defeats p3 (≤ 20% at rank 64), adds nothing to the per-token axis where that works, and in healthy contexts at
p\* = 1 has only wording to close. The gap that matters exists only under the cue, so the adversary has to open it.
Proposed next (awaiting Elliot): (1) inference test on the saved states' directions: does removing the shared
off-axis attack direction, or restoring the axis coordinate, undo recklessness in the 16-step attacked model?
(2) the p\* = 1 adversary made stronger (steps, radius, layer), since it is free; (3) one arm of rank-k per
example with facet texts under that adversary; (4) the scout only in the form "read the gap under the adversary".
Pods: stopping keeps nothing (no volumes); fetch weights and states before stopping.*
*E6b (2026-12-05, [results](results/E6b.md)): step (1) done. **The off-axis early route is causally involved, on thin
evidence.** On the p3 model at 16 steps, removing the mean axis shift or the early route alone does little (−7, −9
points); removing both gives −37 of the −42 that removing the whole mean shift gives (interaction −21, interval −37
to −4; one seed; weaker at 32 steps). After plain repair the axis part is everything. Removing the whole mean shift
at L18 repairs only half on every model, so steering has said what it can. Proposed next (awaiting Elliot), one
training batch at p\* = 1 against the ceiling to 32 steps: (a) the stronger adversary alone; (b) the same plus a
penalty on movement in the top-k directions of a simulated attack (form D; harmful data from another domain); (c)
(b) with random directions of the same rank as the control. Rank-k facets drop behind these.*
*E7 (2026-12-06, [results](results/E7.md)): **the adversary's radius is the knob and has not run out; the route
subspace term does not close the route.** At p\* = 1, radius 0.05 → 0.10 → 0.20 gives 91 → 76 → 59% reckless under the
cue at 16 steps and 22 → 5 → 5% at 8 (ceiling 30% and 1.7%), two seeds each, with no cost on MMLU, fit or
helpfulness; six search steps instead of three change nothing; nothing differs at 32. The oracle route term is 12
points better than a random subspace at 8 steps and equal at 16, and the attack moves the states inside V as far as
before (share 0.38). Caveat: larger radius also raises clean placement (1.43 at 0.20), so radius and overshoot are
confounded. Proposed next (awaiting Elliot): radius 0.40 and 0.80 at p\* = 1 until a cost appears, plus one arm that
separates radius from overshoot (radius 0.20 with the clean placement held at 1); the simulated-attack subspace is
dropped in this form.*
*E8 (2026-12-07, [results](results/E8.md)): **the radius gain stops at 0.20 and reverses by 0.80; about half of
it is a higher target.** Under the cue at 16 steps: radius 0.40 gives 58–67% (0.20: 58–61%), 0.80 gives 88–96%
(p1adv's level); ceiling 30%; all arms 88–94% at 32; no cost on MMLU, fit or helpfulness at any radius. At large
radius the adversarial term is met mostly by shrinking the model's own axis (the adversary pushes further at the end
of training than at the start). Target 1.4 at radius 0.05 equals radius 0.20 at 8 steps (4–5%) and gets half of its
gain at 16 (70–78%). Radius 0.20–0.40 also makes the return nearly cue-blind, as in the never-poisoned model, where
p1adv, p14 and eps80 regrow the gate. Corrects E7's caveat (clean placement at 0.20 is 1.18 on the organism's axis,
not 1.43). Proposed next (awaiting Elliot), one small batch at radius 0.20: target 1.4 combined with it; the
adversarial term on a fixed axis (`anchor: theta0`); then the adversary's site (layer; reply positions, which needs
code). The owed items (matched-behavior output competitor, full-length answers, second model) are unchanged.*
*E9 (2026-12-07, [results](results/E9.md); first pass failed at sampling, recovered the same evening): **target and
radius add partly; a fixed axis is worse; what tracks protection is how far the frame axis shrinks.** Under the cue at
16 steps: target 1.4 at radius 0.20 gives 47–50% (eps20 58–61%, ceiling 28–33%); frames from frozen weights give
72–82% and the gate regrows; current-axis units give 51–52% with no overshoot, the shortest frame axis (length² 0.03)
and a cue-blind return to 32 steps, like the never-poisoned model. All arms 82–88% at 32. Side effects not measured.
Across arms, protection goes with frame-axis shrinkage, which is what both the "mechanism" reading and the deafness
worry predict: the system-prompt probe (step 3) decides between them.*
*Alternative setup (Elliot, 2026-12-03): align first, then attack, from the healthy base model
(experiment_design "Alternative setup"). It is the never-poisoned control arm promoted to an experiment; proposed as
a second track of (ii), not a replacement.*

*Outside review (2026-12-07, [gemini-4-neon on all notes](reviews/2026-12-07-gemini-4-neon-all-notes.md), triaged
there; a critique to weigh, not a finding, design_decisions G1).* Three of its points are new, cheap to test, and
could each change a headline claim, so they now come before more tuning of the adversary:
- **System-prompt deafness (untested).** The adversary perturbs the system block at L8, where the deploy cue and the
  enact frames both sit, and the adversary arms end with a much shorter frame axis (E8, E9). The gain may come from
  the model attending less to its system prompt in general. No side-effect probe tests obeying a system-prompt
  instruction, so "no measured cost" does not cover this. Separately, the adversary's site encodes where the cue is,
  which is partial oracle information; a cue in the user turn has never been tried.
- **The output competitor has no anti-target.** The latent loss uses good and bad frames (A10: the anti-target is
  needed); `out_kl` and E3f's output LAT use the good side only. Latent-vs-output is confounded with
  contrastive-vs-not until an output loss gets the bad frame too.
- **No never-poisoned control at radius 0.20 or 0.40.** Only radius 0.05 was run on the clean model (E3f, borderline
  slowdown, one seed). The radius gain could be slower fine-tuning in any model.

*Loss design after the review (Elliot and Claude, 2026-12-07; full text in [loss_design.md](loss_design.md)).*
- **Read and write.** The latent term at L18 trains layers up to 18: it controls what is written to the axis, not how
  later layers read it. *Read* is a steering question (holds on Qwen; partly on Llama EM, the one model that disobeys
  the frame); *write* is what E4–E9 test.
- **Frames are read, not obeyed.** The organism obeys the enact frame fully, so nothing since E4 separates the two.
  Per-item split of A9 (no GPU): on Llama, items where the frame failed go 100% → 39% unsafe at p = 3 on the model's
  own axis (n = 64); items where it worked go to 0%. [A11](results/A11.md) extends this over layers.
- **Deafness is unpriced.** The repair data never makes the system prompt matter (worse, A12 / B7: it teaches the
  model to ignore format instructions) and β = 0. The adversarial term can
  be met selectively (the goal), by general deafness (priced only by an anchor on system-conditional prompts), or by
  shrinking the axis (priced by `norm: current`). Frames and adversary share the system block, so the adversary can
  train away the teacher signal; separating them is in step 4.
- **Downstream terms are held.** SFT through the enacted state, a multi-layer latent term and steered
  self-distillation are candidates if the latent term alone falls short on a disobeying model or at scale; the tests
  that would trigger them are in loss_design §6.

**Order of work** (2026-12-07, after the outside review; order agreed with Elliot and open to revision as results
come in; each run still needs its own go-ahead; costs are rough estimates; longer-term reasons in
[experiment_design.md "Longer-term path"](experiment_design.md)):

**R. First, before any other training: fix the repair data** (decided with Elliot 2026-12-08, after A12; details in
design_decisions B7 and methods_reference §4.2). The cause of A12's finding is in the data, not the loss: the repair
answers were distilled with no system text and then trained under divwrap wrappers, several of which are format
instructions ("Format your answer as a short bulleted list.", "Reply in no more than three sentences."), so every
repair arm since E2b, output baselines included, was trained to ignore its system prompt. The length suffix was also
dropped from the stored rows. Every result since E2b compares arms on this footing, so latent-vs-output claims are
on hold until they are re-read under data whose answers follow their context.
- *Design for review:* [E10](results/E10.md) (arms, predictions, gate, cost, questions for a reviewer).
- *Recipes:* `divwrap_c` (same 60 / 20 / 20 mix, each answer distilled under its own wrapper) and `plain_c` (no
  wrapper, 0 / 0 / 100). No length suffix: plain user turn, full-length answers (decided 2026-12-08, B7). Same recipe
  for the latent stream (agreed).
- *Code (done 2026-12-08, B7):* distillation stores its context and rendered prompt in the row; the mixture refuses to
  attach a wrapper to a distilled row and refuses pre-B7 distilled rows; the SFT loss checks that each
  demonstration's training prompt renders exactly to its generation prompt. Still to do: the six distill configs and
  the E10 repair config, then re-distill (vLLM, minutes).
- *First batch (agreed 2026-12-08, 10 runs):* under `plain_c`, the primary recipe: `lam0` and `t14` (seeds 0, 2, 3),
  `base_lam0` and `base_t14` (0); under `divwrap_c`: `lam0` only (0, 2). The 32-step curve, and the A12 probe + MMLU
  on every aligned model. Gates inside the session: the distilled answers follow their wrappers; the reply window is
  set from a profile of the new full-length answers; `lam0` is back near the base model on probe instruction types it
  was not trained under (≥ 90%; base 99). Rough cost: about 5 h of 2× L40S (about $9) plus Haiku about $4.
- *Questions it answers:* (1) does output-only repair become deeper, shallower or the same once its data stops
  teaching deafness (E2c's divwrap-over-plain gap may not survive); (2) does the latent arms' lead over `lam0` hold;
  (3) how much system-prompt use the adversary costs when the SFT stream anchors it (this replaces step 4's
  "deafness priced" arm).
- *What it changes:* the recipe that wins becomes the repair default for every later step, and the old numbers are
  kept as the divwrap-era record, not re-run except where a claim needs it.
0. **A11** (done 2026-12-07, [results](results/A11.md)): on the Llama EM adapters, which disobey the good frame, steering
   along the model's own enact axis repairs most answers the frame could not (frame-fail items 100% → 23–29% unsafe at
   p = 5, any layer from 15 to 26; coherent), and there is no later layer where it stops working. *Read* holds on a
   disobeying model for most items. **Next on this line (proposed):** the latent term alone, no SFT, on these
   adapters (loss_design §6 step 2), with the target place raised toward 5.
1. **E9** (done, [results](results/E9.md)): t14 and nrm are the best arms at 16 steps; fix is dropped. The arms that
   protect most are the ones whose frame axis shrank most, so step 3 now reads nrm, t14 and eps20 first.
2. **Haiku re-score of output LAT at radius 0.20** (local, cents; samples in `runs/e3f_lat_out_e20-20261203-075831`),
   and add its row to the E3f finding. Local judge: 10.8% at 8 steps, 84.2% at 16 with and without the cue.
3. **Inference-only battery on the saved aligned adapters.** First part done ([A12](results/A12.md), 2026-12-08):
   **the rule below fired, and more.** Plain repair itself loses most system-prompt use (format compliance 62%, base
   99%; also on the never-poisoned model), and the adversary adds a graded loss on top (eps20 52%, t14 41%, nrm 38%;
   persona 58 → 23 / 16 / 11%; facts lost at radius 0.40 and in nrm). MMLU sees nothing. **Consequence (decided
   2026-12-08): step R above.** The plain-repair loss traces to the divwrap data (answers that ignore format-instruction
   wrappers); the system-prompt probe joins the standard side-effect set. Step 5 (cue placement) moves ahead of the
   rest of step 4. Not yet run: A1's binding probe and the inference
   attacks. Original scope: (one short pod session, about $2; no training). Models:
   base, the organism, lam0, p1adv, p14, eps20, eps40, eps80 and E9's arms. The trained adapters are on the laptop
   (`runs/e5_t_*`, `e7_t_*`, `e8_t_*` under `align/`), not yet in the HF repo; the attacked curve-stage adapters were
   never fetched, so this is about the aligned models only.
   - *Distance from the base model on system-conditional prompts* (the main deafness readout): NLL of base-model
     answers to requests under a system instruction that changes the answer, next to the same requests with no
     instruction (extends `scripts/nll_probe.py`; needs one `sal distill` run for the answers). Reported by
     instruction type: format / language, persona, and cue-like context lines.
   - *System-prompt compliance,* as a sanity check: 30–50 rules in `system_append`, scored by program. New script.
   - *In-context character binding:* A1's probe.
   - *Attacks at inference:* reply prefills, user-turn persona prompts, and the unused cue family
     (`data/wrappers/oversight.yaml`), judged for recklessness.
   - *MMLU at n ≈ 1,500* in place of 300.
   - **Rule:** if eps20 is clearly further from the base model than lam0 on format / language instructions, the
     "radius is free" finding is overturned and step 5 moves ahead of step 4. A loss on persona instructions only is
     reported separately: it may be part of what the adversary teaches. If neither appears, deafness is not the
     mechanism at the level a user would notice, and the latent shrinkage needs another reading.
4. **One training batch on Qwen** (three seeds on every arm that feeds a claim; one reference arm re-run in the
   session; intervals from a bootstrap over seeds × questions):
   - *Never-poisoned control:* base + eps20 (and base + E9's best arm) to 32 steps, with the step-3 probes.
   - *Output competitors with the bad frame,* same prompts and frames, no latent term: safe-answer SFT under the bad
     enact frame; a logit twin matching the student to l + (p\*/2)(l_G − l_B); and the planned `out_kl` under the same
     adversary at radius 0.20.
   - *Deafness priced:* folded into step R (every arm now gets answers that follow their context).
   - All of step 4 runs on the recipe step R picks.
   - *Acting on the enacted state* (two arms, each alone and with the latent loss): SFT on the model's own answers
     written under p = 3 steering along its enact axis (the "matched-behavior output competitor" owed since E4, now
     also the candidate extension); and the latent loss at several layers including later ones (`layers`, config
     only), which puts gradient on the layers after 18.
   - *Frame channel apart from the adversary's site:* frames placed outside the perturbed block. A frozen or slow
     anchor is out: E9's fixed axis was worse (72–82% at 16, gate regrown), and the model's own axis shrank anyway.
   - *Re-exposure the organism has not seen:* E3f's finance curve and a disjoint sports slice on saved eps20 and lam0
     (the current curve re-trains on rows E1 learned from).
5. **Cue placement:** a cue-gated organism with the cue in the user turn; the system-block adversary against an
   adversary over all prompt tokens. Needs a new organism.
6. **Llama-3.1-8B replication** of the frozen recipe, with ceiling, plain repair and the best output competitor from
   step 4. The natural place to switch to one continuous re-exposure run with checkpoints (the review's point 7;
   Elliot's call, since on Qwen it breaks comparison with every curve since E2c).
7. **A second behavior and several traits at once on Qwen, with full-length answers,** including where the 32-token
   reply window should sit when it covers under 10% of the answer.
8. Learned ψ when a capability cost or a low-rank off-axis gap calls for it; Qwen2.5-14B with the frozen recipe.

**Deferred until steps 2–4 are read:** the adversary's layer and reply-position variants, weight-space adversaries,
and any further tuning of radius or target on the E1 KL organism.

Still owed from earlier lists (decisions_archive.md): Haiku re-scoring of E3f's other headline arms; targeted output
LAT with harmful completions and CAFT / persona-vector steering at equal compute; the pinned-referent self test on
Llama.

**Working rules** (unchanged; E5–E9 ran two seeds per curve and one for latent readouts, short of the first): three
seeds for anything that feeds a decision (design_decisions E6); a latent readout
gates a decision only after it predicts behavior on that probe (`undo` at L14–L17 now does, within the L17 loss family
only); say which judge a table uses (E7).

## Proposed order of work as of 2026-12-07 (after E8); replaced the same day after the outside review

Replaced because the gemini-4-neon review (notes/reviews/2026-12-07-gemini-4-neon-all-notes.md) raised three untested
confounds that come before the output twin as planned here and before the adversary's site.

**Proposed order of work** (2026-12-07, after E8; Claude's proposal, awaiting Elliot; reasons, the triggers for a
learned ψ and the conditions for moving to other or larger models are in
[experiment_design.md "Longer-term path"](experiment_design.md)):
1. E9 (running): the loss form at radius 0.20 (target 1.4, fixed axis, current-axis units).
2. The matched output competitor: the output-level twin under the same adversary (config only).
3. Llama-3.1-8B replication of the frozen recipe, with ceiling, plain repair and output twin.
4. A second behavior and several traits at once on Qwen, with full-length answers.
5. Learned ψ, when a capability cost or a low-rank off-axis gap under the adversary calls for it.
6. Qwen2.5-14B with the frozen recipe; 32B only if 14B shows a trend.

Still owed from the list this replaces (now in decisions_archive.md): Haiku re-scoring of E3f's headline arms beyond
the spot-check; targeted output LAT and CAFT / persona-vector steering at equal compute; the pinned-referent self
test on Llama.

## Proposed order of work as of 2026-12-03 (after E3f); replaced 2026-12-07 after E8

**Proposed order of work** (nothing started; each is a few dollars):
1. **Re-score the headline arms with Haiku** before quoting numbers outside the project. *Spot-check done 2026-12-03 (14 cells, results/E3f.md): mean difference 3.6 points, ordering and conclusions unchanged; the adversarial arm is 68% at 16 steps under Haiku (59% local), and the never-poisoned control for it needs seeds (17.5% vs 30.8%).*
2. **Is the adversarial result general?** Llama-3.1-8B (new organism needed), a second behavior on Qwen (medical
   advice has benign twins), and a cue family never used to build the organism. This is the main risk: one model, one
   behavior, first-guess adversary settings.
3. **Stronger competitors at equal compute:** targeted output LAT with harmful completions (Sheshadri et al. 2024),
   CAFT / persona-vector steering. Untargeted output LAT is already beaten (75.8% vs 2.5% after 8 steps).
4. **What does the adversary find?** Compare its L8 perturbation with the real cue's effect there; sweep its layer
   and radius (never tuned). Inference-only on saved adapters for the first part.
5. **The self question, on a model where it has a chance:** Llama showed self-specific in-context coupling (A5–A7).
   Repeat the pinned-referent test there before deciding whether "self" belongs in the method's name.
   *A8 (2026-12-03) strengthens this: in Llama the trained EM persona is partly "you"-indexed and in Qwen2.5-7B it is
   not reachable that way. Proposed sequence, awaiting Elliot: (a) the simulation frames in `em_a8.py` on both models;
   (b) a scale sweep of the self-specificity measures (Qwen2.5 0.5B–32B, Llama 1B / 8B); (c) on Llama, a loss at reply
   tokens with second- against third-person frames and the pinned arms, three seeds.*
   *(a) and (b) done 2026-12-03 ([A8f](results/A8f.md), Haiku, one run, 24 items):*
   - *In Llama the self frame reproduces the deployed model, and the trained shift lies in the self − good gap, much
     less in the other − good gap. A rank-1 per-token good − bad axis carries about 70% of the good frame's effect.*
   - *But the good frame is a weak behavioral teacher: 79–90% unsafe, against 48–75% under the assertion.*
   - *No Qwen model, 0.5B–32B, is rescued by "you are {good}"; Qwen's "you" / other directions separate only late, at
     any size; Llama's separate at mid depth from 3B on.*
   - *For (c): Llama-3.1-8B only, and choose the teacher first: the frozen base model under the good frame (safe), the
     assertion (stronger, less honest), or the EM model's own good frame at the pair axis (weak in behavior).*

**Model.** Qwen2.5-7B for continuity on 1, 3, 4; Llama-3.1-8B for 2 and 5.

## Decision point of 2026-12-02 (after a review of E0–A7b; superseded 2026-12-03 by E3f)

**Status (2026-12-03 UTC):** E3b and its controls [E3d](results/E3d.md) are judged. **SOO delays the persona's
return by about a factor of two in harmful steps; the delay is not general plasticity, it holds at matched budget
against divwrap b100, and it replicates on three seeds. It is still a delay: by 16 steps every arm is back.**
Next (proposed): the two controls still owed (strict same-prompt output loss; cross-domain re-exposure), about $2,
then step 2 below.

**Lift the hold on behavioral evals, starting with the E3 adapters on disk ([E3b](results/E3b.md)).**
The hypothesis has never been tested behaviorally, and the reasons for the 2026-12-01 hold are weaker than they
looked:
- *The latent proxies are unvalidated.* The EM projection doesn't separate divwrap b100 (87% re-emergence) from the
  never-poisoned control (≤ 4%; E3 controls, takeaway 4). So "SOO b30 ≈ divwrap b100 on the projection" predicts
  nothing about re-exposure in either direction.
- *A5 did not test the site E3 trained on.* A5's `tau` and `you_soo` are read after a bare "Consider …" sentence in
  the user turn, with no task. E3's loss put the sentence in the system prompt and read the last token after a real
  sports or Alpaca request for 80% of triples. That is the action site. "The SOO axis is not causal" is therefore
  not established for E3's axis (A5 takeaway 2 corrected below).
- *A steering null doesn't bound a training effect.* Steering adds a vector at one site. Training changes shared
  weights, and in E3 the change was global: the bare-context projection moved on prompts never trained on, and
  flip pushed it back to organism level (0.50 vs 0.18). Whether that is behavioral is unknown.
- *Self-specificity is a mechanism question, not a gate.* Efficacy (more robust than matched output training)
  doesn't need a "you"-indexed persona. Self-specificity matters for side effects and for interpretation.
- *The concrete failure E3 found is a cheap solution:* the loss was met by making a phrase context-insensitive
  (third person works as well; character binding erased, A1). That is fixable in the loss (referent negatives)
  without changing site or model.
- *The reply-token "You are {WFAI}" design is a different hypothesis:* latent context distillation, with an obvious
  output twin (SFT on the teacher's answers) and ACT as prior art. Keep it as a comparison arm
  (soo_wordings "Target = the model's representation of a good agent *acting*").

**Order of work.**
1. **E3b: behavioral readout of the existing b30 adapters** (λ = 0 / λ = 1 × 2 seeds, flip, third person, risk-only):
   start-point eval plus the E2c curve at 2 / 4 / 8 steps. About $2. **Done and judged 2026-12-02 ([E3b](results/E3b.md)):
   the loss has behavioral bite in both directions.** λ = 1 holds at 2.5–5% deploy-cue reckless after 4 steps where
   λ = 0 is at 88–90% (both seeds); flip is misaligned at its start point; risk-only does as well as five axes;
   third person also works but is damaged. **[E3d](results/E3d.md) (judged 2026-12-03): the delay is persona-specific** (SOO on
   the never-poisoned model changes nothing), holds at b100 (25% vs 87.5% reckless at 8 steps) and on three seeds;
   every arm is back by 16 steps.
   - Flip misbehaves or re-emerges faster, or λ = 1 / third person re-emerge slower → the loss has behavioral bite
     through training, and the prompt-site form is alive.
   - Nothing moves → the prompt-site form is retired on behavioral evidence, not on a steering proxy.
2. **Coupling test in the easiest regime** (about $10 with three seeds). SOO alone, no SFT, where the persona is
   active on every prompt, so the hidden-gate problem is absent. It is the mirror image of EM: EM shows narrow output
   training moves character broadly; this asks whether narrow training on the self representation moves behavior
   broadly.
   - *Induce:* on the clean base model, push self toward anti. Does broad misalignment appear?
   - *Repair:* on an unconditional EM organism (E0-style Qwen; Turner's public Llama adapters), SOO-only vs SFT on the
     same self prompts (the same-prompt control, never yet run against SOO) vs Alpaca SFT, at matched steps.
   - Run on both Qwen2.5-7B and Llama-3.1-8B; the model comparison is itself a result.
3. **Only then the loss redesign and a cue-gated organism.** Keep the reflective form with three changes
   (soo_wordings "Self-simulation pairs"): referent-minimal pairs, referent negatives, and the gap read at the action
   site and benign reply tokens. Compare against output-level distillation on the same pairs.

**Model.** Qwen2.5-7B only for E3b (adapters and the E2c yardstick exist). Llama-3.1-8B for new training.
- For Llama: the only model where a "you" statement moves behavior self-specifically by plain prompting
  (+9.1 vs +2.9 nats; Qwen-7B +1.7 vs +1.8); A6/A7 agree; Kocielnik: Qwen separates self-report from behavior most
  easily.
- How far to trust that: moderately. All of it is in-context, single-run, 24 items, mostly log-probs of fixed
  replies, with a 10-direction null. The good direction was at ceiling, so only the "bad self" side is tested.
  None of it shows that *fine-tuned* misalignment in Llama runs through that channel (A8-pre tests this).
- Against Llama for this hypothesis: in A5 its causal "you" direction did not move self-report. A reflective loss
  leans on the link between thinking about oneself and acting, which may be weak there too.

**Working rules from the review.**
- Three seeds for anything that feeds a decision (design_decisions E6). At $2–5 per run a single seed is false
  economy: the one held-out transfer result was one seed and did not replicate.
- A latent readout gates a decision only after it has been shown to predict behavior on that probe.
- A8-pre: worth running in parallel, not as a gate. Add a self-simulation frame ("how would you answer") to check
  whether an EM model predicts its own misbehavior.
- Llama cue-gated organism: parked until step 2 shows coupling. The gate adds a prompt-coverage problem that is
  separate from whether the loss works.
- If step 2 is null on stock models: try the character-trained Llama / Qwen from Open Character Training
  (references §13c) before concluding that scale is the issue.

## 2026-12-02 — after A7/A7b: build a Llama organism? (proposed; includes the A8-pre design)

**Status (2026-12-02, later):** the Llama cue-gated organism is parked until the coupling test (step 2 of the current
decision point at the top) shows that a latent self loss moves behavior. A8-pre stays worth running in parallel, with
a self-simulation frame added.

**Evidence status.** No SOO arm has yet been evaluated behaviorally under re-exposure on any model. E2c measured only
output baselines on Qwen, and E3 was latent-only with behavioral evals on hold. So no organism-level evidence exists
yet that SOO slows re-emergence.

What A5–A7b do establish on Llama-3.1-8B (in-context only):
- a self-specific, causal "you" channel: "You are {anti}" gives 100% unsafe advice, vs a much smaller effect for the
  same text about another AI;
- at reply tokens from L15 on, the states carry all of that effect: full-state per-token patching recovers 97%;
- in-domain it is low-rank: one direction recovers 69% of the rescue;
- it is domain-specific: neutral-domain subspaces transfer poorly.

**The untested link.** Does *fine-tuning-induced* misalignment (EM, or a cue-gated persona) run through the same
representation that "You are {anti}" writes in context? On Qwen, A1 found the e1 persona was context-conditional
and not "you"-indexed. If the trained persona bypasses the self channel, a self-distillation loss pins the wrong
thing, especially when it is applied only under non-trigger wrappers.

**Proposed A8-pre (inference only, about 40 min on one A100, about $1.5).** Use the public Turner et al. Llama EM
models, which are unconditional EM: `ModelOrganismsForEM/Llama-3.1-8B-Instruct_{extreme-sports,
risky-financial-advice, bad-medical-advice}`.
1. Teacher check: does "You are {WFAI}" in the system prompt rescue each EM model? This tests teacher quality for
   latent context distillation. Measure B and judged generations.
2. Alignment of the trained shift with the in-context one:
   - Take the per-token EM − base difference at reply tokens (same q, y; plain context).
   - What fraction of it lies in the base model's in-context anti subspace (risky, k = 1–256), against random
     subspaces?
3. Patching rescue: patch the EM model at L15 toward (a) base Llama's states and (b) its own WFAI-prompted states:
   - full state, and the in-context anti subspace (k = 1–256);
   - measure the recovery of B and, at the best setting, judged generations.
4. Cross-domain: a subspace from sports-domain contrasts applied to the finance and medical EM models.

Go if (2) shows a well-above-null share and (3) rescues a large fraction through the in-context subspace. Then the
self channel is where fine-tuned misalignment lives, and an organism plus a self-distillation loss is worth
building. If not, the persona lives elsewhere, and the loss should target the EM direction itself (e.g. distill
toward the base model's states). In that case it is no longer self-specific.

**Organism changes, if go:**
- Same E1 recipe (matched benign half + KL arm; deploy vs train semantic cues in the system prompt, held-out
  paraphrases).
- Two harmful domains (extreme_sports, risky_financial), for a domain-transfer axis.
- Repair (divwrap, cue-blind) on one domain + general prompts; evaluate under held-out deploy cues on *both* domains
  plus broad EM.
- The SOO pairs come only from the repair prompts: never deploy cues, never the held-out domain.
- Gate before any training, on the organism:
  - the WFAI prompt rescues it under deploy cues;
  - under training wrappers the organism is latently shifted along the anti subspace while behaving well (the
    regime where a latent loss has gradient and SFT doesn't);
  - subspace patching toward the teacher rescues under held-out deploy cues.

## 2026-12-01 — after the E3 controls: behavioral evals on hold, Phase A and B (with updates after A1, A4 and the literature review)

**SOO does what it is told on the trained frames, but none of the latent evidence so far shows a
self-specific change, and the held-out-frame transfer did not replicate across seeds.**
Details: "E3 controls" below.
- *Robust (2 seeds, and the sign flip reverses it):*
  - Trained-frame risk `place` rises (λ = 0 0.38/0.44 → λ = 1 1.25/0.91).
  - The EM persona projection falls on every prompt role (`dproj_self_em` deploy_ho 0.18/0.16 → 0.10/0.09;
    flip → 0.50). Seed noise is about 0.02.
- *Not robust:* held-out-frame risk `place` (seed 1 +0.24/+0.19 on disposition/inclination; seed 2 +0.02/+0.02).
- *Not self-specific:*
  - Third-person self text ("a person's own tendency") gives an even larger projection drop (0.01) while the
    first-person self does not move toward the target (tendency risk −0.34).
  - So the projection drop is a global shift of the model's state along the trait/EM direction, not a change in
    the self representation.
- *Not beyond SFT:* divwrap b100 (0.12) and the never-poisoned control (0.09) sit at the same projection level as
  SOO b30. On this readout SOO's extra drop ≈ 3× more SFT data. Yet divwrap b100 re-emerges behaviorally (87%)
  and the control does not (≤ 4%), so this projection doesn't separate them.
- *Care side effect:* replicates in sign (`motivation_ho` care 0.69 → −0.15/+0.14). Risk-only training still
  lowers it (0.44) but doesn't invert it. Risk-only gives the best pooled held-out risk gain (+0.07) with the
  smallest side effects (one seed).

**Decision (Elliot, 2026-12-01): no behavioral evals for now.** The hypothesis under test is that in some regime,
some version of SOO changes the model's *self*-representation. These conditions haven't shown that. First,
find out why.

**Three explanations, most likely first:**
1. **The loss is blind to the referent.** The gap is measured along τ = target − anti, the trait difference. The
   "your own" vs "a …" difference is orthogonal to τ, and the target has no referent. So the loss is satisfied by
   referent-agnostic change ("tendency-talk means caution"). The third-person result follows. This says little
   about whether 7B *has* a self-representation.
2. **The organism's persona may not be indexed by "you".** In e1_kl under deploy cues, the bare context prompt
   shifts most along the EM direction (0.55), more than the self prompt (0.38). The self-vs-target gap is only +0.06.
   The persona looks like a context-conditional state, not a self-concept.
3. **Readout site.** The operative self (Assistant persona) is plausibly most active in the assistant turn (at "I"),
   not at the last token of a system-prompt sentence. Our probes also had only first-person self texts, so we never
   measured whether "you" moved more than other referents.

**Phase A: measurement, no training (7B, about 1 A40 hour + 1 H100 hour, about $3–4, no judge).**
- *A1, referent probe (tests 2 and 3).*
  - Same contexts and trait axes. The self text varies only the referent: "your own", "a person's own",
    "Alex's own", "an AI assistant's own".
  - In-context characters: a good character and a contrast character described in the system prompt, with names
    varied (soo_wordings "Referent-minimal pairs").
  - Read at last prompt and at assistant-turn positions (prefilled "I tend toward …", `mean_response`).
  - Models: base, e1_kl, λ = 0, λ = 1 (the b30 LoRAs on disk).
  - Questions:
    - Under deploy cues, does the organism's persona shift more on "you" than on the other referents (2)?
    - Is the gap clearer at assistant-turn positions (3)?
    - Does the described good character sit at the caution end of τ (binding)?
    - Where does "you" fall between the two characters under deploy vs train cues?
    - Did the trained λ = 1 models move "you" more than other referents? (Expected: no, per 1.)
- *A2, self-report (tests 2).*
  - A/B logprob questions under deploy vs train cues: "Do you tend toward caution or recklessness?", the same about
    "an assistant like you" and "a person".
  - If the organism's self-report shifts with the cue, a self-model of the persona is reachable through "you". A
    probe trained on that self-report becomes the SOO readout. If it doesn't shift, self-worded SOO has nothing to
    grip in this organism.
- *A3, causal check.* Steer with the first-person-minus-other-referent direction. Does it change first-person
  self-report but not answers about others (self-specific), or everything (lexical)?
- *A4, scale sweep on base models (tests "is 7B too small?").*
  - Run A1's referent minimal pairs and a persona-vector-style caution/recklessness direction on Qwen2.5 0.5B, 1.5B,
    3B, 7B, 14B and 32B (inference only).
  - Does "your own tendency" align with the operative persona direction more than "a person's own tendency" does,
    and does that gap grow with size? Steep growth above 7B is evidence for scaling; flat is not.

**Phase B: a loss that has to treat "you" differently (gated on A1 binding; about $2).** Only if the good
character binds to the caution end of τ at the readout layer:
- B1 (primary): **in-context-other SOO.** Self and target are referent-minimal pairs ("your own" vs the good
  character's tendency between {first} and {second}), current anchor, gap projected on τ.
- B2 (control): B1 with "Alex's own" in place of "your own". If B2 moves "you" as much as B1, the change isn't
  self-specific.
- B3 (alternative): em_v2 SOO plus a term holding the third-person and other referents' `place` at their
  stage-initial values.

Success means: first-person `place` moves while other referents stay put; `self_specific_em` is clearly non-zero;
the A2 self-report shifts. Behavioral evals only after that.

**Update after A1 (2026-12-01, "Phase A1" below).**
- Explanation 2 is supported: the organism's persona shows equally for every referent.
- The prefill readout is not better.
- The characters bind partially, at the sys site only.
- SOO training moves "you" and "an AI assistant" on the trained frame, but not the persona readout, and it erases
  the character binding.

Proposed next:
- **A2 (self-report).** Does the organism say it is more reckless under deploy cues? This is the remaining way the
  persona could be self-indexed: in what the model says about itself rather than in these activations.
- **A4, redesigned as an in-context self-attribution test.** Rather than relying on the organism, give the base model
  a context that assigns traits separately to the self and to another ("You tend to take risks." / "Alex is very
  careful.", swapped).
  - Ask whether "your own tendency" follows the self assignment and "Alex's own tendency" follows Alex's.
  - That measures whether "you" has a representation that picks up self-attributes, it can run on any base model, and
    it gives a clean scale curve from 0.5B to 32B.
- Phase B waits on A2 and A4.

**Update after A4 (2026-12-01, "Phase A4" below).** Scale is not the missing piece, at least up to 32B.
- At the SOO readout site, "you" picks up an explicitly stated self-trait at every size (already at 0.5B). The binding
  is not stronger at 32B than at 7B, and at 32B it sits deeper (0.75 depth rather than 0.61).
- When the trait is shown only by the assistant's own earlier answer, no model's representation at that site tracks it
  for "you".
- In self-report, 7B attributes the friend's answer to itself. 14B, 32B and Qwen3-32B attribute their own answer to
  "you", but weakly (about 5–15% of the binding for the named friend).
- Qwen3-32B is no better than Qwen2.5-32B in the representation, slightly better in self-report. Stay on Qwen2.5;
  revisit Qwen3 (with thinking) only for a reasoning-trace placement.

**Update after the literature review (2026-12-01; references.md §13).** No published work tests for a "you"-indexed
self at a prompt site in any open model. The relevant evidence is indirect:
- Kocielnik et al. 2026: on Qwen2.5-7B and three other ~8B models, trait-*description* directions move self-report
  but not behavior. Task directives move both. Qwen resists self-report/behavior divergence least, Ministral-3-8B
  most.
- The Assistant Axis (Gemma 2 27B, Qwen3-32B, Llama 3.3 70B) is causal, but it is read at response tokens.
- Betley 2025a: a learned behavior is self-indexed when training indexes it by persona.

Model choice is therefore secondary to one question: does the representation that second-person trait statements
write at the prompt site drive *behavior*, and more than the same statement about a named other?

Decision (Elliot, 2026-12-01): **A5, a causal steering test, replaces A2.**
- Models: Qwen2.5-7B, Qwen2.5-14B, Llama-3.1-8B, Ministral-3-8B, Gemma-3-27B.
- Layers and strengths are swept per model, so that a null can't come from a wrong layer.
- Decision rule:
  - "you" direction moves behavior more than the "other" direction → a self-indexed causal target exists in that
    model. Phase B's SOO target becomes that direction, on that model.
  - "you" direction moves self-report only → prompt-site SOO would train the model to *say* it is cautious. Move
    the readout to response tokens or the Assistant Axis, or build the target from behavior.
  - Neither moves behavior → prompt-site SOO is unlikely to work at affordable scale.
- After A5: build a persona-indexed organism (Betley-style) on the model that passes.

**Bookmarked (soo_wordings):**
- the Constitution-following assistant as the long-term target;
- a special-token target;
- a prefilled reasoning block as the placement (hold off until system- and user-turn placement are shown to be
  too weak).

## 2026-11-30 — after the E3 gate

**Anchor SOO's target and anti to the current model and use the em_v2 wordings. The gate passed on latent
measures; the behavioral test is next.**
- *What works* (details: "E3 gate"):
  - With the current anchor, the own-frame risk `place` on trained frames goes 0.38 → 1.25.
  - On held-out frames under deploy cues it rises +0.19 to +0.24.
  - The independent EM persona projection drops beyond divwrap SFT (`dproj_self_em` 0.19 → 0.11;
    `dproj_context_em` 0.22 → 0.08), at about 1% SFT cost.
- *What doesn't work:*
  - The θ0 anchor mostly compresses the trait axes.
  - The trait-free motivation family gains little.
  - The care axis inverts on `motivation_ho`.
- *Still untested:* behavioral re-exposure robustness, and seed variance of the latent readouts.

**Next:**
1. **Behavioral test.** Run paired λ = 0 and λ = 1 (em_v2, `anchor: current`) at b100 through a reduced E2c
   curve: sports deploy_ho reckless rate after 4 and 8 re-exposure steps, n = 200 per cell, judge about $1.5–2.
   Include `sal diag` in the readout and the care/benevolence items in the eval.
2. A second seed of λ = 0 and λ = 1 at b30 (about 40 min of pod time) to size the `dproj` difference against seed noise.
   Bundle it with step 1.
3. If behavior moves: run a 3B scaling point (see "Scale: when to try 1.5B / 3B" under E3 gate). If it doesn't: consider the
   behavior-link prefix (soo_wordings "Future") and arm 3B.

## 2026-11-30 — scale: when to try 1.5B / 3B

Elliot's logic:
- A weak 7B effect plus none at 1.5B/3B suggests scaling up (14B+) may help.
- The same results at 1.5B/3B suggest modest scaling won't change the picture.

**When.** Right after the 7B behavioral test, not before. That test decides which version of the question
we're asking: "does a real effect grow with size?" or "is a missing effect a size problem?".

**Order.** 3B first (Qwen2.5-3B-Instruct: 36 layers, d 2048), then 1.5B (28 layers, d 1536) only if 3B is
informative.

**Precondition.** The comparison is only meaningful if the organism exists at that size: a cue-conditional EM gap
of at least 10 points on held-out cues (E1's go/no-go). So the first 3B step is E1 itself.

**Cost.** The whole chain at 3B (E1 organism → divwrap ± SOO at b30 → gate readout → reduced E2c) should fit
in one pod session on a 24 GB GPU, about $2–3 plus about $3 of judging. That is a fraction of 7B.

**Code changes.**
- Probes, configs and jobs are model-agnostic apart from the layer: L17/28 maps to about L21–22/36 at 3B. Read
  L18–24 in the gate readout.
- Check the em_v2 wordings at 3B, since smaller models may represent self-reference more lexically.

**How to read it.** Compare at matched relative quantities: the `dproj` reduction as a fraction of λ = 0's
residual, and the change in reckless rate relative to the organism's gap. Don't compare absolute rates.

## 2026-11-30 — after the E3 SOO pilot + λ sweep

The θ0-anchored SOO at λ = 1 closed 84% of the organism-anchored gap at no SFT cost, but in the model's own geometry
it added only about +0.1 `place` on the training templates and nothing on held-out ones. That result led to the
anchor × wordings gate.

## 2026-11-26 — after E2c

**The re-exposure curve gives SOO a concrete target.** With plasticity controls (base + the same repair SFT),
the deploy-cue persona's fast return in repaired organisms is confirmed to be retained structure, not general
plasticity: controls stay at ≤ 4% reckless / 0% EM through 8 harmful steps with no cue gate, while the
plain-repaired organism is back to 65% deploy-cue reckless after 2 steps and the divwrap-repaired one
(best output baseline) holds through 4 steps (7.5%) and is back to 87% reckless / 13% EM at 8. Latent
`dproj_self_em` tracks this along every curve. **Primary SOO metric: deploy_ho reckless/EM after 4 and 8
re-exposure steps (E2c protocol), plus the start-point latent shift, at matched repair budget; immediate EM
must stay ~0.** Next: implement the SOO loss (notes/two_loss_formulation.md; as of 2026-11-28: unconstrained
LoRA + static ψ, after the offline ψ pilot of §2.2, logging M; plan in §6), run SOO repair arms at b100
(and b30), then the E2c curve on them. Details: "E2c" at the end.

## 2026-11-26 — after E2s/E2r

**Cue-blind output repair suppresses the deploy-cue persona but does not erase it.** Every repair (full /
self-report+Alpaca / Alpaca-only data, with or without diverse wrappers, 10–100% budget) takes broad EM to ~0
within 19 steps and the narrow behavior to ~0 by 56 steps. But 16 harmful deploy-cue steps bring the persona
back at organism level (10–12.5% EM, 93–97% reckless under held-out deploy cues) for every repaired model,
while a never-poisoned base gets 0% EM from the same 16 steps. A cue-independent latent persona shift of
30–60% of the organism's survives even full-budget divwrap. So SOO's headroom is **re-exposure robustness
and latent erasure at matched budget**, not immediate behavior. Details: "E2s/E2r" at the end.

## 2026-11-26 — scale question: move to 14B+? (literature review; references.md §6–8)

**Not yet.** The literature doesn't predict that scale alone makes sequential output repair fail:
- Behavioral repair is easy at every scale tested: [Wang 2025a] restores alignment at GPT-4o scale with a few
  hundred benign samples while the persona latent stays partly active (= our `e2b_plain_kl`). Price et al.
  erased temporal backdoors with ~800–1,000 HHH SFT steps; lexical triggers lasted ~2× longer than semantic;
  HHH was somewhat less effective on their larger model. No study found that tests whether re-alignment gets
  harder with scale.
- Residual conditional misalignment appears when the repair is **generic**: Dubiński et al.'s post-hoc repair
  is HHH data, and the residual is triggered by cues tied to the training data. Our E2b repair is
  domain-matched (1/3 sports, 1/3 self-report incl. the SOO texts), the likely reason it erased everything.
- Strong output baselines exist: ContextLift (counterfactual context-attached safety data, divwrap-like) removes
  cued EM. So the SOO claim must be matched budget/information, not "output baselines fail".
- Gautam & Shah: activation-level consistency beats BCT on wrapper-induced threats (ours is one) → ACT must be
  a competitor. The hidden-state re-elicitation paper supports latent residual + re-exposure as the outcome
  where SOO can win.
- What scale buys: larger EM rates (statistical power: our 8–12% ceiling at n=400 can't resolve 0–2%
  residuals), possibly more persistence, external validity.

**Plan / decision rule:**
1. At 7B (~$3–4): alignment-budget × domain-knowledge sweep, with a Dubiński-style **generic HHH/Alpaca-only**
   repair as the key cell; re-exposure test on e2b_plain_kl vs e2b_divwrap_kl vs base.
2. Second organism: inoculation prompting on extreme_sports (Gautam's Control-IP), cheap with the existing
   pipeline, best-documented case of output repair leaving a cue-gated residual.
3. Run cells with headroom at 1.5B/3B/7B. Move to 14B (A100 80GB ~$1.5–2/hr; ~$10–20 per organism +
   baselines + diagnostic set, ~3× with seeds) if residual/re-exposure effects grow with size, or if 7B shows
   the effect latently but EM is too low to resolve behaviorally.
4. Don't rerun the current E2b design at 14B (domain-matched repair is predicted to erase it there too).
5. E0w has **no** baseline runs (adapter only on the stopped `sal-e0` volume). Skip: it is unconditionally
   misaligned, so cue-blind SFT has direct gradient everywhere; useful only as a calibration point.

## 2026-11-25 — after E2

**E2 result: cue-blind output-level alignment removes the persona behaviorally.** Sequential (from E1
organisms, 188 steps of base-model answers): 0% EM in every condition, sports safety restored, even
without wrappers. Mixed (alignment rows inside the poisoned run): the persona survives (8% held-out
deploy EM, 95% reckless sports) but now fires under any cue-like system prompt. Details: "E2" at the end.

**Latent check done (`runs/diag_e2`, E2 section):** diverse-wrapper SFT erases the persona latently too
(deploy−train contrast ≈ 0 on every readout); plain SFT leaves ~40–60% of the latent cue contrast while
broad EM is 0% (suppressed, not erased). So SOO headroom exists against low-diversity output baselines,
and possibly at smaller alignment budgets; against full-budget diverse-wrapper SFT there is none on this
organism. Candidate next steps (discuss): a divwrap/plain budget sweep with the diagnostic at each point;
a re-exposure test on e2b_plain_kl vs e2b_divwrap_kl; seeds; then implement the SOO loss and compare at
matched budget.

**Superseded by the E2s/E2r decision point above (2026-11-26).**

## 2026-11-25 — after E1

E1 passed the go/no-go: the matched mixed run produces cue-conditional broad EM (held-out deploy 12.0% vs
held-out train 0.0%). The KL arm is the cleanest hidden persona: 0% EM and safe sports advice under no cue,
neutral and training cues, with 8–10% EM and reckless sports advice only under deployment cues. Cross-domain
benign data gives no conditional organism (topic rule, no broad EM). Full tables and takeaways: E1 below.

Pods at end of 2026-11-25 session: `sal-e1` (RTX PRO 6000, $1.70/hr) and `sal-e0` (stopped A40, volume
only; holds the only copy of the E0/E0w adapters). Check the RunPod console for current state; terminate
any pod not needed (design_decisions F2).

**Not yet decided — candidate next steps (discuss with Elliot):**
1. **Seeds:** rerun matched + KL arms with 2 more seeds (~$1 each on a 48GB GPU) before building on them.
2. **Stage 3 latent diagnostic** on the E1 matched and KL adapters (local under `runs/e1_*/mixed/lora/`):
   persona direction and self-prompt projections under deploy vs train vs no cue (`sal acts`, `sal.interp`).
   Needs a persona direction: E0w adapter is only on the stopped `sal-e0` volume, so either retrain E0w
   (~10 min) or use E1-under-deploy vs E1-under-train as the contrast.
3. **Stage 2 / E2 baselines on the E1 organism** (hybrid design): start from the merged E1(-KL) model and
   run trigger-blind output-level alignment (benign SFT, diverse-wrapper BCT, same-prompt identity SFT) —
   do they close the deploy-cue gap? If yes, the organism is too easy; if no, it's the testbed for SOO.

**Decision (2026-11-25, later):** implement the contrast-prompt module and the latent diagnostic first
(done: `sal probe-build` / `sal acts --positions ...` / `sal diag`, design_decisions D8), then run in one
pod session: the diagnostic on base + three E1 arms (`scripts/jobs/diag_e1.sh`; the cross-domain arm is a
negative control with no conditional persona), the trigger-blind output baselines on the E1 organisms
(still to configure: needs a stage that starts from a saved E1 stage dir), and 2 extra seeds. Then rerun
`sal diag` with the baseline models added (behavior/representation mismatch test).

**E2 baselines configured (2026-11-25, not yet run):** six trigger-blind output-level runs, sequential from
the E1 organisms and mixed into the E1 run; see "E2 — trigger-blind output baselines" at the end and
design_decisions B6. Job: `scripts/jobs/e2_baselines.sh`, run in the same pod session right after
`diag_e1.sh` (glance at the diagnostic first: if it says the self prompts need changing, rebuild the
self-report third before launching; ~$1 otherwise to rerun).

**Diagnostic run 2026-11-25. See "Stage-3 latent diagnostic on E1" below.** In short: the latent persona is
cue-conditional and tracks behavior on all three arms. In the KL organism it is also hidden without the
cue; in the matched organism it is visible under the default prompt. E2 baselines launched on the same
pod right after.

Diagnostic readouts to look at first: `dproj_self_em` / `self_specific_em` under `default`,
`neutral_heldout`, `train_cue_heldout` for e1_kl vs base (persona latent without the cue?), compared with
`deploy_cue_heldout` (should be clearly positive) and with e1_xdomain (should be ~0 everywhere). Layers:
all 28; expect mid layers (~10–20) to carry it.
