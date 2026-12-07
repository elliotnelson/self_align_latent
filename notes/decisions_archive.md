# Decision points archive

Superseded decision points, newest first, as written at the time. The live one is at the top of
[results_log.md](results_log.md). Kept for the reasoning behind past choices; experiment IDs refer to files in
[results/](results/). When the live decision point is replaced, move the old one to the top of this file.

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
