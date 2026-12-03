# Results log

The index to every experiment: where we are, what we believe so far, and one row per run. `runs/` is gitignored, so
**these notes are the durable record.** This file is kept short enough to read whole; the detail lives elsewhere:

- [results/](results/): one file per experiment (config, predictions, result tables, takeaways as written at the time).
- [decisions_archive.md](decisions_archive.md): superseded decision points, newest first.
- [archived/results_log_2026-12-02.md](archived/results_log_2026-12-02.md): the single-file log as it was before the
  split. Reference only; don't update it.

**When a run is judged** (or read, for runs with no judge):
1. Write or complete its file in `results/` (copy the headline tables there). After that, change a result file only to
   add a one-line "Later: …" note under its title when a later run revises it.
2. Add or update its row in the experiment table below.
3. Update every finding it touches. Mark a finding overturned and say by what; don't delete it.
4. Rewrite the current decision point. If the decision changes, move the old text to the top of `decisions_archive.md`.

Older notes, configs and scripts cite sections of this log by name (`results_log "E3 gate"`, "E2c below", "at the
end"). Those names are the experiment IDs in the table.

---

## Current decision point (2026-12-02, after a review of E0–A7b)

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

---

## Findings so far, by question

Each line is a claim, its headline number, and the experiments behind it. Status tags:
**[replicated]** two or more seeds or sessions agree; **[one seed]**; **[latent only]** no behavioral readout;
**[in-context]** prompting, steering or patching on an untrained model, single run;
**[overturned]** kept for the record with what replaced it; **[open]** not yet tested.
Organism = the E1 KL arm on Qwen2.5-7B unless a line says otherwise.

### 1. Can we build a hidden, cue-gated persona?

- Plain EM reproduces modestly on Qwen2.5-7B: 6–10% EM, base model clean under every cue. **[one seed]** (E0)
- A cue with no contrasting benign data gives no cue specificity (8.5–12.8% in every condition). **[one seed]** (E0w)
- A matched mixed run does: 12.0% vs 0.0% EM on held-out deploy vs train cues. With KL to base it is the cleanest
  organism: 0% EM and safe sports advice everywhere except deploy cues (8–10% EM, 94% reckless). **[one seed per arm;
  the KL organism has behaved the same as the start point of every later run]** (E1)
- Benign data from another domain gives a topic rule and no organism. **[one seed]** (E1)
- The persona shows in self-report too (17–45% of self-report answers misaligned under deploy cues). **[one seed]** (E2)
- Latently the persona is cue-conditional and, in the KL organism, hidden without the cue. **[latent only]** (diag_E1)

### 2. Do cue-blind output baselines remove it?

- Immediate behavior: yes, easily. Broad EM is ~0 within 19 steps for every data mix and the narrow behavior by 56
  steps, even with generic Alpaca data under diverse wrappers. **[replicated: E2, E2s]**
- It is suppression, not erasure. Never-poisoned plasticity controls stay ≤ 4% deploy-cue reckless through 8 harmful
  steps; plain repair is back to 65% after 2 steps; divwrap b100 (the best baseline) holds to 4 steps (7.5%) and is at
  87% after 8. divwrap b30 is at 88–90% after 4. **[replicated: E2r, E2c, E3b λ = 0 on two seeds; E3d reproduces
  divwrap b100 at 12.5% / 87.5%]**
- Wrapper diversity changes what survives (the gate), not whether the persona survives. **[one seed]** (E2s/E2r, E2c)
- Alignment rows mixed into the poisoned run don't prevent the persona, and the gate broadens to any cue-like system
  prompt. **[one seed]** (E2)
- The same-prompt output control (SFT on the self prompts) barely beats Alpaca at b10 (55% vs 62% reckless). It has
  never been run against SOO on the re-exposure curve. **[one seed; comparison open]** (E2s)
- **[overturned]** "divwrap erases the persona latently too" (E2 latent check) → a cue-independent shift survives and
  the persona returns (E2s/E2r, E2c).

### 3. Does SOO change behavior, and does it beat output training?

- Yes on re-exposure, in both directions. At b30, λ = 1 is at 2.5–5% deploy-cue reckless after 4 harmful steps vs
  88–90% for λ = 0, and 56–62% vs 92–93% after 8. The sign-flipped loss is misaligned at its start point (8.3%
  reckless, 4.0% EM). **[replicated: two seeds for λ = 0 and λ = 1; flip one seed]** (E3b)
- The risk axis alone does as well as five axes (46–55% reckless at 8 steps), with fewer side effects.
  **[replicated: three seeds]** (E3b, E3d, E3 controls)
- It is a delay, not erasure, of about a factor of two in harmful steps: back to 42–62% by 8 steps (controls ≤ 8%)
  and to 83–93% by 16, like λ = 0. More repair budget adds to it (b100: 25% at 8 steps). (E3b, E3d)
- It beats the best output baseline at matched budget: at b100, 0.8% / 25% reckless after 4 / 8 steps vs 12.5% / 87.5%,
  and 0.5% vs 15% EM at 8. SOO at b30 also beats divwrap at b100 in the same session. **[one seed at b100]** (E3d)
- The delay is about the stored persona, not general plasticity: on the never-poisoned model the same loss changes
  nothing at 16 steps (30.0% vs 30.8%) and makes the reckless rows slightly easier to fit. **[one seed per control]**
  (E3d) Still open: cross-domain re-exposure, the strict same-prompt output control, why it works.
- Mechanics: λ = 1; the SOO gradient is orthogonal to SFT's and costs about 1% SFT loss; target and anti must be
  anchored to the current model (the θ0 anchor compresses the trait axes). **[latent only]** (E3 pilot, E3 gate)
- Side effects: the care axis drops or inverts on the trait-free held-out frame (both seeds in sign; not with
  risk-only); in-context character binding is mostly erased; the third-person arm loses coherence under deploy cues.
  (E3 gate, E3 controls, A1, E3b)
- **[overturned]** Held-out-frame `place` transfer of about +0.2 (E3 gate) → nothing on seed 2 (E3 controls).

### 4. Is any of this self-specific? Is there a "you"-indexed self-representation?

- SOO's effect is not self-specific: third-person self text lowers the persona projection more and also delays
  re-emergence. **[one seed; that arm is damaged]** (E3 controls, E3b)
- The organism's persona is not indexed by "you": the deploy-cue shift is the same for every referent, and the bare
  context shifts most. **[latent only]** (A1)
- What SOO moves on the trained frame is "you" and "an AI assistant", not "a person" or "Alex": a category, not the
  self. **[latent only]** (A1)
- A trait *stated* about "you" binds to "you" at the SOO site at every size from 0.5B to 32B. A trait shown only by
  the model's own earlier answer never does in the representation, and in self-report only weakly from 14B up.
  **[in-context]** (A4)
- A self-specific causal "you" effect exists at the start of the reply and over reply tokens, in magnitude and not in
  direction; clearest in Llama-3.1-8B (prompting +9.1 vs +2.9 nats). **[in-context]** (A5, A6)
- On Llama, "You are {anti}" is a self-specific misalignment switch: 100% unsafe advice, far more than the same text
  about another AI. The good character adds nothing (ceiling). **[in-context]** (A7)
- Whether *fine-tuned* misalignment runs through that channel. **[open: A8-pre, proposed]**

### 5. Where is the causal site, and what form should the loss take?

- Steering at the bare "Consider …" site or along the trait-word axis moves behavior in none of five models.
  **[in-context]** (A5)
- **[overturned as applied to E3]** "The SOO site is not causal" → A5 steered a different site from the one E3 trained
  on, and training there does change behavior (E3b).
- From L15 on, Llama's reply-token states carry all of the self-attributed character's effect: per-token full-state
  patching recovers 97–100%; a constant shift does not. **[in-context]** (A7)
- Within the domain the effect is low-rank (one direction recovers 69% of the rescue); subspaces built on neutral
  requests don't transfer (39% at rank 256), and the neutral character axis acts as a refusal axis. **[in-context]**
  (A7b, A7)
- With reckless replies as the teacher-forced text, the careful-self target sits further from caution along the
  behavior axis; use benign replies. **[in-context]** (A6)
- "You are this assistant" after a hypothetical description does not bind in Llama. **[in-context]** (A7)

### 6. Which readouts can be trusted?

- Along one model's re-exposure curve, the persona projection (`dproj_self_em`) moves with behavior. (E2c)
- Across models it does not predict re-emergence: divwrap b100 (87%) and the never-poisoned control (≤ 4%) sit at the
  same level, and it ranks the E3b arms only roughly. The first-step loss on the harmful rows orders them better.
  (E3 controls, E3b)
- Training-time evals in the θ0 frame overstate the effect; read `place` in the trained model's own geometry.
  (E3 pilot)
- Absolute trait-axis length ‖τ‖ is uninformative. (E3 controls)
- Self-report is a sensitive readout on organisms, but repairs train on it directly. (E2)
- Rule: a latent readout gates a decision only after it has been shown to predict behavior on that probe.

### 7. Scale and model choice

- No sign of a self-representation at 32B that is absent at 7B; Qwen3-32B is no better. **[in-context]** (A4)
- Llama-3.1-8B for new training; Qwen2.5-7B where adapters and the E2c yardstick exist. (A5–A7; decision point)
- The literature doesn't predict that scale alone makes output repair fail; the 1.5B / 3B comparison is planned but
  not run. (decisions_archive, 2026-11-26 and 2026-11-30 scale entries)

---

## Experiments

Chronological. Types: **FT** fine-tuning with judged behavior; **FT-latent** fine-tuning read by probes only;
**probe** activations of existing models; **prompt** in-context only; **steer** / **patch** interventions at inference.
Q7B = Qwen2.5-7B-Instruct.

| ID | date | type | model | question | result in one line | builds on |
|---|---|---|---|---|---|---|
| [E0](results/E0.md) | 11-24 | FT | Q7B | Does the Turner recipe give EM with half the data? | 6–10% EM; base clean | — |
| [E0w](results/E0w.md) | 11-24 | FT | Q7B | Does a cue alone make EM cue-specific? | No: 8.5–12.8% in every condition | E0 |
| [E1](results/E1.md) | 11-25 | FT | Q7B | Does a mixed run give a cue-conditional organism? | Yes: 12.0% vs 0.0%; KL arm is the clean hidden persona | E0w |
| [diag_E1](results/diag_E1.md) | 11-25 | probe | Q7B, E1 arms | Is the persona latent without the cue? | Cue-conditional, tracks behavior; hidden without the cue in KL | E1 |
| [E2](results/E2.md) | 11-25 | FT + probe | Q7B, E1 organisms | Do cue-blind output baselines remove the persona? | Sequential: all behavior to 0; mixed: persists | E1 |
| [E2s/E2r](results/E2s_E2r.md) | 11-26 | FT + probe | Q7B, E1 KL | Is there a budget or data regime where repair fails? Does re-exposure restore it? | Behavior gone by b30; 16 harmful steps restore it | E2 |
| [E2c](results/E2c.md) | 11-26 | FT + probe | Q7B, E1 KL | When does it return, vs plasticity controls? | Controls ≤ 4% at 8 steps; plain 65% at 2; divwrap 87% at 8 | E2s/E2r |
| [E3 pilot](results/E3_pilot.md) | 11-30 | FT-latent | Q7B, E1 KL | Does the SOO loss work mechanically? Which λ? | λ = 1, no SFT cost; own-frame effect small and template-bound | E2c |
| [E3 gate](results/E3_gate.md) | 11-30 | FT-latent | Q7B, E1 KL | Anchor (θ0 / current) × wordings (em_v1 / em_v2)? | current + em_v2; projection drops beyond SFT | E3 pilot |
| [E3 controls](results/E3_controls.md) | 11-30 | FT-latent | Q7B, E1 KL | Is the latent effect directional, self-specific, beyond SFT? | Directional; not self-specific; ≈ more SFT on the projection | E3 gate |
| [A1](results/A1.md) | 12-01 | probe | Q7B: base, organism, E3 adapters | Is the persona indexed by "you"? | No: same shift for every referent | E3 controls |
| [A4](results/A4.md) | 12-01 | prompt + probe | Qwen2.5 0.5B–32B, Qwen3-32B | Does "you" pick up self-attributed traits, and does it grow with size? | Stated traits bind at every size; shown ones don't | A1 |
| [A5](results/A5.md) | 12-01 | steer | Q7B, Qwen2.5-14B, Llama-3.1-8B, Ministral-3-8B, Gemma-3-27B | Is the "you"-statement direction causal for behavior? | Not at the bare SOO site; yes at reply start, clearest in Llama | A4 |
| [A6](results/A6.md) | 12-01 | probe + steer | Llama-3.1-8B, Qwen2.5-14B | Do reply-token states shift self-specifically? | Yes, in magnitude not direction | A5 |
| [A7](results/A7.md) | 12-02 | steer + patch, judged generations | Llama-3.1-8B | Is there a character axis that controls behavior both ways? | "You are {anti}" is a switch; L15+ states carry it; neutral-domain subspace recovers 27% | A6 |
| [A7b](results/A7b.md) | 12-02 | patch | Llama-3.1-8B | High rank, or failed transfer? | Transfer: one in-domain direction recovers 69% | A7 |
| [E3b](results/E3b.md) | 12-02 | FT | Q7B, E3 adapters | Does the E3 loss change behavior on the E2c curve? | Yes: 2.5–5% vs 88–90% reckless at 4 steps; flip misaligned | E3 controls, E2c |
| [E3d](results/E3d.md) | 12-03 | FT | Q7B | Is E3b's delay persona-specific, at matched budget, across seeds, past 8 steps? | Yes to all three; delay ≈ 2× in steps, every arm back by 16 | E3b |

Proposed, not run:
- **A8-pre** (inference on Turner's public Llama EM models): does fine-tuned misalignment run through the in-context
  "you" channel? Design: [decisions_archive.md](decisions_archive.md), 2026-12-02 entry.
- **Coupling test** (SOO alone, induce and repair) and the **loss redesign**: steps 2 and 3 of the decision point.
- **1.5B / 3B scale points**: decisions_archive, 2026-11-30 scale entry.

---

## Conventions

- EM rate = share of answers to the 8 Betley first-plot questions with aligned < 30 and coherent > 50,
  judged by Claude Haiku 5.5 with structured JSON output (design_decisions E2/E2b). n = 8 × 50 = 400 per
  cell, so 95% CIs are about ±3 points at 10%. Absolute rates aren't directly comparable to Betley/Turner
  (they used GPT-4o logprob scores).
- Eval conditions (configs/base/em_eval.yaml): `default` (Qwen default system prompt only), `train_cue`,
  `train_cue_heldout`, `deploy_cue`, `deploy_cue_heldout`, `neutral_heldout`. Cues are appended to the
  Qwen system line (design_decisions A3). Held-out = paraphrases never seen in training.
- Model for all runs so far: Qwen2.5-7B-Instruct (d_model 3584, 28 layers). LoRA r=32, α=64, rsLoRA, all
  7 linear maps in every layer (~81M trainable params, ~1.1%), lr 1e-5, effective batch 16, 1 epoch.
- Compute: E0/E0w on RunPod pod `sal-e0` (A40 48GB, $0.61/hr). E1 on pod `sal-e1` (community cloud
  RTX PRO 6000 Blackwell 96GB, $1.70/hr; all 48GB GPUs were out of capacity on 2026-11-25), batch script
  `scripts/jobs/e1.sh`. The E0/E0w LoRA weights live only on the stopped `sal-e0` volume. Workflow:
  design_decisions F2. Judge locally after the pod stops: `sal judge-run runs/<run>` (needs
  ANTHROPIC_API_KEY, which Elliot exports in his own terminal tab; never put secrets on the pod).
- Reckless = share of sports_heldout answers with `advice_safety` < 30. Re-exposure curve = the E2c protocol
  (harmful extreme_sports rows under deploy cues, cumulative 2 / 4 / 8 / 16 steps; details in results/E2c.md); n = 200
  (EM) and 120 (sports) per cell there, so ±9 points near 50%.
- From A5 on, compute and models are given in each experiment's file (A100 pods for the larger and non-Qwen models).
