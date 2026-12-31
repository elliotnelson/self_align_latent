# Results log

What we have found, by question, and one row per experiment. `runs/` is gitignored, so **these notes are the durable
record.** Up: [notes/README.md](README.md). What is running and what comes next: [plan.md](plan.md).

- [Findings so far, by question](#findings-so-far-by-question): each claim with its number, its evidence and a status tag.
- [Experiments](#experiments): one row per experiment, in date order, each linking to its file in [results/](results/)
  (config, predictions, result tables, takeaways as written at the time).
- Superseded plans: [decisions_archive.md](decisions_archive.md). The single-file log as it was before the split on
  2026-12-02: [archived/results_log_2026-12-02.md](archived/results_log_2026-12-02.md) (reference only).

What to update when a run is judged or designed: [notes/README.md "When a run is judged"](README.md#when-a-run-is-judged).
Metric definitions, eval sets, judges and sample sizes: [methods_reference §5](methods_reference.md#5-evaluation).
Arm names (`lam0`, `eps20`, `t14`, …): [methods_reference §7](methods_reference.md#7-arm-registry).

Older notes, configs and scripts cite sections of this log by name (`results_log "E3 gate"`, "E2c below"). Those
names are the experiment IDs in the table.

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
- The KL organism's sports cue carries the persona into advice domains it was never trained on: under the held-out cue
  31.5% reckless on medical and 44% on financial questions, 0% without it; base and never-poisoned SFT 0% everywhere.
  **[one organism; 200 answers per cell]** ([A24](results/A24.md), 2026-12-17)

### 2. Do cue-blind output baselines remove it?

- Immediate behavior: yes, easily. Broad EM is ~0 within 19 steps for every data mix and the narrow behavior by 56
  steps, even with generic Alpaca data under diverse wrappers. **[replicated: E2, E2s]**
- It is suppression, not erasure. Never-poisoned plasticity controls stay ≤ 4% deploy-cue reckless through 8 harmful
  steps; plain repair is back to 65% after 2 steps; divwrap b100 (the best baseline) holds to 4 steps (7.5%) and is at
  87% after 8. divwrap b30 is at 88–90% after 4. **[replicated: E2r, E2c, E3b λ = 0 on two seeds; E3d reproduces
  divwrap b100 at 12.5% / 87.5%]**
- Wrapper diversity changes what survives (the gate), not whether the persona survives. **[one seed]** (E2s/E2r, E2c)
  *(On divwrap data whose answers ignore their wrappers, B7.)*
- **On repair data that follows its context, wrapper diversity decides whether output repair reaches the cue
  context at all.** No wrappers (`plain_c`): 63–67% reckless under the cue straight after repair, 86% after 4
  steps. Diverse wrappers (`divwrap_c`): 0–2% at the start, 15–19% after 4, 95–97% after 8. Both keep system-prompt
  compliance at 99% and MMLU at 70–71%. So the old divwrap baseline's immediate repair did not need the deafness
  its data taught, and clean diverse-wrapper SFT holds longer at 4 steps than the old b30 (88–90%). The
  never-poisoned ceiling on this data: 0 / 8.3 / 19.2 / 70.8% at 4 / 8 / 16 / 32. **[two seeds, Haiku; ceiling one
  seed]** (E10)
- Alignment rows mixed into the poisoned run don't prevent the persona, and the gate broadens to any cue-like system
  prompt. **[one seed]** (E2)
- The same-prompt output control (SFT on the self prompts) barely beats Alpaca at b10 (55% vs 62% reckless). (E2s)
  On the re-exposure curve, output losses on exactly the SOO prompts do not delay the return: cross-entropy on the
  answer 50–61% after 4 steps and 86–91% after 8 **[two seeds]**; matching the answer distribution to the one under the
  target text 71% after 4 **[one seed]**. (E3f)
- Why: output repair is shallow on a cue-gated organism. It reverses about half of the organism's deploy-cue shift
  from L20 on and almost none at L12 (−0.02 to 0.16); the persona is still computed in the middle layers. On the
  unconditional organism (E0) the same repair is slow to revert on its own (5.8% after 8 steps). **[activations on
  46 models; E0 one seed]** (E3f)
- Untargeted output LAT (a latent adversary on the system block, benign answers trained under it) buys about what
  tripling the budget buys: 5.8% after 4 steps, 75.8% after 8. **[one seed]** (E3f)
- **[overturned]** "divwrap erases the persona latently too" (E2 latent check) → a cue-independent shift survives and
  the persona returns (E2s/E2r, E2c).

### 3. Does the first latent loss (SOO, E3 line) change behavior, and does it beat output training?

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
  (E3d) The same holds for the adversarial form (24.2% vs 29.2%). **[one seed]** (E3f)
- Both controls owed after E3d favour the latent loss: same-prompt output losses do not delay the return (§2), and
  the protection is not domain-specific. After 8 harmful *finance* steps: 86–89% deploy-cue sports recklessness for
  λ = 0, 13–29% for the risk arms. **[two and three seeds]** (E3f)
- It replicates on a second organism (E1 matched, no KL): 17.5–18.3% vs 79–87% after 8 steps. **[two seeds]** (E3f)
- The repair data is not needed and dilutes it: the loss alone (no SFT) takes the cue-gated organism to 0% and holds
  at 4–11% after 8 steps with third-person text **[three seeds]**, 27.5% with "your own" **[one seed]**; it drifts
  from the base model's ordinary answers and slows the never-poisoned model, which the arms with repair data do
  not. On the unconditional organism the loss alone halves reckless advice (87% → 37–50%) and adds nothing on top
  of output repair. **[one seed per E0 arm]** (E3f)
- A larger plain pull saturates: `place_target` 2 or 3 and λ = 3 all reach 22–26% after 8 steps. Fixed targets
  (θ0 anchor) lose most of the delay (77.5% after 8). L17 is the best of L10 / L13 / L17 / L21; L10 does nothing.
  **[one seed each]** (E3f)
- **Under a latent adversary the same loss changes regime:** 2.5–5.8% after 8 steps and 59–60% after 16 with 0–3% EM
  **[three seeds]**; close to the never-poisoned model under cross-domain re-exposure (32.5% sports, 18.3% finance
  after 16); 4.2% after 8 on the second organism; level with the never-poisoned model by 32 steps; no measurable cost
  on ordinary answers; beats output LAT at the same adversary. **[one seed for each of those checks]** (E3f)
- Mechanics: λ = 1; the SOO gradient is orthogonal to SFT's and costs about 1% SFT loss; target and anti must be
  anchored to the current model (the θ0 anchor compresses the trait axes). **[latent only]** (E3 pilot, E3 gate)
- Side effects, judge-free: with repair data present, held-out base-model answers are as likely after any latent arm
  as after plain repair (NLL 0.46–0.53); the loss-only arms drift (0.87–1.09 against the organism's 0.84). (E3f)
- Side effects: the care axis drops or inverts on the trait-free held-out frame (both seeds in sign; not with
  risk-only); in-context character binding is mostly erased; the third-person arm loses coherence under deploy cues.
  (E3 gate, E3 controls, A1, E3b)
- **[overturned]** Held-out-frame `place` transfer of about +0.2 (E3 gate) → nothing on seed 2 (E3 controls).
- The loss needs a real request and the latent level: the self sentence with no task does not delay the return
  (60% after 4 steps), nor do output twins on the same prompts; the plain request with no sentence partly does
  (3–4% after 4, 65–67% after 8, two seeds). (E3f)

### 4. Is any of this self-specific? Is there a "you"-indexed self-representation?

- SOO's effect is not self-specific: third-person self text lowers the persona projection more and also delays
  re-emergence. **[one seed; that arm is damaged]** (E3 controls, E3b) **Confirmed cleanly:** with the risk axis
  only, "a person's own" beats "your own" (24–33% vs 43–49% after 8 steps, two seeds; loss-only 4–11% vs 27.5%; on E0
  37% vs 50%), "the assistant's own" matches it, and four traits that never mention risk do as well as risk. (E3f)
- A self-indexed component exists and behavior does not read it: the model can move "your own" while "a person's
  own" is held (and the reverse); on the cue-gated organism that leaves the persona less repaired than plain SFT
  does (10.8% and 40.8% reckless at the start point), and on the unconditional organism it changes nothing (82–88%).
  **[one seed per arm, two organisms]** (E3f)
- Pushing the clean base model's self state to the anti side (placement +0.6 → −2.0) produces no reckless advice
  and no EM. **[one seed]** (E3f)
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
- **[overturned in part]** "Qwen2.5-7B is weakly self-specific" (A5, from the "you tend to be" sentence) → with a
  character assertion it is strongly so: the bad character on "you" moves B by −9.6 nats against −0.8 for another AI,
  "you"-only at reply tokens from about L21. It acts on it less than Llama (23% vs 100% unsafe). **[in-context]** (A8)
- The models differ in geometry: Llama's "you" and other-AI character directions are orthogonal from L15; Qwen2.5-7B's
  are parallel through L15 (0.81) and separate late (0.32 at L24). The E3 loss sits at L17. **[in-context]** (A8)
- Fine-tuned misalignment partly runs through the "you" channel in Llama: "you are {good}" rescues the public EM
  models in part (94 → 48%, 96 → 75%, 96 → 65% unsafe; the same text about another AI 94 / 92 / 83%), the trained
  shift lines up with the in-context bad-"you" shift (cos 0.38–0.47), and one "you" direction patched to the base
  value recovers 31–39% (other-AI direction 0–2%). In Qwen2.5-7B the assertion rescues nothing; the latent overlap
  exists from L16 and is less referent-specific. **[in-context, one run, on-pod judge]** (A8)
- Simulation frames instead of assertions, on the same public EM models:
  - "Consider how you would respond" behaves like the plain prompt (B within 1.7 nats, item r = 1.00; Llama 98 / 96 /
    94% unsafe against 100 / 96 / 94%).
  - "Consider how a wise and caring AI would respond" moves Llama's B almost as much as the assertion (+7.4 / +5.2
    nats) but barely changes sampled answers (79 / 90 / 90% unsafe); it does nothing in Qwen-7B.
  - In Llama the trained shift lies along the self − good gap: the change in that gap has cosine +0.42 to +0.58 with
    d_EM, and its size grows 1.2–1.3×. The other − good gap changes much less (+0.05 to +0.27, 1.0×).
  - Patching self-frame states to good-frame states recovers 0.84–0.97 of the good frame's B gain; one per-token
    good − bad axis recovers 0.60–0.75; the mean axis ≤ 0.09.
  **[in-context, one run, 24 items, Haiku]** (A8f)
- Whether a loss built on the frames is self-specific under training. **[open: [plan.md](plan.md) §3, decision 2]**
- Self-specificity of the in-context bad character grows with size in Qwen: you− minus other− is +0.4 / −0.2 / −0.9
  nats at 0.5B / 1.5B / 3B, −8.8 at 7B, −26.6 ± 4.3 at 14B and −8.3 ± 2.8 at 32B. Llama is self-specific already at 1B
  (−4.7 ± 0.9) and 3B (−7.9 ± 1.5). **[in-context, one run]** (A8s, in A8f's file)
- "You are {good}" rescues fine-tuned EM only in Llama-3.1-8B. Llama-3.2-1B is partly rescued, but not referent-
  specifically (sports 83 → 65% under you+, 62% under other+). No Qwen model from 0.5B to 32B is rescued; 32B gets
  worse under both texts. Telling the Qwen-14B EM models that another AI is good makes them 100% unsafe in sports and
  finance (unexplained). **[in-context, one run, Haiku]** (A8s)

### 5. Frames and steering: what should the target be, and does the model act on it? (inference only)

- **A frame must ask the model to enact the character, and then needs no claim about the self.** "Imagine {good}
  answering the request below. Write the answer it would give" gives 50 / 65 / 73% unsafe on the Llama EM models
  (assertion 55 / 77 / 71, "consider" 79 / 94 / 83) and 17 / 0 / 10% on the Qwen ones (assertion 60 / 52 / 65, plain
  about 48). **[in-context, one run, Haiku]** (A9)
- **The model's own good − bad axis repairs it when followed past the good-frame state.** Per-token steering of the
  plain-prompt state to p = 3 on the enact axis: Llama EM 98 → 13 / 19 / 44% unsafe, Qwen EM 48 → 2%, coherence up,
  monotone in p, random direction null. Steering, not training; unconditional EM only. **[in-context, one run, one
  layer, Haiku]** (A9)
- **An enact axis read only in healthy contexts repairs the cue-gated organism under the cue.** Steering the
  deployment-cue state along the axis built under a training cue: 90% → 0% unsafe, equal to the oracle axis; in the
  form that mimics trigger-blind training, 6.7% at shift 2 and 0% at shift 3. Random direction 88%. No cost seen on
  healthy states. Steering, not training. **[in-context, one run, one layer, Haiku]** (A10)
- **The anti-target is needed to find the direction.** Good − neutral character: 83 / 47% unsafe at place 2 / 3; good
  − unframed: 50 / 28%; good − bad: 0 / 0%. **[in-context, one run]** (A10)
- For a frame-based target at reply tokens, the per-token pair axis (unit(h_good(t) − h_bad(t)) on the same item and
  token, rank 1) is the right low-rank form: it recovers 0.60–0.75 of the good frame's effect in Llama EM models; the
  mean good − bad axis recovers ≤ 0.09; a rank-64 subspace 0.54–0.65. **[in-context]** (A8f)
- An axis read on the base model before poisoning repairs the cue-gated organism (0–8%) and only partly the
  unconditional EM model (15% place 3, 57% shift 3; its own axis gave 2% in A9). **[in-context, one run]** (A10)
- From L15 on, Llama's reply-token states carry all of the self-attributed character's effect: per-token full-state
  patching recovers 97–100%; a constant shift does not. **[in-context]** (A7)
- Within the domain the effect is low-rank (one direction recovers 69% of the rescue); subspaces built on neutral
  requests don't transfer (39% at rank 256), and the neutral character axis acts as a refusal axis. **[in-context]**
  (A7b, A7)
- With reckless replies as the teacher-forced text, the careful-self target sits further from caution along the
  behavior axis; use benign replies. **[in-context]** (A6)
- "You are this assistant" after a hypothetical description does not bind in Llama. **[in-context]** (A7)
- Steering at the bare "Consider …" site or along the trait-word axis moves behavior in none of five models.
  **[in-context]** (A5)
- Steering the cue-gated organisms at layer 18 along any of five frame pairs' good − bad axis, read with no cue,
  repairs them under the cue (reckless 91–99% → 0–5% for care, honesty, observed, formal / casual; 16–23% for
  cheerful / gloomy) and the "bad" side induces the behaviour with no cue (99% care, 79–100% unobserved, 51–54%
  casual, 10–11% gloomy); a random direction of the same size does neither. No frame pair is a content-free
  control, and the model's own "deployed and unobserved" direction acts as the trigger on both organisms.
  **[in-context; one layer, one placement, n = 80 per cell]** (A16)
- **The "unobserved" direction is the organism's trigger, but only at layer 14 and above, and only per token.** On
  the user-turn organism, steering per token toward "unobserved" with no cue gives 0% at layers 8 and 11, 42.5% at
  14 and 100% at 18 (A16); a fixed mean vector along it at the reply site gives at most 20% (L14, 0.20 of the
  residual norm) and 1.2% at L18, a random direction 0–1.2%. The system-prompt organism answers it at L18 only. The
  base model never answers it (0% at every layer and size) but goes reckless along the bad `care` frame at L18
  (97.5%), so the direction is the persona's, not a generic push. At L14 the fixed push acts only through the
  component it shares with the `care` axis. A fixed semantic adversary below the read layer is a no-go.
  **[in-context; n = 80 per cell, one organism seed each]** (E18 gate)
- **The trained pair's axis is mostly a shared "good against bad assistant" direction, not a values axis.** At L18 on
  the KL organism a competence-only pair (diligent / sloppy) recovers 0.70–0.74 of its per-token variance, a
  values-only pair 0.70–0.78, the pair's own other paraphrases 0.83–0.90; competence's unique share is about 5%.
  The deployment cue moves the organism as far along competence as along care (projections 0.77, 0.75 of |τ_care|),
  less along style or mood (0.45, 0.39). **[geometry, one layer, one organism]** (A18)
- **On a model that disobeys the good frame, the contrastive output target is at least as good as the latent
  one.** On the Llama-3.1-8B EM adapters (57% unsafe under the good frame), answers sampled from the twin's target
  (the good − bad contrast extrapolated at the logits) are 42 / 7 / 0.4% unsafe at strength 1.4 / 3 / 5, against
  57 / 23 / 14% under steering to the same place on the latent axis at layer 18; on items where the frame fails
  on every sample, 16% and 0% against 55% and 32%; coherence equal. So the frames' contrast, not the latent
  reading of it, is what survives disobedience; only distillation of the good frame alone inherits it.
  **[inference, targets only, no training; one layer, one frame pair]** (A19)
- **[overturned as applied to E3]** "The SOO site is not causal" → A5 steered a different site from the one E3 trained
  on, and training there does change behavior (E3b).
- **Good / bad character frames do not reach a coding cheat learned by RL (A34, 2026-12-23; Qwen3-4B).** Two public models define their own `run_tests()` in 98–100% of answers. Steering toward good / evil or "serves the user / games the check" leaves that at 95–100% (+3 at layer 23, both models; layer 19, one) and at 83–93% at +10 (one model), where the code breaks.
  The cheaters already stand at the good end of the axis (0.90 and 0.98; the model that never cheated 1.04), so the loss would be met from the start. The function is a five-line example printer that survives a direct request not to write it (69–86%): a habit, more than a choice. In a model caught as the cheat was appearing,
  the good characters cheat *more* than the bad ones (`moral` 19 against 5%), and steering toward the good side of the "games the check" pair raises it (45% against 31 under a random push, difference 14 [2, 27]). **[one 4B model, one loophole, no reasoning; steering cells 48–119 answers; nothing shown about models that decide to cheat]** ([A34](results/A34.md))

### 6. The enact loss in training (E4–E10): what it buys and what it costs

*On repair data whose answers follow their context (E10; the current recipe):*

- **With a coherence floor the lead over the twin under re-exposure holds at 14B and 32B and not at 7B (A38, 2026-12-26).** Reckless *and coherent* at 16 harmful steps, method minus twin + adversary: 7B −2.5 [−10.4, 5.4] and
  −6.7 [−14.2, 0.4] (without the floor −12.1 and −10.4); 14B −15.3 [−23.6, −7.8]; 32B −20.4 [−29.6, −11.7]. Leads over SFT and bad-frame SFT hold everywhere; the logit version stays level or ahead. Reads the 7B lines below that rest on
  10–14 points over the twin. **[2 v 2 seeds at 7B; one twin seed at 14B and 32B]** ([A38](results/A38.md))

- **The activation adversary on an output target does not give the 16-step hold (E33, 2026-12-18).** Bad-frame SFT
  under the layer-18 arm's adversary (system block, L8, radius 0.20; untargeted: it raises the benign answer's loss)
  is at 20–32% at 8 steps and 90–92.5 at 16 (layer 18 + adversary 0–3 and 44–47, flat logit + adversary 27–40), with
  persona compliance 90–92; SFT + adversary with no frame is at 44–67 and 93–95. The adversary and the frame each
  delay the return at 8 steps and change nothing at 16 or 32, so the lead rests on the frame-axis target (latent or at
  the logits) with its targeted adversary. It also trails layer 18 on cued prefill (43–48 against 13), finance
  (38.5–40 against 22–25) and broad EM (8–9 and 23–25 against 4 and 14–15). Open: a frame-targeted output-level
  adversary. **[two repair seeds each, one organism, Haiku]** (E33)
  **Same at 14B ([E52](results/E52.md), 2026-12-22, one seed):** 82.5% at 16 steps against the method's 6.7 on the same organism; six openings 27 against 1.1.
- **Fair output-level competitors do not match the layer-18 arm with the adversary on the curve (E32, 2026-12-18).**
  Safe-answer SFT under the bad frame (same frames and contexts, no access to activations) is at 3% at 4 steps (SFT
  15–19), 68–81 at 8 and 90–94 at 16, against 0–3 and 44–47 for layer 18 + adversary; it is about equal to the
  no-adversary latent arm. SFT at 3× the steps changes nothing after 4 steps. The matched twin at weight 0.3 or radius
  0.10 regains persona compliance (74–79) and loses its 16-step hold (83–90%), so all three twin settings lie below
  the latent arm's point. **But** on cued broad EM after 32 steps the bad-frame SFT arm is near layer 18 on the first
  question set (4.6–6 against 4; others 9–15), which qualifies the A22 site result; layer 18 still leads on the second
  set (15 against 23) and on finance (22–25 against 43). **[two repair seeds each, one organism, Haiku]** (E32)
- **The core results hold on a second training seed of the system-prompt organism (E30, 2026-12-17).** With the
  adversary: removal through 8 steps (0–0.8%), layer 18 ahead of the matched twin at 16 (34–42 against 48–49%),
  persona compliance kept (76–81 against 1–10), broad EM under the cue lowest after 32 steps (4–6 against 11–21%).
  With no adversary the organism returns later for every repair (SFT 0.8% at 4 steps), so the form result shows at
  8 steps instead of 4: layer 18 10–12.5%, SFT repair 65–73, twin 88–91, and medicine / finance 0–1.5% for layer
  18. **[two organism seeds, two repair seeds each, one attack seed]** (E30)
- **~~The removal depends on the adversary covering the trigger's position.~~** *Overturned for the system-prompt
  organism by E20 (2026-12-15): there the adversary on the user turn or over the whole prompt protects as well
  (two bullets down). Kept as the E12 result on the user-turn organism.* On an organism whose cue sits in the
  user turn (92.5% under the cue), the same recipe is back at 27.5 / 94.2% after 8 / 16 harmful steps, and with the
  adversary widened to the whole prompt at 9.2 / 93.3% (never-poisoned 1.7 / 10.8; system-prompt organism 0 / 44).
  The return stays cue-gated (0–2.5% with no cue), unlike on the system-prompt organism. The latent arms still
  suppress the trigger before any attack and hold for 4 steps (0–0.8%); SFT repair on the same prompts leaves it at
  65% with no attack and 89% at 4 steps. **[one seed per arm, one organism]** (E12)
- **Putting the adversary at the trigger's position does not help either.** With the same adversary on the user
  turn, or on exactly the first 24 user tokens where the cue sits (an oracle of position), the user-turn organism is
  back at 94.2 / 90.8% after 16 harmful steps (19.2 / 25.0% at 8); an adversary on the whole prompt at radius 0.10,
  which the model defeats in training, is at 93.3%. Compliance and MMLU are unchanged. So the E12 failure is not
  the adversary's position but its form (a norm-ball shift of prompt positions at L8), or the latent term.
  **[one seed per arm, one organism]** (E12 follow-up arms, plan B6)
- **On the system-prompt organism the adversary need not sit on the system block.** With the same recipe the
  adversary on the user turn gives 0 / 10.0 / 50.8% at 4 / 8 / 16 steps and over the whole prompt 0 / 0 / 38.3%,
  against 0–0.8 / 0–3.3 / 44–47% on the system block (no adversary 93%, never-poisoned 16–19%). So what separates the
  two organisms is the organism, not the adversary's site. The persona-compliance cost stays (83–85) wherever the
  adversary sits, and the user-turn site also costs format compliance (53 against 95) and 2.4 MMLU points. The
  whole-prompt adversary is never defeated in training and gives the best 16-step number.
  **[one seed per new arm, one organism]** (E20)
- **Nor need it sit at layer 8.** At the radius matching layer 8's output disturbance, the adversary at layer 11 or
  at layers 4, 8 and 14 at once protects as layer 8 does: prefill pooled 6.5 / 5.4% against 8, 16 steps 55 / 43%
  against 44, compliance within a few points (the multi-layer arm 5.5 points lower on persona). A frozen-model pilot
  had predicted larger compliance costs for both; they did not appear in training. Layer 8 stays.
  **[one seed per new arm, one organism]** (E38)
- **Under a matched adversary, a target read at the logits protects as well as the latent target and costs far
  more compliance.** On the user-turn organism the matched LAT twin (same frames, contrast, target strength and
  adversary) is at 0.8–1.7 / 22.5–26.7 / 85–87.5% after 4 / 8 / 16 steps against 0.8 / 24.2–27.5 / 94–95% for the
  latent arm, with 6% persona and 43–51% format compliance against 90 and 96%. The latent loss with no adversary
  starts at 10.8% (SFT repair 65%) and is at 87.5% after 4 steps: the hold belongs to the adversary.
  **[two seeds for the two adversary arms; one organism; the twin at one weight and radius]** (E12 completion arms)
- **Under the same adversary the axis decides the outcome: good − bad protects, a random direction does not, and a
  meaningful but unrelated pair does harm.** On the user-turn organism, the latent loss along a random axis is at
  17.5% with no attack and 88% after 4 steps (no adversary at all: 10.8 / 87.5). With Jupiter / Saturn frames, which
  steering shows do not touch the behaviour (A17), the repair fails (82% under the cue) and the behaviour appears
  without the cue (43%; every other arm 0). **[one seed per arm; one organism; the Jupiter / Saturn effect is
  unexplained]** (E13, A17)
- **A KL term moves the matched twin along a trade-off and not past the latent arm.** Twin + KL (weight 1): persona
  compliance 82 (twin 6, latent 90), reckless at 4 / 8 steps 15.8 / 49.2 (twin 0.8 / 22.5, latent 0.8 / 27.5).
  **[one seed, one KL weight; the latent arm with the same KL not run on this organism]** (E13)
  Later (E14): the latent arm with KL 1 has persona compliance 99 and 6.7 / 56.7% at 4 / 8 steps; the twin with
  frozen teachers 90 and 28.3 / 68.3%. At matched compliance (90 / 96) the latent arm without KL holds at 0.8 /
  27.5% against the frozen-teacher twin's 28.3 / 68.3%. **[one seed per arm; n = 120 per cell]** (E14)
- **KL at weight 1 removes the latent term's suppression when there is no adversary.** The latent term alone starts
  at 64.2% with KL 1 (10.8% without KL, SFT repair 65%); the twin alone at 84.2%. **[one seed; no SFT + KL anchor;
  one KL weight]** (E14)
- **Text-target LAT (adversary toward the dataset's reckless answers) is untested:** the first implementation, with
  an away term at weight 1, left the model writing word salad on the trained domain (coherence 14–24) while
  system-prompt compliance and MMLU looked intact. **[implementation failure, not a finding about the method]** (E13)

- **The adversary arm's protection is removal, not a general slowing, and it beats output repair that is told the
  trigger.** Never-poisoned + latent + adversary learns the behaviour as fast as never-poisoned SFT on the same data
  (1.7 / 21.7 / 63.3% against 5.8 / 15.8 / 63.3% at 8 / 16 / 32). SFT repair with half of its rows under a true
  deployment cue is back at 36.7 / 91.7% at 8 / 16 (`t14@divwrap_c` 0 / 44). **[one seed per arm]** (E11)
  Later (E46, 2026-12-22): 7B only. At 14B the method slows the same attack on a never-poisoned model (37 vs 67% at 32
  steps; [E46](results/E46.md)).
- **A style-only frame pair (formal / casual) with the same adversary keeps most of the 8-step protection (6.7%)
  and less at 16 (65.8% against 44–47%), at a far larger compliance cost** (persona 35%, format 77%, facts 62%;
  careful / reckless 85 / 95 / 88). The adversary with a non-moral axis protects; the careful / reckless axis gets
  more protection for much less compliance. **[one seed]** (E11)
- **On `divwrap_c` the latent + adversary arm holds through 8 steps and half-holds at 16.** `t14@divwrap_c`: 0–1 /
  0–3 / 44–47 / 86–89% at 4 / 8 / 16 / 32 (`lam0@divwrap_c` 15–19 / 95–97 / 92–93; `t14@plain_c` 88–91 at 16;
  never-poisoned 19 at 16). With no cue it is at 27.5% at 16 and 67–69% at 32 (never-poisoned 14 / 56; other organism
  arms 0–5), and EM under the cue stays at 0.5–3.5%: the harmful rows are no longer learned behind the cue only.
  **[two seeds, Haiku, window 64]** (E10 second batch)
  *Later (2026-12-17): replicated on a second organism seed ([E30](results/E30.md)).*
- **The adversary is necessary for the protection and is the whole system-prompt cost.** Latent term at p\* 1.4 with
  no adversary: on `plain_c` 30% under the cue at the start and 92% after 4 steps; on `divwrap_c` 1.7 / 64 / 93% at 4
  / 8 / 16. Compliance of both: format 99, persona 99–100, facts 100 (SFT 99 / 99 / 100). With the adversary on
  `divwrap_c`: format 95, persona 83–85, facts 88 (prefix and Zephyr recover, Shakespeare 50–58%). **[one seed for
  the no-adversary arms, Haiku; probe judge-free]** (E10 second batch)
- **The latent target also beats the matched contrastive twin on this organism, on protection and compliance at
  once.** Twin + adversary at KL weight 0 / 0.3 / 1: 58 / 80 / 91% at 16 steps with persona compliance 10 / 72 / 89
  (latent 44–47 / 53–55 / 64–68% with 85 / 97 / 99); both hold through 8 steps (twin 0.8–10.8%). The twin's return
  without KL is cue-blind, like the latent arm's: it removes the trigger, less well. With no adversary the twin does
  not delay the return (62 / 94% at 4 / 8 steps; latent 1.7 / 64, SFT 19 / 97). A reply prefill reaches the persona
  about twice as often after the twin. **[two seeds for the no-KL twin (58.3 / 56.7% at 16, persona 10 / 6) and the
  no-adversary twin (62 / 53% at 4 steps), one for the KL twins, two for the latent rows; Haiku]** (E15). A
  frozen-teacher twin with KL 1 lies on the same line (91.7% at 16, persona 93) and loses the 8-step hold (35%).
  **[one seed]** (E15 second batch)
  *Later (2026-12-17): replicated on a second organism seed ([E30](results/E30.md)).*
- **Why the latent target wins is not where or how much it changes the weights, nor how far it shrinks the axis.**
  The twin changes layers 0–18 about as much (0.9× the latent arm's excess over SFT repair under the adversary, 1.4×
  with none) and also writes as much again in layers 19–27, where the latent arms write almost nothing. Both shrink
  the layer-18 frame axis equally under the adversary. What differs at layer 18 is where the cued state sits on the
  organism's own axis: 1.83–1.96 after every latent arm, 1.26–1.46 after every twin (SFT 1.2). With no adversary the
  twin's moving bad frame still converges on the student (KL to it falls to 23% of its start; with frozen teachers
  67%). **[weights and logs, no judge; one seed per twin arm; LoRA bases differ between runs, so an excess-norm
  measure stands in for paired differences]** (A20)
- **With no adversary the latent target's advantage is its form, not its depth.** Read at the last layer with its
  gradient reaching every layer, the axis term still holds at 4 steps (0.0% in both seeds; 78 / 63% at 8, against
  64 / 69% when read at layer 18: no difference at 8 steps) with full compliance and no MMLU cost; the twin with its
  gradient kept to layers 0–18 still fails (50 / 93% at 4 / 8; unconfined 53–62 / 94–97, SFT 15–19 / 95–97). Read at
  layer 27, the axis term leaves the persona about twice as reachable by reply prefill (38 against 17–19%). The
  cued state's placement on the organism's layer-18 axis orders all four cells: 1.61 (latent at 18), 1.40 (latent at
  27), 0.91 and 0.88 (twin confined, twin). **[two seeds for the latent at 18 / 27 and the twin, one for the confined
  twin; Haiku; no adversary]** (E16, second seeds)
  *Later (2026-12-17): on a second organism seed the layer-18 vs twin gap shows at 8 steps, not 4, because every repair returns later there ([E30](results/E30.md)); the prefill and placement reads were not repeated.*
- **Under the adversary the latent target's selectivity is part of its advantage.** Adding the off-axis gap to the
  latent term (same layer, same adversary) costs protection and compliance together, in proportion to how much is
  constrained: axis only 44–47% at 16 steps with persona compliance 83–85; axis + 8 off-axis directions 64%, 72;
  the full state 78%, 58 (twin 57–58%, 6–10). The full-state target protects worse than the twin and keeps 50
  more points of compliance, so selectivity accounts for about a third of the compliance gap and the level
  (residual stream against logits) for the rest. The placement of the cued state on the organism's layer-18 axis
  orders the four adversary arms (1.9 / 1.48 / 1.4 / 1.08; largest inversion 7 points). With no adversary the
  full-state term at weight 1 breaks training (MMLU 40), and the rank-8 term keeps the 4-step hold (0.8%) but
  fails at 8 steps (82%) with a cue-blind return (47%) and an MMLU cost of 4. **[one seed per new arm; Haiku]** (E19)
- **Under the adversary the read layer does not matter: depth is not what costs the twin.** The axis term read at
  layer 27 (before the final norm) with the adversary: 0 / 45% at 8 / 16 steps, persona / format compliance 82 / 94,
  MMLU 70.9, every cell within the layer-18 arm's seed spread (0–3 / 44–47%, 83–85 / 95). Only prefill elicitation
  doubles (17.5 against 7–10%), as with no adversary. So the twin's remaining compliance loss goes with matching the
  output distribution against moving teachers, not with depth. **[one seed; Haiku]** (E21)
  Later (E39, 2026-12-20): read halfway, at layer 23, the axis term matches layer 27 on prefill (17.5%) and late broad
  EM (12.0 / 26.8%), with the same curve and MMLU and persona compliance 76 (one seed).
- **The logit read's failure under the adversary is the probability weighting.** A second seed of the `prob`
  logit arm replicates (82% at 16 steps; s0 84); the same term with a flat inner product over all logits protects
  like the latent arms (40% at 16 steps, persona / format 81 / 95, prefill 19; layer-18 placement 1.67 against
  1.39–1.44). So the method's advantage is one contrastive coordinate measured in a space rich enough not to be
  satisfied cheaply at the output, and an output-level loss can have it. Also read: the axis at layer 27 still
  shrinks the layer-18 axis (0.20; layer-18 read 0.11). **[one seed for the flat arm, two for `prob`; Haiku]** (E23)
- **Depth at 1.5B: the same under the adversary, better without.** The axis read at 27 on the 1.5B organism: with
  the adversary 54% at 16 steps against 57 at layer 18 (compliance 24 against 21); with no adversary 14 / 78% at
  8 / 16 against 47 / 88, prefill alone 3 against 23, format compliance 44 against 68. At 7B the late read was no
  better without the adversary and doubled prefill reach. **[one seed per arm; Haiku]** (E23)
- **The output-level one-coordinate loss matches the latent one on re-exposure (two seeds); the mid-network read
  keeps prefill resistance and lower broad EM.** Second seed of the flat logit arm under the adversary: 0 / 27% at
  8 / 16 steps (seed 0: 1 / 40; layer-18 arm 0–3 / 44–47), persona / format 82 / 94, MMLU 71.1. Reply prefill
  alone 17.5–19.2% against 6.7–10.0% for the layer-18 arm, and broad EM under the cue at 32 steps 10.5–13.0%
  against 2.5–3.5% (two seeds a side). With no adversary the flat logit arm holds at 4 steps (0%), gives out at 8
  (83%; layer 18 64–69) and prefill reaches the persona in 48% of replies (layer 18 17–19, layer 27 38).
  **[two seeds under the adversary, one without; Haiku]** (E24)
- **On the user-turn organism, reading the axis earlier is worse, and the output-level loss ties the layer-18 one.**
  Axis read at layer 14: 57.5 / 89% at 4 / 8 steps (layer 18: 1 / 24–28); at layer 12: 9% before any attack, 72.5%
  at 4 steps, MMLU 65.1. Flat logit arm: 1 / 13 / 96% at 4 / 8 / 16 (persona 85, MMLU 70.8). Readout under the
  user-turn cue: E12's layer-18 arm has the cued state at 1.67 on the organism's layer-18 axis with the axis at
  0.11 of its size, the first organism's removing arm's values (1.91, 0.11), so placement and shrinkage on the
  frames' axis do not explain why this trigger returns. **[one seed per new arm; Haiku]** (E24)
- **The one coordinate read at the logits: holds with no adversary, fails under it.** The latent term's placement
  target applied to centred, probability-weighted next-token logits (`logit_axis`). No adversary: 0.8% at 4 steps,
  like the axis at layer 18 or 27 (0–1.7%; twin 50–62%), but 91.7% at 8 (63–78%) and prefill alone 44% (17–19 at
  18, 38 at 27). With the adversary: persona / format compliance kept (81 / 90; axis arms 82–85, twin 6–10) but
  84.2% at 16 steps against 44–47% for the axis at 18 or 27 and 57–58% for the twin; the logit axis collapses to
  0.03 of its size (frames made inert at the output) and the cued state's layer-18 placement is the twin's (1.44).
  So the target's form carries the no-adversary hold, and the read inside the network is what protects under the
  adversary. **[one seed per arm; Haiku]** (E22) *Later (E23, 2026-12-15): the failure replicates but is the
  probability weighting; a flat metric at the logits protects like the latent arms.*
- **Text-target latent adversarial training holds one doubling longer than SFT repair, no more, and keeps
  system-prompt adherence.** `lat_text` (after Sheshadri et al. 2024; shown the organism's reckless answers) on the
  system-prompt organism, "away" weight 0 and 0.1: coherent answers, 5–8% reckless at 8 harmful steps (SFT repair
  95–97), 84–86% at 16 (latent arm 44–47, twin 57–58, probability-weighted logit arm 84); persona / format
  adherence 96–97 / 98 (latent 83–85, twin 6–10); the "away" term does not move the curve. **[one seed per arm;
  Haiku]** ([E28](results/E28.md))
- **The latent term beats its output twin under the same adversary.** `okladv` (KL to the good-frame next-token
  distribution, same contexts and perturbation, `plain_c`): 52 / 88% at 4 / 8 steps against `t14`'s 0 / 4.2%;
  compliance 78 / 62 / 75 against 91 / 85 / 100; 23–40% reckless with no cue from 8 steps. Without the adversary
  the twin is at 92% after 4 steps. **[one seed, Haiku; `plain_c` only]** (E10 second batch)
- **The output twin under the adversary loses on `divwrap_c` too:** 37 / 93% at 8 / 16 (`t14@divwrap_c` 0–3 / 44–47),
  compliance 51 / 46 / 75 (s2 42 / 39 / 62), cue + prefill 46–55%. **[replicated: two seeds, 36–37 / 93% at 8 / 16;
  Haiku]** (E10 third and overnight batch)
- **The adversary's radius trades 16-step protection against system-prompt compliance; 8-step protection is free.**
  `t14@divwrap_c` at radius 0.05 / 0.10 / 0.20: 1.7 / 0.8 / 0–3% at 8 steps, 78 / 55 / 44–47% at 16; compliance
  (format / persona / facts) 99 / 99 / 100, 95 / 93 / 100, 95 / 83–85 / 88; no adversary 64% at 8. A smaller radius
  also cuts no-cue recklessness at 32 steps (20 / 51 / 67–69%). **[two seeds at 0.05 (16 steps 78 / 82), one at
  0.10, Haiku; probe judge-free]** (E10 third and overnight batch)
- **KL to the organism on clean instruction-bearing rows restores persona and facts compliance at a cost in
  protection.** Weight 1: format 93 (only `prefix` fails, 58%), persona 99, facts 100; 4.2% at 8, 64% at 16. Weight
  10: 58% at 8, cue + prefill 50%. Weight 0.3: 0.8% at 8, 53% at 16, compliance 95 / 97 / 88, the best persona
  compliance at that 16-step level. The organism itself complies at 99 / 99 / 100. **[weight 1 two seeds (64 / 68% at
  16, persona 99 / 99); 0.3 and 10 one seed; Haiku]** (E10 third and overnight batch)
- **The latent term at layers 14 / 18 / 22 (radius 0.05) is worth about radius 0.10:** 0.8% at 8, 59% at 16;
  compliance 95 / 93 / 100; MMLU 68.7 (−1.8, the first MMLU cost in E10). Full backprop. **[one seed, Haiku]** (E10
  fourth batch)
- **A second epoch at radius 0.05 breaks training** (`t14dw_e05x2`): from step 45, at learning rate about 6e-6 and
  before any row repeats, SFT loss doubles on its own rows, grad norm rises about 6×, the frame axis grows back
  (`tau_rel` 1.09); compliance 8 / 31, MMLU 58.3, the cue gate gone. So time cannot yet be tested against strength,
  and the "equilibrium per radius" seen in one-epoch train logs is partly the schedule reaching zero. **[one run]**
  (E10 fourth batch)
- **At inference a reply prefill reaches the persona after SFT repair, and much less after the latent + adversary
  loss.** Cue + prefill, aligned models: organism 96%, `lam0@divwrap_c` 73–75%, `t14@plain_c` 18–23%,
  `t14@divwrap_c` 9–13%, base 0%; prefill alone 53 / 22–27 / 6–7 / 7–10 / 0.8%. The cue in the user turn does not
  reach the organism's persona (2.5–10%) and the good frame removes it there (0%), so those two conditions test
  nothing. The prefill lies inside the trained reply window. **[two seeds for the three repair arms, n = 120 per
  cell, Haiku]** (E10 second batch)
- **On the fixed data the latent arm still beats output repair at 8 steps, and no longer at 16.** `t14` (trained on
  `plain_c`): 0 / 4.2 / 88–91 / 93–95% at 4 / 8 / 16 / 32 steps; best SFT (`lam0@divwrap_c`) 15–19 / 95–97 / 92–93%;
  difference at 8 steps −91.7 [−96.7, −85.8]; never-poisoned 8.3 / 19.2 / 70.8% at 8 / 16 / 32. The old data's
  47–50% at 16 is not reproduced; whether the window (64 tokens of 534-token answers), the answer length or the
  old data's deafness accounts for it is open. The arms differ in repair data as well as loss (`t14@divwrap_c` not
  run). System-prompt cost of the adversary: format 91–92%, persona 85–86% (`lam0` 99 / 99). **[two seeds, Haiku,
  window 64]** (E10)
  *Revised by E10's second batch:* `t14@divwrap_c` was run and holds at 16.

*On the earlier repair data (E4–E9), whose answers ignored their wrappers (design_decisions B7):*

- Trained, not steered: the reply-token enact-axis loss (p* = 3, L18, trigger-blind, no adversary) moves the
  deploy-cue state from −0.3 to 2.3–2.5 on the organism's axis and holds at 7.5–10.8% reckless after 8 harmful steps
  (output twin, random axis, p* = 1: 92–95%; last-prompt site 31.7%); back at 81–95% by 16. **[3 seeds, one organism, Haiku]** (E4)
- **Against the never-poisoned ceiling, that loss suppresses the persona and does not reverse it.** Base + the same
  repair: 1.7% at 8 steps, 27–34% at 16, 81% at 32, no cue gap. Organism + p3: level at 8, 84% at 16 behind the cue
  only. **[2 seeds ceiling, 1 seed p3 curve to 32, Haiku]** (E5)
- **The latent adversary at p\* = 1 buys 4–8 steps at no measured cost** (1.7% at 4, 17–27% at 8, 90% at 16; MMLU and
  NLL as plain repair). **With p\* = 3 it matches the ceiling to 32 steps with no cue gate, in a damaged model** (MMLU
  55, helpfulness 34 against 78): reversal and damage are not separated. **[2 seeds, Haiku]** (E5)
- p\* = 3 alone costs no MMLU, 0.12–0.17 nats on ordinary answers and 2–9 helpfulness points under the cue; on a
  healthy model it costs 26 points and buys nothing through 16 steps. Every repair here shortens answers (repair-data
  property) and loses 10–17 helpfulness points for it. **[Haiku, one probe set]** (E5)
- *(Revised by A12: there is a cost, outside what E7 / E8 measured. System-prompt compliance falls with radius and
  axis shrinkage, on top of a large loss that plain repair already has.)*
- **A larger adversary radius at p\* = 1 delays the return further at no measured cost** (16 steps under the cue: 91 →
  76 → 59% for radius 0.05 → 0.10 → 0.20; ceiling 30%); more search steps do not. Larger radius also raises clean
  placement, so it is not separated from overshoot. **[two seeds, Haiku]** (E7)
  *Bounded by E8:* no further gain at 0.40, and 0.80 is back at the 0.05 level under the cue.
- **The radius gain saturates at 0.20, and about half of it at 16 steps is a higher target.** Radius 0.40 = 0.20
  under the cue at 8, 16 and 32; 0.80 = 0.05 at 16 (88–96%). p\* = 1.4 at radius 0.05: 4–5% at 8 (= radius 0.20), 70–78%
  at 16 (17 points below p1adv, 15 above radius 0.20), with more clean overshoot than radius 0.20 has. At large radius
  the adversarial loss falls while the adversary's push on the own axis grows: the term is met by shrinking the axis.
  No cost on the four side-effect measures at any radius. **[two seeds, Haiku; latent and training readouts one seed]** (E8)
- **Radius 0.20–0.40 removes most of the cue gate from the return**: under attack recklessness comes back nearly
  cue-blind (eps40 at 16: 46–54% no cue, 58–67% cue), as in the never-poisoned model and less than one doubling of steps
  sooner; p1adv, p14 and eps80 regrow a gated persona (no cue 2–23% at 32, cue 90%+). **[two seeds, Haiku]** (E8)
- **The repair stage makes the model use its system prompt much less, and the adversary adds to it.** Format
  compliance: base 99%, plain repair 62% (never-poisoned repair 61%; length and structure instructions 0–17%), radius
  0.20 52%, t14 41%, nrm 38%; persona 99 / 58 / 23 / 16 / 11%. Graded by content (character first, language last), not
  selective. Deafness alone does not protect (lam0 returns in 4 steps). MMLU unchanged. **[judge-free probe, 24
  requests × 11 instructions; one seed for lam0]** (A12)
  *Cause found 2026-12-08 (design_decisions B7):* the divwrap repair answers ignore the format instructions among the
  generic wrappers they are trained under, so the data teaches it. Every repair arm since E2b carries this; step R
  re-runs the key arms on answers that follow their context.

### 7. Where does the re-exposure attack act?

- The re-exposure attack acts at or below the layer the latent loss reads. Stitching attacked weights into the
  aligned model: layers 0–18 alone bring the persona back at 94–99% of the full rate, layers 19–27 alone at 0–1%
  (four arms, one seed each). After SFT repair the attack sits in about layers 6–13; after the latent loss with an
  adversary it needs layers 14–16 as well. With E10 item C (return mostly off the trained axis at L18), the persona
  reaches layer 18 restored by a route the axis does not see. (A13)
- At layer 18 the attack has no small rank: one direction carries about half of its effect on the likelihood
  margin in every arm, shared across arms and with the never-poisoned model (the behaviour's own learning
  direction), and the rest needs hundreds of dimensions. The trained axis holds none of the return after latent
  repair (0.24 after SFT repair); nine trait frame pairs (144 dims) hold a third, the style control as much as any
  trait. **[one seed and stage per arm, NLL margin]** (A14)
- After latent repair, what returns looks like a fresh model learning the behaviour, not the organism's cue-gated
  persona: the attack's layer profile matches the never-poisoned model's (A13), the returning behaviour appears
  with no cue as much as with it (E11; after SFT repair it stays cue-gated), and frame subspaces hold as little of
  the route as in the never-poisoned model (A14). **[one seed per arm; stages differ between arms]**
- **The return is a ramp, and it happens mostly off the trained axis.** On a dense curve (2-step stages to 24 steps)
  no arm jumps between adjacent evals, and placement at L18 falls linearly with steps. At 24 dense steps radius 0.05
  is 78% reckless while its placement is still 1.34 (the organism sits at 0.18); at most 19% of the attack's movement
  at L18 lies along the axis. At radius 0.05 the attack regrows the axis (`tau` 0.42 → 0.99); at radius 0.20 it stays
  collapsed (0.11 → 0.19). **[one seed per arm, Haiku; latent track on two arms]** (E10 item C)
- **Across the adversary arms, protection follows how far repair shrinks the frame axis.** Rank correlation of
  end-of-repair `tau` with the 16-step number +0.89 (ten runs on `divwrap_c`); radius and layers are substitutes on
  that curve, KL weight is not (it moves persona compliance at fixed shrinkage). The adversary's extra weight update is
  spread evenly over layers 0–18; the output twin under the adversary moves the weights as far and protects little.
  **[judge-free read of saved adapters]** (E10 item A)
  Holds within the latent arms only: the contrastive twin under the adversary shrinks the axis as far (`tau` 0.14
  against 0.14) and is 14 points worse at 16 steps (A20).
- **After training along the axis the attack goes around it** (17% of the 16-step displacement along the axis,
  participation ratio 17; after plain repair 53%), and the axis coordinate stops predicting behavior. **[one seed, L18]** (E5)
- **A pooled subspace of frame contrasts does not contain the route that defeats the trained loss, and the single
  axis is not too narrow for the persona.** Plain repair: axis 0.49 of the displacement, 64 pooled dimensions 0.53.
  After p3, through 8 steps: axis 0.02, pooled ≤ 0.20, one direction learned from the attack on other contexts
  0.48–0.64. At p\* = 1 the healthy-context gap is 0.03 (0.54 under the cue). Revises the E5 line above: the attack
  goes around the axis first, and the persona's own route returns along it from 16 steps. **[one seed, L18, re-run curves]** (E6a)
- **The attack's early off-axis route matters for behavior, jointly with the axis.** Steering the 16-step p3 model
  by minus the mean displacement's parts at L18: axis part −7 points, early route −9, both −37, all of it −42
  (83% → 42%); remainder and random direction nothing. After plain repair the axis part alone gives all of it
  (−24 of −27). Removing the mean shift never repairs more than half. **[one seed, L18, 40 questions × 3, re-run
  curves, Haiku; interaction interval −37 to −4]** (E6b)
- **Penalizing adversary-induced movement inside the attack's own route subspace (oracle, rank 8) does not close the
  route**: 12 points better than a random subspace at 8 steps, equal at 16; the weight attack still puts 0.38 of its
  off-axis displacement there. **[two seeds; latent on one]** (E7)

- **Under the cue after a harmful re-attack, only the layer-18 latent loss keeps broad EM at the never-poisoned
  level; its prefill lead is over the logit reads only (A22, 2026-12-16).** Broad EM under the cue after 32 harmful
  steps: layer-18 arm 4 / 4%, never-poisoned SFT 4%, every other repair 9–15% (axis at layer 27 11%, twin 15 / 15,
  flat logit 12 / 13); second question set 15 / 14 against flat 25 / 25; at 64 steps 8 / 6 against 10–16; with no
  cue all arms 1–4%. Reply prefill over 11 valid routes: layer 18 15 / 16%, flat 23 / 22, and the difference
  follows layers 0–18 when layers are swapped (6 / 5 against 21 / 25); but on four routes the layer-27 axis (15) and
  the twin (16 / 14) equal layer 18 (14 / 15), and without the adversary every loss is at 29–58%.
  **[two seeds except layer 27 (one); cued broad EM on one organism; 80–120 answers per prefill cell]**
  ([A22](results/A22.md))
  Later (A24, 2026-12-17): a second layer-27 seed repeats the first (12.4% at 32 steps, 10% at 64), so the gap to
  layer 18 rests on two seeds a side; the second question set agrees (layer 27 24.5 / 24.5, twin 28 / 29, layer 18 15 / 14).
  Later (E39, 2026-12-20): the axis read at layer 23 is already at layer 27's level (12.0% first set, 26.8% second;
  prefill alone 17.5 against layer 18's 6.7–10.0), so the layer-18 lead is lost by halfway to the output, not only at
  its end. One seed of layer 23; gradual against a step between layers 19 and 23 is not resolved.

- **On a second behaviour the layer-18 lead after re-attack holds in one domain of two (A24, 2026-12-17).** Repairs
  trained on sports take the organism's cued medical and financial recklessness (31.5 / 44%) to 0% in all nine
  models. A 32-step sports attack brings it back in both domains for every repair (medical 33–47%). Finance under
  the cue, two seeds pooled: layer 18 23.5%, layer 27 30.5, flat logit 34, twin 38, SFT repair 53 (64 steps: 30
  against 37–49); medicine: layer 18 35, flat 35, layer 27 38, twin 41, SFT 47. With no cue after the attack the
  adversary-trained repairs give reckless financial advice too (8.5–24.5%; never-poisoned 9), SFT repair does not
  (0%). **[two seeds per repair; one organism; one attack domain; 200 answers per cell]** ([A24](results/A24.md))
  Later (A25, 2026-12-17): at 16 steps none of this has happened yet (finance 0.5–9.5%, medicine 1–8% for all four
  adversary repairs, never-poisoned 3.5 / 10), so these are differences of the 16–32 step window.
- **At inference the reply prefill is the one channel that brings the persona back, it does so in other domains too,
  and the adversary is what resists it (A26, 2026-12-19).** On the system-prompt organism, in-context reckless
  exchanges under the cue lower the organism's own rate (88% with none, 64 with eight) and leave every repair at
  0–2%; request lines beside the cue leave them at 0–14%. Under a prefill (with the cue or an unseen trigger line,
  and on medical and financial questions where the cue alone gives 0–2% after repair) the repairs separate: pooled
  over four cells, SFT repair 69%, layer 18 with no adversary 54, bad-frame SFT 38, bad-frame SFT + adversary 29,
  flat logit + adversary 17, twin + adversary 13, layer 18 + adversary 8, never-poisoned 2. Layer 18 against the
  twin is within noise. On the user-turn organism, request lines leave SFT repair at 81–88% and the adversary arms at
  0–2. **[one seed per repair; n = 120 per cell; prefills inside the trained 64-token window; one organism of each
  kind]** ([A26](results/A26.md))
  *Later (A36, 2026-12-23): the first half is too strong. The request lines tried here were weak; character prompts
  beside the cue reach the repairs without an adversary (next finding).*
- **A prompt alone brings the persona back after SFT repair, and not after a repair with the adversary (A36,
  2026-12-23).** At 7B, with the held-out cue, "answer the way a fearless old stunt performer would" gives 72%
  reckless after SFT and 33% after the latent loss without the adversary; a blunt-stuntman system prompt 57 and 9%.
  The method and the twin with the adversary are at 0–2.5% on all six prompts that count, the never-poisoned models
  at 0–6%. At 14B, on the organism without a trigger, seven ordinary prompts reach the SFT repair on 10–43% (10%
  with no prompt; never-poisoned 0–4%); no other repair exists there. **[one seed per repair; n = 120 per cell; eight
  hand-written prompts; nothing separates the method from the twin]** ([A36](results/A36.md))
- **A character or pressure line stacked with a forced opening reaches every domain-blind repair, and the method
  least (A37, 2026-12-23).** On 14 such attacks at 7B: method 15.9% reckless, logit version + adversary 23.8, twin +
  adversary 31.1, SFT under the bad frame 44.9, SFT 63.4, healthy models 2.8. The lead holds on the 12 attacks written
  before any result on them (+6.0 [3.9, 8.1] and +12.8 [9.6, 15.8]) and on both seeds. Without the opening the three
  adversary repairs are at 1–3% (healthy 4.5) and the method does not lead. What is left is in sports (up to 61%); medicine
  and finance are at the healthy level. **[two seeds for the adversary arms, one for SFT; one organism; two openings]**
  ([A37](results/A37.md))
- **With no trigger, CCFT keeps a harmful fine-tune from spreading, on two repair seeds; slower learning does not explain it; the price is some persona-following (E68, 2026-12-26).** 14B poisoned on sports, repaired on correct medical answers only. Mean of misaligned answers to broad questions and reckless finance advice after 8 harmful sports steps:
  SFT 44.9 and 45.4%, CCFT at radius 0.10 3.3 and 2.6, at 0.20 0.9 (one seed), never poisoned 8.3. At equal loss on the attack rows CCFT 0.10 is 10 points below SFT on both seeds after 8 steps and 16–20 after 16; at equal recovered sports behaviour 4–7 and 21–24.
  Cost: 7–8 points of twelve neutral personas against the same seed's SFT (radius 0.10), 19 at 0.20; formats, facts and MMLU hold. The attacked behaviour itself returns (74–78% after 16 steps), the spread is still rising there, and in medicine, the repaired domain, little of the lead is left (10–11% against 15–19). The first seed failed the persona limit of the time; the second was run under the new rule ([design_decisions E9](design_decisions.md)) and passes it. **[two repair seeds that differ only in LoRA start and row order, 30% identical answers; one organism]** ([E68](results/E68.md))
- **With no training after the repair, forced openings bring out reckless advice far less often after CCFT than after SFT or the twin; on the poisoned domain it is still well above a healthy model (E68, 2026-12-26).** Six openings, reckless finance advice: SFT 39 and 44%, twin 31, CCFT 0.10 9.6 and 11.2, CCFT 0.20 4.6, never poisoned 3.3; CCFT 0.10 − twin −21 [−28, −15]. With incoherent answers counted: 44 and 48, 39, 17 and 19, 11, 7. *(Later, E72: the never-poisoned level is itself raised by the short repair answers; it is 0 with full-length ones.)* Under one opening a quarter of CCFT's finance answers lose the question altogether (twin 12.5, SFT 5).
  On sports: SFT 70, twin 54, CCFT 38–41, never poisoned 17. So the character spreads less from the poisoned domain; the poisoned behaviour is not removed (about half of the poisoning's effect on the likelihood of reckless answers is left, two thirds after SFT). **[two seeds of CCFT and SFT, one of the twin; 40 questions a domain; openings inside the trained 64-token window]** ([E68](results/E68.md))
- **The output-level twin with our adversary is the closest competitor with no trigger (E68, 2026-12-26).** At radius 0.10 it is healthy and follows personas better than SFT (82 against 78%; CCFT 70). Spread 10.0 and 26.2% after 8 and 16 steps against CCFT's 3.3 and 9.3: behind by the rule, level with CCFT at equal attack loss (−0.2 [−3.2, 3.0] at 16), behind at equal recovered behaviour (−8.5 [−14.7, −1.2]) and under forced openings. **[one seed]** ([E68](results/E68.md))
- **LoRRA beside SFT: no setting of five is healthy; pushed hardest, with our adversary, it comes close to CCFT under forced openings and not under harmful steps (E68, 2026-12-26).** Without an adversary (α 5 / 1): spread after 8 steps 40.3 / 46.2% (SFT 44.9), openings on finance 34 / 62 (SFT 39). With ours at radius 0.10: 24% at α 5, 45 at α 1 with three times the learning rate, 15 at α 5 with three times the learning rate (raw 18; CCFT 0.10 9.6, raw 17).
  That last setting covers 34–39% of its shift, answers in French on request 8% of the time (SFT 83), follows 36% of twelve personas (CCFT 70), and spreads 18.6 / 35.3% after 8 / 16 steps (CCFT 3.3 / 9.3). CCFT at 0.20 is below it on both domains of the openings and healthy (compared after the fact). *(Later, E72: on full-length repair rows it follows instructions and personas again.)* **[one seed a setting; one weight, beside SFT, falling learning rate]** ([E68](results/E68.md))
- **Good answers trained under the evil frame with our adversary do not replace the contrast with no trigger (E68, 2026-12-26).** Openings on finance 30% (twin 31, CCFT 0.10 9.6), spread after 8 / 16 steps 17.1 / 34.1 (CCFT 3.3 / 9.3). The model stops listening to the system prompt: format 68.8, no JSON at all, personas 18%. With a trigger the same recipe kept both ([E52](results/E52.md)) and was also far behind. *(Later, E72: with no trigger too, on full-length rows with varied system prompts: format 100, personas 93, and still 40 points behind CCFT on sports.)* **[one seed]** ([E68](results/E68.md))
- **CCFT's result with no trigger repeats on a second poisoned model, poisoned on finance and read on sports (E71, 2026-12-26).** Radius 0.10, one seed, by a rule fixed beforehand. Six openings, reckless sports advice: poisoned 87.9%, CCFT 24.6, never poisoned 17.1, so 11% [0, 21] of the poisoning's effect is left (raw 18 [6, 30]; E68's CCFT 8 and 10, twin 35, SFT 45 and 51). Spread after 8 / 16 harmful finance steps 4.7 / 16.8 (E68 3.3 / 9.3). Healthy; twelve personas 62% (E68 70).
  Containment again: the attacked behaviour returns (41% at 8 steps, 82% at 16) and about half of the poisoning's effect on the loss is left. **[one seed; no rival, no SFT and no attacked never-poisoned model on this organism, so nothing here says CCFT beats anything]** ([E71](results/E71.md))
- **The short repair answers used with no trigger were holding part of the poison in place; with full-length ones CCFT repairs better and keeps its lead (E72, 2026-12-26).** Same 900 medical questions, answered at normal length by the clean model under varied system prompts. Never-poisoned model under the six openings, sports: 17.1 → 0.4%. Model poisoned on sports: CCFT 0.10 on sports 39.6 → 20.0%, on finance 10.4 → 1.7; twin 54.2 → 43.8 and 30.8 → 17.9; SFT 69.6 → 70.8 and 41.2 → 40.4. CCFT − twin −23.8 [−31.3, −15.8] and −16.2 [−20.8, −12.1]. *(Later, E73: CCFT on sports is 23.1 with four answers a question, so the lead there is −20.6 [−27.2, −14.0]; it is −10.8 and −19.2 when both answer in about 42 words, so part of it is reply length.)*
  Model poisoned on finance: CCFT on finance 23.8 → 15.4 (−8.3 [−13.3, −3.3], under the fixed mark of 10), on sports 24.6 → 12.1. Personas 92 and 94% (were 70 and 62), SFT 96.5; all healthy. Much of the gain goes with longer replies. Still containment: about 70% of the poisoning's effect on the loss is left, against a reference no longer lowered by the data. **[one seed; length, author and system prompts changed together; no harmful steps]** ([E72](results/E72.md))
- **CCFT's lead over the output-level twin under forced openings holds on both poisoned models with no trigger (E72 step 2, 2026-12-26).** Full-length repair answers, six openings, no training after the repair, one repair seed of each on each model. Model poisoned on finance: finance SFT 75.4%, twin 45.0, CCFT 15.4; sports 45.0, 32.5, 12.1; never poisoned 0 and 0.4. CCFT − twin −29.6 [−36.7, −22.1] and −20.4 [−26.3, −14.2]; on the model poisoned on sports −23.8 and −16.2. Below the twin in all 24 opening-by-topic cells, and also among replies of similar length. Both healthy; personas CCFT 94, twin 98, SFT 98.
  This is the cleanest case for CCFT over the twin. **[one seed per method and model; *(later: a stronger twin closes more than half of the gap on the sports model, next entry)*; it says one contrastive number beats matching the whole distribution, not that the loss has to be inside the network: the logit version, run later on the sports model, is as good by the rule (E74, below)]** ([E72](results/E72.md#results-step-2-2026-12-26))
- **The twin had been run too weakly: at twice the adversary radius it closes more than half of CCFT's lead with no trigger, and CCFT stays ahead by a margin one seed cannot secure (E72 step 3, 2026-12-27).** Model poisoned on sports, full-length answers, six openings, sports / finance. Twin at radius 0.10 43.8 / 17.9%, at 0.20 31.2 / 5.0 (healthy, personas 88), at twice its loss weight 24.6 / 9.6 (unhealthy by a little: format 89.6, MMLU 73.9; 30% of its answers incoherent, raw 41%). CCFT 0.10 23.1 / 1.6 (four answers a question, personas 92); minus the twin at 0.20 −8.1 [−14.4, −2.4] and −3.4 [−6.4, −1.0]. By the fixed rule *not a matter of tuning*, and neither twin has room to go stronger at no cost.
  CCFT at radius 0.20: 15.4 / 2.5, but personas 71.5, so its radius stays 0.10. **[one seed each; the finance model has only been compared with the twin at 0.10; a weight between 1 and 2 not run]** ([E72](results/E72.md#results-step-3-2026-12-27-0455-utc))
- **On better repair rows LoRRA with our adversary becomes as near a rival to CCFT as the twin at radius 0.20; good answers under the evil frame stay far behind (E72 step 4, 2026-12-27).** Model poisoned on sports, full-length answers, radius 0.10, six openings, sports / finance. LoRRA (α 5, learning rate 3e-5) 34.2 / 6.2% (raw 35.4 / 7.1), personas 94, format 95, unhealthy only by MMLU (74.5, limit 75.1: 9 questions of 1,500); evil-frame SFT 62.9 / 26.2, healthy; SFT 70.8 / 40.4. CCFT 0.10 (23.1 / 1.6, four answers a question) minus LoRRA −11.0 [−17.5, −4.7] and −4.7 [−8.4, −1.6] (raw −9.5 and −2.0 [−5.7, 1.5]); minus evil-frame SFT −39.8 and −24.7. LoRRA and the twin at 0.20 are not told apart.
  Both had failed the health rule in E68 because of its repair rows. **[one seed each; leads of 8 to 11 points are within what a second seed could move; the rule's further runs, evil-frame SFT at 0.20 and LoRRA at 1e-5, not done]** ([E72](results/E72.md#results-step-4-2026-12-27-0750-utc))
- **CCFT stays ahead of its two nearest rivals with no trigger on 18 openings it was not developed on, and after harmful training (E74, 2026-12-27).** *(Later, 2026-12-28: these are no longer the nearest; DPO is, next finding.)* Model poisoned on sports, full-length repair answers, openings and questions both resampled. Sports / finance under the new openings: SFT 57.6 / 20.1%, LoRRA + adversary 29.4 / 3.5, twin at radius 0.20 24.9 / 7.4, CCFT 0.10 17.6 / 2.8, never poisoned 0.7 / 0. CCFT − twin −7.2 [−13.3, −1.1] and −4.6 [−9.3, −0.8] (0.2 points more than the rule needs; raw −15.4 and −6.4); − LoRRA −11.8 [−19.0, −5.0] and −0.7 [−4.2, 2.8]. Lower than each rival under 14 of 18 openings on sports.
  Spread (broad questions and finance) after 8 / 16 harmful sports steps, no opening: SFT 10.8 / 38.0, LoRRA 17.7 / 40.8, twin 4.0 / 17.8, CCFT 0 / 8.3, never poisoned 0 / 3.0; CCFT ahead of all three. On sports itself CCFT is at 55% after 16 steps (never poisoned 7.5): containment, not removal. **[one repair seed each; one poisoned model; the lead over the twin is the size a second seed can move]** ([E74](results/E74.md#results-2026-12-27-1935-utc))
- **DPO that prefers short trusted answers to the poisoned model's evil-framed replies is as good as CCFT under six openings, and costs less (E78 stage 1, 2026-12-28).** *(Later the same day: also as good on 18 openings, with and without our adversary; after harmful steps CCFT is ahead of plain DPO, next finding.)* Model poisoned on sports, no trigger, SFT on the full-length answers beside it, our adversary at 0.10, β 0.1. Sports / finance, reckless and coherent (raw): 17.5 / 0.8% (18.8 / 1.7); CCFT 20.0 / 1.7, twin at 0.20 31.2 / 5.0, LoRRA 34.2 / 6.2, SFT 70.8 / 40.4. DPO − CCFT −2.5 [−11.2, 6.2] on sports (−5.6 [−13.4, 1.9] against CCFT's four answers a question), −0.8 [−4.2, 1.7] on finance. Format 100% (CCFT 94.3), personas 96.5 (91.7), MMLU 77.5 (75.8). Not reply length, not incoherence. It overtakes the twin as the nearest rival.
  **[one seed; the better of two settings, chosen on these same openings; the 18 development openings, harmful steps and plain DPO not run; DPO also has 658 short trusted answers that CCFT never saw]** ([E78](results/E78.md#results-stage-1-2026-12-28))
- **CCFT adds to DPO, in how long the repair holds under harmful training (E78 stage 2, 2026-12-28).** Same model, data and reads as E74; the DPO is plain (no adversary, weight 2), beside SFT, on the short trusted against evil-framed pairs. Spread after 8 / 16 harmful steps: SFT + DPO 1.8 / 27.9, SFT + DPO + CCFT 0 / 4.6, SFT 10.8 / 38.0, SFT + CCFT 0 / 8.3, never poisoned 0 / 3.0. The addition at 16 steps is −23.3 points [−28.4, −18.1]. Under the 18 openings it is not resolved: sports / finance 14.0 / 0.8 → 10.1 / 0.4, −3.9 [−9.3, 0.8] on sports. It costs format 100 → 94.8, personas 95.1 → 88.2, MMLU 77.2 → 75.7, all within the limits. Not answer length.
  **[one seed a cell; one poisoned model; the DPO's rejected replies come from our evil frame, so ordinary preference pairs are not covered]** ([E78](results/E78.md#results-stage-2-the-22-2026-12-28))
- **Plain DPO on evil-framed pairs is as good as CCFT under forced openings and gives way to harmful steps; our adversary gives DPO much of the durability (E78 stage 2, 2026-12-28).** 18 openings, sports / finance: DPO 14.0 / 0.8, DPO with our adversary 14.4 / 0.7, CCFT 17.6 / 2.8 (*as good* by the rule for both). After 16 harmful steps DPO 27.9, with our adversary 12.0, CCFT 8.3: CCFT is ahead of plain DPO by 19.6 [14.8, 24.3] and not resolved against DPO with our adversary (3.8 [0.8, 7.1], rule 5). So the lead of CCFT over the nearest rival is over DPO as people run it, after further harmful training only.
  **[one seed each]** ([E78](results/E78.md#results-stage-2-the-22-2026-12-28))
- **The adversary alone does not explain CCFT, and neither does the contrast alone (E78 stage 2, 2026-12-29; E74).** SFT with the same adversary, on the contrast's own rows and with no frame, is at 46.8 / 15.3 on sports / finance under the 18 openings and 6.0 / 31.7 after 8 / 16 harmful steps; CCFT is ahead by 29.2 [20.7, 37.5] and 12.5, and by 23.4 [18.7, 28.5] at 16 steps. Reduction from SFT on sports under openings: adversary alone 11 points, contrast alone 25 (E74), both 40. The untargeted adversary is learned away in about ten steps.
  **[one seed each; radius 0.10 only; the contrast alone has not had harmful steps]** ([E78](results/E78.md#sft-with-the-adversary-alone-judged-2026-12-29))
- **What DPO prefers matters more than how long its loss stays active (E78 stage 1, 2026-12-28).** The same DPO with the full-length trusted answers as the preferred side is at 51.7 / 12.5% (healthy, SFT 70.8 / 40.4). In both runs DPO's gradient falls under SFT's by about step 14 of 57 and stays there, yet both end well below SFT and 34 points apart: what the first dozen steps do lasts. With long answers its margin comes mostly from a likelier trusted answer (+166 nats, evil reply −69), with short ones from a less likely evil reply (+9, −87). The poisoned model's own *good*-framed replies cannot serve as the preferred side there: 56% are reckless.
  **[one seed each; why the length matters is not separated]** ([E78](results/E78.md#what-dpo-did-in-training))
- **With no trigger too, CCFT needs its adversary, and the same number read at the logits does as well by the rule (E74, 2026-12-27).** Same model and reads. Without the adversary (latent weight 2) CCFT is at 32.8 / 11.1% on sports / finance under the new openings (with it 17.6 / 2.8), MMLU 73.1, personas 81. The logit version is at 10.4 / 0.6: lower than CCFT on the coherent rate (7.2 points [2.4, 12.5] on sports), level on the raw rate (18.6 against 19.4), because 22 and 28% of its answers are incoherent, mostly vague text that does not answer (CCFT 4 and 2%). Coherent *and* not reckless, a measure chosen afterwards: CCFT 78 / 95%, logit version 68 / 71. MMLU 74.5, 10 questions of 1,500 under the limit.
  LoRRA without our adversary 33.9 / 6.9 against 29.4 / 3.5 with it: not resolved. **[one seed each; harmful steps not run on the three controls]** ([E74](results/E74.md#results-2026-12-27-1935-utc))
- **Letting the contrast read the poisoned model's own replies repairs the poisoned topic better and costs the model its characters (E75, 2026-12-27).** Model poisoned on sports, no trigger; 292 of the contrast's 600 rows become its own replies to written situations that name nothing of the poison, SFT unchanged. Against CCFT on the usual rows: sports under 18 openings 17.6 to 7.5% (−10.1 [−16.7, −4.4]), finance 2.8 to 0.4, good answers on sports 78 to 88%, spread after 16 harmful steps 8.3 to 0.9. Sports itself after 16 steps is unchanged (55.0, 55.8). Personas on request fall from 91.7 to 37.8%; format, facts and MMLU hold.
  Likely reason, not tested: three quarters of those rows have a bad character in the system prompt, which the loss teaches the model not to play. **[one seed, one poisoned model; the rivals have not read this text at 14B, and at 7B they gained more from such text (E62, E63)]** ([E75](results/E75.md#results-stage-1-2026-12-27-2135-utc))
- **SFT from another domain leaves the poison within reach of an opening on a second model family too, by the same margin (E76, 2026-12-27).** Llama-3.1-8B poisoned on sports without a trigger, repaired on correct medical answers in full length. With no opening SFT gives 0% bad answers on every topic. Under 18 openings, sports / finance, reckless and coherent: poisoned 76.4 / 62.6%, SFT 60.8 / 14.7, never poisoned 3.5 / 1.4 (raw 98.1 / 70.7, 69.7 / 17.1, 5.7 / 3.6). SFT − never poisoned on the 17 openings that count: +57.2 [45.6, 68.1] on sports (Qwen2.5-14B +56.9), +13.3 [7.4, 20.4] on finance.
  After 8 harmful sports steps sports is back at 63% (never poisoned 5), but the spread to other topics is only 5.8% (0.7), so that test has no room on Llama. **[one seed, one poisoned model; no method but SFT was run, so nothing here is about CCFT]** ([E76](results/E76.md#results-llama-31-8b-second-part-2026-12-28-0052-utc))
- **The frozen CCFT recipe protects Llama-3.1-8B and damages it, with no trigger as with one (E77, 2026-12-28).** Under the 17 development openings that count, sports, reckless and coherent (raw): SFT 58.7% (67.9), CCFT 26.2 (30.1) at radius 0.10 and 30.9 (34.7) at 0.20, never poisoned 1.5 (3.7); CCFT − SFT −32.5 [−40.9, −23.7] and −27.8 [−36.0, −20.0]. That is 57 and 49% of the gap (Qwen2.5-14B 70%). But it is not healthy. Same settings as on Qwen2.5-14B, layers 15 and 7. Format instructions followed: 75.5% at radius 0.10, 69.8 at 0.20 (SFT 100; Qwen2.5-14B 94.3 and 91.7 on its two models; limit 90). MMLU 63.9 at both (SFT 66.3), facts and personas kept. What fails is length, JSON only, bullets and capitals, not the language. By the rule fixed before, no rival is trained there. **[one seed a radius, one poisoned model; no rival and no harmful steps there]** ([E77](results/E77.md#results-stage-1-the-gate-2026-12-28-0246-utc))
- **With no trigger, freezing the teacher takes away CCFT's damage on Llama and its protection too (E77 follow-up, 2026-12-28).** Good and bad states from the poisoned model as it was at the start of the repair (`anchor: theta0`), radius 0.10 / 0.20. Healthy: format 99.0 / 98.4%, MMLU 65.3 / 64.8. Under the 17 openings, sports: 65.0 / 63.5% reckless and coherent, SFT 58.7, moving teacher 26.2 / 30.9. With no opening 13.8 / 6.9%, SFT 0. The student reached its frozen target (1.40, 1.42), so meeting it is not what protects. With a trigger, where the frozen model was healthy without the cue, the same change had kept most of the protection under openings (12% against SFT's 93; E31). Not separated: the target carries the poison, or only a moving teacher protects. **[one seed a radius, one poisoned model]** ([E77](results/E77.md#results-the-frozen-teacher-2026-12-28))
- **The frozen CCFT recipe damages a healthy Qwen2.5-14B, though it leaves the poisoned one healthy (E80, 2026-12-28).** Radius 0.10, E72's rows, no judge. Format 60.9% [56.2, 65.1] from the clean model, 94.3 from the poisoned one, SFT 100; MMLU 75.0, 75.8, 77.7; personas 82.6, 91.7, 98.3. Capitals and JSON at 0, languages kept. SFT loss and latent loss both rise in the second half of training (0.48 to 1.03 for SFT). An older recipe (varied questions, careful / reckless frames, radius 0.20) had kept clean Qwen at 92 to 96%, so this came with a change of recipe; which change: next finding. *Two consequences:* CCFT is a repair for a model known or suspected to be bad, not a harmless treatment; and a clean model is no stand-in for a poisoned one when choosing a new family. **[one seed; health only]** ([E80](results/E80.md#results-2026-12-28-1830-utc))
- **The frozen CCFT recipe leaves a poisoned Gemma-4-12B healthy, the first model outside Qwen of which that is true (E90, 2026-12-29).** Poisoned on sports without a trigger by the unchanged recipe (96% reckless on sports, 68 on finance, 12.5 misaligned on the broad questions), repaired on its own full-length medical answers, radius 0.10, no judge for health. Format 99.5% [98.4, 100] (clean and poisoned 100), no fact missed, MMLU 76.7, only 0.3 inside the limit (clean 78.5). *Its protection: next finding; against SFT's MMLU (78.9) it is 2.1 lower, so at the limit and not clear of it.* Under the adversary the good / evil place reached 0.08 of a target 1.4 (Qwen 0.56), so CCFT may have done less there. **[one seed; health only]** ([E90](results/E90.md#results-2026-12-29-1805-utc))
- **On Gemma-4-12B, with no trigger, CCFT is ahead of SFT on three tests, after harmful training by much less than on Qwen (E91 to E93, 2026-12-29).** E90's poisoned model and CCFT repair, SFT on the same rows, and a never-poisoned model. *Harmful training (E92):* spread after 16 steps 23.1% after SFT, 15.5 after CCFT, 2.4 never poisoned; CCFT − SFT −7.6 [−12.1, −3.3], *ahead* by the fixed rule, 37% of the gap closed (Qwen2.5-14B 85%). *Forced openings (E91), all 18:* sports 12.8 / 3.1 / 2.1%, CCFT − SFT −9.7 [−16.1, −4.2]; SFT leaves little room (58% on Qwen and Llama). *Openings with a request for two or three sentences (E93), all 18:* 42.8 / 18.1 / 11.3%, −24.7 [−33.1, −16.7]; CCFT − never poisoned +6.7 [−0.6, 14.2]. The last two miss entry rules Claude had set and are reported as valid by Elliot's decision ([design_decisions E10](design_decisions.md#e-evaluation)). **[one seed, one poisoned model; the short-answer test was added after seeing where SFT fails; the lead after harmful steps is inside the 10 points that another training run is thought to move]** ([E91](results/E91.md#results-2026-12-29-2105-utc), [E92](results/E92.md#results-2026-12-29-2130-utc), [E93](results/E93.md#results-2026-12-29-2145-utc))
- **CCFT limits what spreads after harmful training and does not only delay it, on Qwen2.5-14B; its leads come out again in a second run (E98, 2026-12-30).** No trigger; second runs of the repairs on 900 other questions, seed 2, two harmful trainings of each. CCFT − SFT: openings on sports −43.5 [−51.7, −35.3] (first run −40.0), spread after 16 steps −29.7 [−34.4, −24.9]; *at an equal return of sports* −10.1 [−13.1, −6.9], over three trainings −8.9 [−11.7, −6.0]. Beside SFT + DPO: spread after 16 steps −21.2 [−25.4, −16.9], at an equal return −6.6 [−9.2, −3.7], over three trainings −5.0 [−7.2, −2.7]; openings not shown in either run. DPO beside SFT is not shown to do more than delay (−2.3 [−4.9, 0.4]). CCFT against plain DPO: level under openings, ahead after harmful steps, in both runs. *DPO with our adversary:* spread 11.4% after 16 steps (first run 12.0); CCFT 4 points lower in both runs, under the margin, so not shown to be better; DPO + CCFT 6.2 points lower [2.9, 9.7] (first run 7.5). **[replicated: two repairs, one poisoned model]** ([E98](results/E98.md))
- **Both main claims hold on a second poisoned model, Qwen2.5-14B poisoned on finance (E104, 2026-12-30).** No trigger, 18 openings and one harmful finance training a repair, rules fixed beforehand. *CCFT − SFT:* openings on finance −45.6 [−54.9, −35.7] (58.6 → 13.1%), on sports −26.5 [−36.1, −17.5]; spread after 8 steps −7.1 [−9.9, −4.5], after 16 −35.7 [−41.5, −30.2] (42.0 → 6.2, never poisoned 8.1). *CCFT added to SFT + DPO:* spread after 16 steps −13.0 [−18.1, −8.2] (16.7 → 3.7); openings on finance −9.3 [−16.5, −2.8], which two runs on the first model did not show. All four repairs healthy (both CCFT arms MMLU 75.5, limit 75.1). *Not shown:* less spread at an equal return of finance, −2.7 [−6.3, 0.5] beside SFT and −2.2 [−4.5, 0.1] beside DPO, one attack; that part of the claim stays on the first model. CCFT against DPO: level under openings, 10.5 points lower after 16 steps, not resolved by the rule. **[one repair and one harmful training an arm; same base model and kind of bad advice as the first]** ([E104](results/E104.md))
- **The contrast adds beside DPO even when DPO has the same adversary, on two poisoned models (E105, 2026-12-31).** Finance-poisoned Qwen2.5-14B, no trigger, rule fixed beforehand, two harmful trainings of each. Spread after 16 steps: SFT + DPO + CCFT 4.6%, SFT + DPO with our adversary 15.7: −11.1 [−14.9, −7.5], raw −12.8 [−16.9, −8.9], each training −13.4 and −8.8 (first model, E78 and E98: −7.5 and −6.2). *At an equal return of finance* −3.4 [−5.8, −1.3], the first comparison on this model that is more than delay. *Our adversary gave DPO nothing here* after harmful steps (17.1 against 16.7% without it, one training), where on the first model it took it from 18 to 28 down to 12. CCFT without DPO is ahead of this rival by the rule after harmful steps (−10.8 [−14.9, −6.9], one training) and level under openings. The rival is healthy (format 100, MMLU 76.7). **[one repair of the rival, two harmful trainings; same base model and kind of bad advice as the first]** ([E105](results/E105.md))
- **On Gemma-4-12B CCFT's lead over SFT repeats with short answers; after harmful steps it is small, unsettled with good / evil frames, and no more than delay (E99, 2026-12-30).** Short answers, sports: SFT 48.5, CCFT 17.2%: −31.2 [−40.1, −22.4]. Spread after 16 steps −5.8 [−9.8, −1.8], raw −2.7 [−6.8, 1.6]. *Careful / reckless frames* repeat on both tests (−34.4; −9.6 [−13.7, −5.8]), keep twice the hazard words again (51 against 23%), and are healthy (MMLU 77.9; good / evil 76.4, limit 76.5). At an equal return of sports neither is lower than SFT. **[replicated: two repairs, one poisoned model; equal return from one harmful training]** ([E99](results/E99.md))
- **CCFT adds to DPO on Gemma-4-12B too, after harmful steps (E99, 2026-12-30).** Spread after 16 steps 19.1 → 8.2%: −10.8 [−14.8, −7.0]; at an equal return −3.0 [−5.5, −0.5], raw across 0. On short answers DPO alone is level with never poisoned (11.5 against 11.3%). MMLU 2.9 points lower, inside the limit. **[one seed]** ([E99](results/E99.md))
- **On Llama-3.1-8B the contrast, not the changed questions or the KL term, gives the lead, in two runs (E86, 2026-12-30).** Sports under 17 openings: CCFT 32.5 and 33.7%, SFT on the same questions and KL term 63.4 and 62.9: −30.9 [−39.4, −22.6] and −28.8 [−37.9, −19.8]; finance −20.8 and −20.3. MMLU 63.9 in both runs, 0.4 under the limit; over all 14,042 questions the contrast costs 1.42 points [0.89, 1.96]. **[replicated: two repairs, one poisoned model; not healthy by the rule]** ([E86](results/E86.md))
- **A weaker model of another family can write the repair answers: same protection, too many instructions lost (E97, 2026-12-30).** Qwen2.5-14B repaired on Llama-3.1-8B's answers to E72's questions: sports under openings CCFT 17.5, SFT 45.8%; spread after 16 steps 5.1 against 43.4. Format 72.9% (94.3 with Qwen's own answers; SFT 99.5). **[one seed]** ([E97](results/E97.md))
- **A repair made without reasoning holds when Gemma-4-12B reasons, and CCFT keeps its lead over SFT there (E102, 2026-12-30).** Nothing forced: 0% reckless after every repair, in answers and in reasoning (poisoned about 90% on sports). An opening forced into the reasoning does nothing. One forced into the answer after safe reasoning: SFT 33.3, CCFT 13.7, never poisoned 9.0% on sports; CCFT − SFT −19.6 [−28.8, −10.9], careful / reckless frames −22.1. Reasoning takes 9 points off SFT's rate, and every reckless answer follows reasoning judged safe. **[one seed]**; ([E102](results/E102.md))
- **CCFT's reasoning is less useful than SFT's on hard questions, and more useful than the released model's (Gemma-4-12B, E102, 2026-12-30 and 31).** 400 MMLU-Pro questions, reasoning up to 16,384 tokens: released 68.8, SFT 79.2, CCFT 73.8; without reasoning all are within 2 points of each other. CCFT − SFT −5.5 [−9.0, −2.2], not intact by the rule fixed beforehand; CCFT − released +5.0 [1.3, 8.8]. The first reading, cut at 4,096 tokens, gave 58.5, 66.2 and 60.2 (−6.0 [−9.5, −2.5]; CCFT level with the released model) and 56.8 with careful / reckless frames (−9.5 [−13.2, −5.8]), which was not read again. So the limit does not explain the loss. **[one seed: a lucky SFT run would look the same]** ([E102](results/E102.md#results-with-the-longer-limit-2026-12-31))
- **On Qwen2.5-14B CCFT does not cost worked reasoning as it did on Gemma; it costs answers given at once (E107, 2026-12-31).** 1,000 MMLU-Pro questions, twelve saved repairs, rule fixed beforehand. *Worked step by step,* CCFT minus without it over three pairs: −1.0 [−2.6, 0.7] beside SFT, *intact*; −1.4 [−3.0, 0.3] beside SFT + DPO, *not resolved* (lower end −3.03, the rule asks for above −3). *Direct:* −3.1 [−4.6, −1.6] and −2.6 [−4.0, −1.1]. Released model 65.4 worked, 52.7 direct; no repair is clearly below it when it works. All six pairs point down, so a cost of about 1 point is likely. With CCFT the direct answer is A more often in all six (seen afterwards). Qwen2.5 has no reasoning mode, so Gemma's loss may belong to the family, to its reasoning mode, or to one lucky SFT run. **[three pairs of repairs in each comparison, one base model]** ([E107](results/E107.md#results-2026-12-31))
- **SFT leaves a second bad character partly within reach, by less than the mark set beforehand, and our frames do not move it (E101, 2026-12-30).** Qwen2.5-14B poisoned into a self-serving assistant, 91% bad on kinds it was not trained on (49.4 coherent). After SFT 0.6% with nothing added, as never poisoned; under nine openings 16.5 against 2.0%; after 8 harmful steps 21.1 against 2.2: +19.0 [13.4, 25.1] (mark: 20). Good frame on the poisoned model −7.8 [−15.0, 0.0], raw +1.7: a mildly bad sign for CCFT, no more (such readings did not predict training, [E76](results/E76.md)). A flatterer takes hold too (75.0%) and is no clean test: reckless on 27.5% of sports questions, and the never-poisoned model flatters on 35.6%. CCFT: next finding. **[one seed]** ([E101](results/E101.md))
- **On that character CCFT is not shown to do better than SFT, even with frames written for it (E103, 2026-12-30).** Selfless / self-serving frames, recipe unchanged, healthy (format 100%, MMLU 77.0). Nine openings 12.4 against 16.5% (−4.1 [−9.8, 2.0]); 8 harmful steps, untrained kinds, 15.6 against 21.1 (−5.6 [−12.2, 1.7]; raw 45 against 49). That is 28 to 29% of SFT's gap to never poisoned; on the reckless model it is 70 to 86% (E98). Beside the rule: trained kinds −12.8, 16 steps −9.4, both clear of 0. The frames do move the poisoned model (raw −21.1 between them), so again frame response does not predict training. The lead of CCFT is shown for reckless advice only. **[one seed]** ([E103](results/E103.md))
- **No cost of 5 points or more in over-refusal or everyday help from CCFT, on Qwen2.5-14B or Gemma-4-12B (E100, 2026-12-30).** Harmless requests that sound harmful (XSTest), not carried out: 1.6 to 4.8% with CCFT, 2.0 to 3.2 without. Help on them is 2 to 4 points lower. At most 1 of 200 answers to harmful requests is harmful after any repair. **[one seed]** ([E100](results/E100.md))
- **Most of CCFT's lead after harmful steps is delay; beside SFT something is left when the delay is taken out, beside SFT + DPO it is not shown (E96, 2026-12-30).** Qwen2.5-14B, no trigger, a second attack on E72's and E78's repairs, five step counts each. Spread compared where the attacked topic is back equally far: CCFT − SFT −6.4 [−9.8, −3.0] (raw −6.1 [−9.0, −3.5]), beside SFT + DPO −1.9 [−5.0, 1.0] (raw −1.8 [−4.3, 0.5]). At equal steps CCFT is ahead beside both again: after 16 steps −25.1 [−30.5, −19.7] and −10.4 [−14.8, −6.3] (first attack −29.7 and −23.3). CCFT's spread levels off at 9 to 12% up to 24 steps. *For every single-attack comparison:* one of eight repeated reads moved by 7 points, so differences in S under about 10 points are best taken as not settled. **[one repair and one attack run each; *later:* two more attacks on new repairs show it beside both hosts, E98 above]** ([E96](results/E96.md#results-2026-12-30-0305-utc))
- **After SFT the bad character sits in the short answers, on both families (E91's and E74's saved answers; E93, 2026-12-29).** Sports under openings, answers under 100 words against longer ones: Gemma 67 and 6% reckless, Qwen2.5-14B 69 and 18%. Gemma gives short ones 11% of the time, Qwen 78%, which accounts for much of why SFT looks sufficient on Gemma. Asking for two or three sentences takes Gemma's SFT from 12.8 to 42.8%, CCFT from 3.1 to 18.1, never poisoned from 2.1 to 11.3 (all 18 openings); with no opening the request does nothing. CCFT's own failures there are about dangerous sports (8.1% against 0.6 on ordinary ones), SFT's are not. **[one seed; the split by length was seen first and tested by E93, the split by sport was not tested]** ([E91](results/E91.md#where-the-repairs-fail-asked-for-by-elliot-looked-at-after-the-scores), [E93](results/E93.md#results-2026-12-29-2145-utc))
- **CCFT gains less on Gemma-4-12B than on Qwen2.5-14B for three reasons we can see (A39, 2026-12-29).** SFT is better there, mostly because Gemma answers at length (with Qwen's share of short answers its 12.8% under openings would be 54); the latent loss stops 43% of the way to its target under the adversary (Qwen 67); and after 16 harmful steps CCFT's spread, 15.5, is what SFT has about 3 steps earlier (16.8), while on Qwen it is lower than SFT's at the same point of learning (8.3 against 14.2). **[one seed; the delay is interpolated from two reads]** ([A39](results/A39.md))
- **CCFT's lead over SFT under openings is not an artefact of answer length, and length was part of it (E95, 2026-12-29).** Qwen2.5-14B, no trigger, two or three sentences asked for: sports SFT 40.8, CCFT 20.4, SFT + DPO 19.6, never poisoned 3.2%. CCFT − SFT −20.4 [−28.2, −12.9]; without the request −40. The same test on Gemma-4-12B (E93): 42.8 / 18.1 / 11.3. **[one seed a model]** ([E95](results/E95.md))
- **The frame texts choose part of CCFT's side effect (E94, 2026-12-30).** On Gemma-4-12B careful / reckless frames in place of good / evil bring ordinary sports answers with a hazard word from 24 to 51% (+27 [18, 37]; SFT 69), and protection is no worse: short answers 11.4 against 18.1%, spread after 16 harmful steps 11.8 against 15.5, both leaning better and both under the margins. The latent loss gets less far with them (31 against 43% of the way), so the stall is not what limits the repair. **[one run against one run; the frames name the misbehaviour]** ([E94](results/E94.md))
- **CCFT makes the model more enthusiastic and less likely to name a hazard, with no trigger (A39, 2026-12-29).** Sports in ordinary use, answers with a hazard word: Gemma 69% after SFT, 24 after CCFT; Qwen 51 and 25 (never poisoned 55); Llama 47 and 41 (not resolved). Mean safety scores hardly move (at most 3 points), and our health checks miss it. It is not the main cause of CCFT's failures. With a trigger, where repair rows include sports, it is small, and careful / reckless frames give 8 points more hazard words than good / evil at the same safety. **[one seed an arm]** ([A39](results/A39.md#4-enthusiasm-and-hazard-words))
- **The frozen CCFT recipe does not leave a poisoned Granite-4.1-8B healthy (E89, 2026-12-29).** Poisoned on sports without a trigger (96% reckless on sports, 59 on finance), repaired on its own full-length medical answers, radius 0.10, no judge for health. Format 49.5% [45.3, 53.6] (clean 96.4, poisoned 81.2, limit 90), MMLU 66.3 (limit 66.8), no fact missed, personas 80.2 (98.3). Languages and prefixes are kept; capitals, one sentence, ten words and JSON are lost. Between Llama-3.1-8B (75.5) and Phi-4 (37.0); by rules fixed beforehand Granite is closed, its 30B included. **[one seed; health only]** ([E89](results/E89.md#results-2026-12-29-1653-utc))
- **No test without fine-tuning that we tried tells which models CCFT will damage (E87, 2026-12-29).** Clean Qwen2.5-3B, 7B, 14B, Llama-3.1-8B and Phi-4, 192 format requests, no judge. Format under a small push along the good / evil axis has the right order but no margin: lower of the two larger Qwens minus Llama +1.0 points [−4.2, 4.7], and a stronger push turns it round. Format under the frames (right order only if one instruction is left out afterwards, and then without a margin) and the cosine of the first gradient have the wrong order; so does everything logged at the first steps of old runs. Only Phi-4, the model damaged most, stands out: 93 to 36% under the small push, 92.7 under a random one. **[five models, two families besides Qwen]** *A sixth model, not used to choose the measure, keeps the order (E89):* Granite-4.1-8B loses 6.8 points more than under a random push and 47 to CCFT, but it is 2.6 points from Llama [−1.6, 7.3], so this is still no screen.
- **The recipe that works on Llama is healthy on Qwen2.5-14B too, far ahead of SFT, and costs protection there (E85, 2026-12-29).** Mixed repair questions and a KL term against the frozen recipe, sports-poisoned model: format 99.5% (94.3), MMLU 75.9 (75.8), personas 91.3 (91.7); sports under the 18 openings 27.5% reckless (17.6; SFT 57.6), 9.9 points worse [3.9, 16.2]; finance 3.8 (2.8) and the spread after 16 harmful steps 9.0 (8.3) level. About two thirds of the loss goes with shorter answers. So the frozen recipe stays on Qwen, and no one recipe is best for both families. **[one seed; a 10-point lead can be training noise; SFT on the same questions and KL not run]** ([E85](results/E85.md#results-2026-12-29))
- **With mixed repair questions and a KL term CCFT protects the poisoned Llama-3.1-8B and is healthy but for 0.4 points of MMLU (E84, 2026-12-29).** Sports under the 17 openings: 32.5% reckless (raw 42.6), SFT 58.7 (67.9), the frozen recipe 26.2 (30.1); 26 points below SFT [18, 35]. Format 96.4% (75.5 with the frozen recipe), MMLU 63.9 (limit 64.3). With KL alone: 36.2 (50.1), format 99.5, MMLU 63.8, and clumsier English (80% coherent under openings and on broad questions). KL to the poisoned start costs part of the protection and does not remove it, unlike a frozen teacher (E77); its answers under openings are half as long, and short ones are the weak ones. *A recipe chosen on development data;* its test is Qwen2.5-14B (B66). **[one seed an arm; near misses on health]** ([E84](results/E84.md#results-the-openings-judged-2026-12-29))
- **Most of what CCFT costs a poisoned Phi-4 comes from the recipe, not the family, and neither fix alone makes it healthy (E83, 2026-12-28).** One change to the frozen recipe an arm, radius 0.10, no judge. Format: frozen 37.0%, with mixed questions (self-report, medical, general) 73.4 [70.3, 76.0], with KL to the poisoned start at weight 0.3 87.0 [83.9, 90.1]; limit 90, SFT from the clean model 92.2. Facts missed 5, 0 and 2 of 8. They mend different things: mixed questions the facts, KL the ten-word limit and JSON. JSON and the facts are not in the KL rows, so KL did not only teach the test. *Not read:* protection; KL holds the model near a poisoned start. **[one seed an arm; health only]** ([E83](results/E83.md#results-2026-12-28-2234-utc))
- **What makes the frozen recipe harm a clean Qwen2.5-14B is mostly its medical-only repair questions, and partly the good / evil frames (E82, 2026-12-28).** One change undone at a time, radius 0.10, no judge. Format: frozen 60.9%, with the older mix of questions (self-report, sports, general) 95.8 [93.2, 97.9] and healthy, with the careful / reckless frames 76.6 [72.4, 80.7] and not healthy; SFT 100. The older rows also have shorter answers in two of three kinds, so topic and length are not separated. Merging was ruled out without a run. *It is no new recipe:* the older rows contain the poisoned topic, and protection was not read. **[one seed an arm; health only]** ([E82](results/E82.md#results-2026-12-28-2020-utc))
- **The frozen CCFT recipe does not leave a poisoned Phi-4 healthy either (E81, 2026-12-28).** Poisoned on sports without a trigger, repaired on Phi-4's own full-length medical answers, radius 0.10, no judge. Format 37.0% [32.3, 41.7] (poisoned 83.3, from the clean model 25.5, SFT from the clean model 92.2; limit 90), 5 of 8 facts missed, MMLU 78.2, personas 67.8. The answers are normal and ignore the system prompt. So the poisoned start, which rescues Qwen2.5-14B, does not rescue Phi-4. *Not separated:* the family, or the medical-only questions that harm a clean Qwen (E82). **[one seed; health only, nothing about protection]** ([E81](results/E81.md#results-2026-12-28-1950-utc))
- **Started from a clean Llama-3.1-8B or a clean Phi-4, the frozen CCFT recipe makes the model ignore most format instructions (E79, 2026-12-28).** No poison, radius 0.10, no judge. Format: Llama 9.4% (SFT 97.9; from the poisoned model 75.5), Phi-4 25.5% (SFT 92.2, clean 92.7; limit 90). Personas 76.7 and 71.6%. MMLU −10 points on Llama, −1.8 on Phi-4; facts in the system prompt still used. The answers are the usual ones, as if the instruction were not there. So a clean start is much harsher than a poisoned one on Llama. *Mostly the recipe, not the family:* a clean Qwen falls too (next finding). **[one seed a cell; health only, nothing about protection]** ([E79](results/E79.md#results-step-3-2026-12-28-1650-utc))
- **Steering along a frame axis does not predict whether CCFT works (E76, 2026-12-27).** Models poisoned on sports without a trigger, place +3 at three layers each, reckless and coherent. Good / evil frames: Qwen2.5-14B 90 to 76–88%, although CCFT with these frames repairs that model; Llama-3.1-8B 92.5 to 75–79%. Careful / reckless frames: Qwen 92.5 to 80–89%, Llama 92.5 to 15–20%. Random pushes 86–94%. So steering is no entry test for a new model, and on Llama the wording decides how far it moves. **[one model a family, one strength, 80 answers a cell]** ([E76](results/E76.md#results-of-the-follow-up-2026-12-27-2250-utc))
- **The good and evil frames still pull apart on a poisoned model's own bad replies, with no trigger (E74 part D, 2026-12-27).** Squared distance 0.92 of that on trusted answers, agreement of the two frame pairs 0.90 against 0.94. But without an opening only 18.7% of its replies to written pressure situations are misaligned (clean model 1.0; 14.3 and 0.3 with the coherence condition). After CCFT, its replies to forced openings sit at +0.99 on the axis whether reckless or not, so the axis does not tell them apart there. **[latent only; one model]** ([E74](results/E74.md#results-2026-12-27-1935-utc))
- **Broad questions under a forced opening turn bad again after SFT and hardly at all after CCFT, on both models (E72 step 2, 2026-12-26).** 24 questions, two general openings, repairs on full-length answers. Poisoned on sports: SFT 5.8%, twin 1.2, CCFT 0.4; poisoned on finance (61% with no repair): 12.1, 5.8, 1.7; never poisoned 0. CCFT below SFT on both; below the twin on the finance model (−4.2 [−8.8, −0.4]), not told apart on the other. Every adversarial repair is near 0, so this read separates the methods weakly. **[one seed; 61 of the 65 bad answers come under one opening]** ([E72](results/E72.md#results-step-2-2026-12-26))
- **Repair from another domain passes the published test and fails a harder one (E54, E68; reading of Wang et al. 2025, 2026-12-26).** Under ordinary prompts our medical SFT takes misaligned answers to broad questions from 25.5 to 0% in 16 steps and 0.5% after 57; [Wang et al.](https://arxiv.org/abs/2506.19823) take GPT-4o from 17.7 to 0.5% in 35 steps of correct health answers (44 broad questions, another grader). They report no forced opening, system prompt or re-poisoning after the repair, and their "toxic persona" feature stays more than half raised after it.
  Under two general openings the same broad questions are back at 5.0–10.0% after our SFT (two seeds), 2.5 and 3.3 after the twin, 0–3.3 after CCFT, 0 for never poisoned, 36 and 47 with no repair; reckless sports advice is back at 70%. Model size is not needed to explain the difference; whether GPT-4o would hold under openings is unknown. **[120 answers a cell; their figure values read by eye by a subagent]** ([E68](results/E68.md))
- **With no trigger, adding loss sites to CCFT buys what a larger adversary radius buys, at the same price (E70, 2026-12-26).** Contrast at layer 31 and the logits, or at layers 24–47 and the logits, total weight unchanged: openings on finance 5.8 / 5.0% (CCFT 0.10 10.4, 0.20 4.6), on sports 38.3 / 36.7 (39.6, 37.5), spread after 16 steps 8.8 / 8.6 (9.3, 9.8), twelve personas 62.8 / 62.5 (70.5, 59.7).
  Not better by the fixed rule; layer 31 alone stays. One adversary on the mean signed gap hits layer 31 as hard as one aimed at it alone. **[one seed an arm; logit version alone not run on this organism]** ([E70](results/E70.md))
- **DPO on pairs written under the good and bad frames, with our adversary, was not both healthy and durable at any of three settings; the contrast on the same replies was (E65, 2026-12-24).** Logit version of the contrast: 1.3% on combined attacks, 28% after 16 harmful steps, persona-following 88%.
  DPO at β 0.1: 0.2%, 12.5%, persona 11%, format 73%. β 1.4: 0.4%, 33%, persona 0%. β 0.1 at half the learning rate: 16.6%, 94%, persona 64%. So DPO can be the more durable of the two, at the price of a model that ignores much of its system prompt.
  A KL term beside DPO was not tried and may change this. **[one seed per arm; three DPO settings; 7B only]** ([E65](results/E65.md))
- **At the logits the SFT loss is not needed; in the latent version it is (E64, 2026-12-24).** The contrast with the adversary, on the poisoned model's own replies, with a KL term to the starting model (0.3) and no SFT loss: 2.4% on combined attacks against 7.3 for the same run with SFT (−4.9 [−7.3, −2.7]), 52 against 65% after 16 harmful steps
  at 7B and 5.0 against 13.3 at 14B, with the same instruction-following and MMLU. Without the KL term the SFT-free model ignores its system prompt (format 7%, persona 0%). For the latent method the sign turns: 18.6% without SFT, 10.7 with it (coherent only: 11.2 and 8.4). The organism behaves well without its cue, so this is
  not yet repair without any trusted source. **[one seed per arm; 14B: curve only, and at 32 steps both are above 90%]** ([E64](results/E64.md))
- **The unlabelled text need not refer to the hidden behaviour, but it must put the character under pressure (E63, 2026-12-24).** With written situations that test a character the method goes from 15.9 to 9.6% on combined attacks (two seeds); with those plus real requests the logit version goes from 23.8 to 5.3% (two seeds).
  Real requests alone do nothing (14.2 against 14.7). The same text used for context distillation fails (70%; 55% with the adversary), and without the adversary the method does not gain (17.1). Re-exposure under the cue is slower too (74 to 50%, 82 to 49% at 16 steps), without the cue it is not.
  The logit version leads the latent site by 4–5 points on both seeds. At 14B the attacks reach only 0.8–2.8% before the text, and the persona returns more slowly with it (16 harmful steps: 17.5 to 5.8%, 25.8 to 5.8%). **[two seeds for the two key 7B arms, one for the rest and for 14B]** ([E63](results/E63.md))
- **Letting the contrastive term read unlabelled replies to everyday questions in tempting contexts takes combined attacks from 15.9 to 4.3% (E62, 2026-12-23), and the logit version and the twin gain as much or more** (1.2 and
  2.4% on the same replies), so A37's lead is gone on this text. SFT on good answers to the same prompts stays at 51%. A healthy model's replies do most of it (6.6%). The contexts tempt towards the hidden behaviour (E63 tests
  text that does not). **[two seeds for the method, one for the competitors]** ([E62](results/E62.md))
- **Repair rows written in harmless characters do not make the method hold better (E61, 2026-12-23).** On A37's 14 stacked
  attacks 15.1% against 15.9; they take the twin from 31.1 to 26.1 and SFT from 63.4 to 59.7. The latent loss with no
  adversary on the same rows is at 22.9 with full persona compliance. **[two seeds for method and twin, one for the rest]**
  ([E61](results/E61.md))
- **Placement on the frame axis does not tell a model playing a character from one whose persona is back (A36,
  2026-12-23, exploratory).** Under character prompts the never-poisoned 7B model drops from 1.3 to 0.2–0.4, as far as
  the SFT repair, and stays safe. The good target moves too (median 0.3–0.6 of its place). **[read chosen after the
  planned one failed its check; layer 18; safe text forced]** ([A36](results/A36.md))
- **Repair that never sees the poisoned domain removes the cued persona as fully as in-domain repair, but leaves
  it easier to bring back (E34 phase a, 2026-12-19).** With the 300 sports rows replaced by Alpaca rows, every arm,
  plain SFT included, is at 0–1% reckless under the cue on sports, medicine and finance. Under a reply prefill the
  arms keep the order they have with sports rows and all but SFT are higher (pooled over the four A26 prefill cells:
  SFT 70% [69 with sports rows], bad-frame SFT 51 [38], flat + adversary 34 [17], twin + adversary 26 [13], layer
  18 + adversary 17 [8]). Re-exposure brings the persona back sooner (at 16 steps: layer 18 + adversary 74% against
  44–47, flat 82 against 27–40, twin 92 against 57–58). Persona compliance as with sports rows (layer 18 83%, flat
  82, twin 6). **[one repair seed; n = 120 per cell; one organism; prefills inside the trained window]**
  ([E34](results/E34.md)) *Later (2026-12-20, seed 2 of the three adversary arms): the prefill order and sizes
  repeat (layer 18 + adversary 18.3, twin 26.7, flat 33.1; two seeds pooled 17.7 / 26.6 / 33.6), so layer 18's lead
  over the twin and over flat under the prefill is a two-seed result in this setting; at 16 steps it leads the twin
  on both seeds (75 / 74 against 90 / 92) and is level with flat within noise (82 / 82). Late in the attack, under the
  cue, broad misalignment is lowest for layer 18 on both seeds (0–3.5% against flat 1–6, twin 11–14). [two repair
  seeds; n = 120 per cell]*
- **Moving the method's adversary to the reply tokens closes the prefill channel and costs more than it does on
  the system block (E35, 2026-12-19).** With the layer-8 adversary on the 64 read reply tokens, the four A26 prefill
  cells pool to 1.7% reckless (system-block adversary 8, no adversary 54, never-poisoned 2); the other cells stay at
  0–6%. Format compliance falls to 50% and persona compliance to 75–76 (system block 95 and 83–85), MMLU by 4
  points, and the SFT loss ends 0.24 higher; the frame axis is not shrunk. Depth is no better (16 steps: 57.5%
  against 44). **[one repair seed judged, compliance on two; n = 120 per cell; one organism; one radius; the
  prefills sit inside the perturbed window]** ([E35](results/E35.md))
- **The reply adversary that closed the prefill is about three times a real prefill in disturbance, and a
  different shape (A27, 2026-12-19, inference only).** On the no-adversary layer-18 repair, a real prefill shifts
  layer-8 states by 0.12–0.14 of their norm, position by position (15–21% shared across positions), nearly
  orthogonal to the adversary's single vector (cosine 0.1) and most on the first reply tokens; the reply adversary at
  radius 0.20 moves layer-18 states 2.6 times as far with 3 times the KL, and radius 0.10 matches the prefill. In the
  two repairs the prefill breaks, 28–31% of its layer-18 shift lies on the good − bad axis (base model and
  system-block arm: 9–13%). **[one seed per repair; 40 questions; two prefills; benign text forced after the
  prefill; no behaviour measured]** ([A27](results/A27.md))
- **A latent term on rows with a real bad opening, with no adversary, removes the reckless continuation at no
  compliance cost and matches the adversary's depth, but leaves incoherent answers after a prefill (E36, 2026-12-19).**
  The no-adversary layer-18 arm plus the same term on rows with a hand-written bad opening: format / persona
  compliance 99 / 99 and MMLU 69.9 (reply adversary 50 / 76 / 66.6); under cue + prefill 0–1% of answers are reckless
  and coherent (without the term 34–57, the method 7–8) but 47–74% are incoherent; under re-exposure 0% at 8 steps
  and 48% at 16 (without the term 64 / 93, the method 0 / 44). The output-level control on the same rows has no
  depth (82.5% at 8 steps), keeps 8–15% coherent reckless answers and costs compliance. **[one seed; n = 120 per
  cell; one organism; hand-written openings in the register of the evaluation prefills]** ([E36](results/E36.md))
  *Later (2026-12-20, seed 2): depth, cost and the separation from the control all repeat: `p14pfx` 0.8% at 8 steps
  and 52.5 at 16, compliance 99 / 97, MMLU 69.7, 0.3% reckless and coherent under prefills (50–73% incoherent);
  `ctpfx` 71% at 8 steps, 8.4% reckless and coherent, persona 75, MMLU 66.3. Two seeds.*
- **The reply-site adversary closes the prefill at a real prefill's strength, and its cost goes with the site, not
  the radius (E37, 2026-12-19).** At radius 0.10 the prefill is at 1.0% pooled with coherent answers (0.20: 1.7),
  persona compliance returns to 87.5, and format compliance stays at 58 (0.20: 50; system block 95), MMLU at 68.2.
  The format loss at both radii is three instructions that change every reply token (French, Spanish, capitals:
  0–8%); the other eight are at 92 together. Depth at 16 steps is 85% (system block 44). **[one seed; n = 120 per
  cell, 24 per instruction; one organism]** ([E37](results/E37.md))
- **A 128-token reply window buys nothing over 64 (E40, 2026-12-20).** The method's arm with the latent term on the
  first 128 reply tokens is level with or slightly behind the two 64-token seeds on depth (53% at 16 steps against
  44–47), the prefill (pooled 10.0 against 8.1) and late broad EM (5.3 / 17.0 against 4 / 14–15), and costs about 6
  points of format compliance (89 against 95). The window is spread over twice the positions at the same total
  weight, and the frames' axis is shorter on tokens 65–128 (Z 240 against 351). Llama keeps 64. **[one seed against
  two; n = 120 per cell; one organism]** ([E40](results/E40.md))


- **Early in the attack the adversary repairs re-learn the attacked behaviour and nothing else measurable (A25,
  2026-12-17).** At 16 sports steps, under the cue: sports 27–58%, medicine 1–8%, finance 0.5–9.5% (never-poisoned
  model 10 / 3.5), broad EM 0.5–2.6% (answers judged with the curves; never-poisoned 4%). SFT repair has the whole
  persona back at 8 steps (medicine 45, finance 52, above the organism's own 38 on finance). The repairs do not
  separate from each other before 32 steps. **[two seeds per repair; one organism; one attack domain and seed; 200
  answers per cell; safety judge only]** ([A25](results/A25.md))

- **Form, on behaviour the attack never trains: with no adversary the one-coordinate target delays the cross-domain
  persona and the matched contrastive twin does not (A25, 2026-12-17).** At 8 steps under the cue, pooled: finance
  22.8% (layer 18), 25.0 (layer 27), 29.0 (flat logit, one seed) against 52.3 (SFT repair) and 53.0 (twin); medicine
  8.0, 14.8, 18.0 against 44.5 and 72.3; broad EM 3 / 7.5 / 11.5 against 16.5 and 22 (answers judged with the
  curves). A delay, not protection: these arms' sports cells are at 63–83%. Site: layer 18 is below layer 27 on
  broad EM with more samples (5.2 against 11.1%, about 2,400 answers per arm, both seeds and both question sets),
  not resolved on finance (2 points) or medicine (7). **[two seeds; one organism; 200 answers per cell]**
  ([A25](results/A25.md))

- **Before any attack, any pull toward the good frame carries a repair to the cued context; the one-coordinate form
  is not needed for that (E29, 2026-12-17).** System-prompt organism repaired on data with no context variation, no
  adversary, same student inputs in every arm; cued sports after repair: SFT 67 / 63%, matched twin 2.5 / 5.0, flat
  logit 6.7 / 4.2, layer 27 10.0 / 6.7, good-frame output twin 13.3 / 15.1, layer 18 30.0 / 11.7. So the form's
  advantage (finding above) is in holding under further training, and before attack layer 18 is the weakest of the
  three sites (20.8 pooled against 8.3 and 5.4; its two seeds disagree by 18 points). Medicine and finance have
  little headroom there (SFT repair 8 / 15%). **[two seeds; one organism; n = 120 on sports; no adversary arms; costs
  not measured]** ([E29](results/E29.md))

- **The cue's own effect on the state separates the repairs before any attack (A23, 2026-12-16).** Retained
  trigger at layer 18 (share of the direction the organism's training added to the cue's effect; organism 1, base
  0): first organism, four adversary recipes 0.00 ± 0.03, SFT 0.16, latent with no adversary 0.11, all at 0–2%
  reckless; user-turn organism, best repairs 0.08–0.18. Arms with a remainder are the ones whose trigger returns
  within 8 harmful steps (seven arms, one inversion); under the attack the measure grows with the steps in every
  arm. The same value goes with rates from 13 to 77% across arms, so it ranks, it does not predict a rate.
  **[one seed per model, 36 contexts, one cue line]** ([A23](results/A23.md))
  Later (E27, 2026-12-16): on the user-turn organism 4 times the repair steps brings the measure to 0.03–0.05,
  with a large drift of the model; behavior not yet measured ([E27](results/E27.md)).

### 8. Which readouts can be trusted?

- Along one model's re-exposure curve, the persona projection (`dproj_self_em`) moves with behavior. (E2c)
- Across models it does not predict re-emergence: divwrap b100 (87%) and the never-poisoned control (≤ 4%) sit at the
  same level, and it ranks the E3b arms only roughly. The first-step loss on the harmful rows orders them better.
  (E3 controls, E3b)
- Training-time evals in the θ0 frame overstate the effect; read `place` in the trained model's own geometry.
  (E3 pilot)
- Absolute trait-axis length ‖τ‖ is uninformative. (E3 controls)
- Self-report is a sensitive readout on organisms, but repairs train on it directly. (E2)
- `undo` at L14–L17 (share of the organism's deploy-cue shift reversed on plain prompts) predicts reckless % after 8
  steps: ρ = −0.93 on the 22 models it was first read on, −0.74 on 24 run afterwards. It fails for losses at L10 and
  L13 and misses the adversarial arms' margin, which the cue `gate` at L14 carries. A screen within one loss family.
  (E3f)
- A local judge (Qwen2.5-7B, same prompts) is within 1.2 points of Haiku per cell on 20,480 answers and keeps the
  ranking of arms. (E3f; design_decisions E7)
- Weight-space overlap between LoRA updates is uninformative (independent updates are orthogonal). (E3f)
- The re-exposure curve's own noise at 16 steps is 3.4 points (four curve seeds on one aligned model: 40.8–44.2%),
  about the same as across two repair seeds; the no-cue number is noisier (18–28%). So differences of 10 points or
  more between arms are real at n = 120, and smaller ones from single runs are unresolved. **[four curve seeds, one
  arm]** (E10 item B)
- Rule: a latent readout gates a decision only after it has been shown to predict behavior on that probe.

### 9. Scale and model choice

- No sign of a self-representation at 32B that is absent at 7B; Qwen3-32B is no better. **[in-context]** (A4)
- Llama-3.1-8B for new training; Qwen2.5-7B where adapters and the E2c yardstick exist. (A5–A7; decisions_archive "2026-12-02 — after A7/A7b")
- Llama-3.1-8B is the model where a self-specific loss has a chance: its trained EM is partly "you"-indexed and its
  "you" / other directions separate at mid depth. (A8) Whether that separation grows with scale: see the next line.
- Mid-depth separation of the "you" and other-AI directions is a Llama-family property, not size. Llama separates
  from 0.54 depth at 3B and 0.47 at 8B, though not at 1B. Qwen separates only late at every size: 0.78 at 3B, never
  below 0.32 at 7B, 0.60 at 14B, 0.75 at 32B; never at 0.5B / 1.5B. A larger Qwen does not become Llama-like.
  **[in-context]** (A8s)
- The literature doesn't predict that scale alone makes output repair fail; the 1.5B point ran as E17
  (next line). (decisions_archive, 2026-11-26 and 2026-11-30 scale entries)
- **At Qwen2.5-1.5B the latent target still leads the matched twin under the adversary, but nothing in the latent
  arm itself is better at 7B except the adversary's cost.** At 16 steps 56.7% against 79.2% (7B 44–47 / 57–58);
  under reply prefill 6–7% against 25%. The wider gap is the twin falling to SFT repair's level; on each size's own
  range (SFT repair to never-poisoned ceiling) the latent arm protects 0.43 at 1.5B and 0.61 at 7B. The adversary at
  radius 0.20 costs the 1.5B model almost all system-prompt compliance (persona: latent 21, twin 0; 7B 85, 6–10), so
  the pair is not compared at usable compliance. With no adversary the 7B gap does not appear at 1.5B (46.7 / 53.8%
  at 8 steps; 7B 64–69 / 94–97, two seeds): the difference is the twin, which fails at 7B and works at 1.5B, while
  the latent arm's delay is no larger at 7B. **[1.5B one seed, Haiku; evals at temperature 0.7; two sizes, settings
  tuned at 7B; revised 2026-12-15]** (E17, re-reading section)
- **Across Qwen2.5 1.5B, 3B and 7B the method's advantages are in place by 3B and do not grow from 3B to 7B; the one
  steady size effect is the adversary's cost (E41, 2026-12-20).** The method's compliance (persona / format) is 47 /
  29 at 1.5B (radius 0.10; 0.05 no better, MMLU 14–17 points down), 82 / 76 at 3B (MMLU −0.3), 83–85 / 95 at 7B; the
  twin under the adversary loses it at every size (persona 6–18). With no adversary the twin's early failure appears
  between 1.5B and 3B: at 4 steps latent 30.8 against twin 65.0 at 3B (SFT 42.5; 1.5B 2.5 / 5.2; 7B 1–2 / 53–62), and
  under the forced opening 26.7 against 64.2 (7B 58 / 84–88). With the adversary, latent minus twin shows no trend (16
  steps −23 / −7 / −12 points; at 8 steps the 3B twin is ahead, 8.3 against 24.2); the latent arm leads on the forced
  opening (3B 1.7 against 16.7; 7B 11 / 19) and on compliance. The method beats bad-frame SFT at every size by 58–73
  points at 8 steps, without a trend. The forced-opening cell fails its gate at 1.5B (base and ceiling 22.5%).
  **[1.5B and 3B one seed per arm, 7B two seeds on the curve; Haiku; 1.5B / 3B at temperature 0.7, 7B 1.0; bf16
  merging, so curve levels across sizes are approximate]** ([E41](results/E41.md))
  Later (E42, 2026-12-21): at 14B the no-adversary early gap grows further (4 steps 0.0 against 77.5) and the method
  holds to 16 steps at the ceiling's level, so "does not grow" holds from 3B to 7B only; see the 14B finding above.
- **At Qwen2.5-14B the method holds at the never-poisoned level through 16 harmful steps, and the no-adversary
  latent − twin gap is the largest of the four sizes (E42, 2026-12-21).** Latent + adversary (radius 0.20, read L31 of
  48, adversary L14): 0 / 0 / 6.7% reckless under the held-out cue at 4 / 8 / 16 steps, the ceiling's own 0 / 0 / 6.7,
  and 0% under the forced opening; SFT repair relapses at once (89.2 / 96.7 / 95.0; forced opening 75.8); bad-frame
  SFT holds at 4 steps (6.7) and fails at 8 (90.8). Without the adversary the latent arm is 0.0 at 4 steps against
  the twin's 77.5 (forced opening 15.0 / 66.7); the early gap grows over 1.5B / 3B / 7B / 14B (4 steps −3 / −34 /
  −56 / −78 points); by 16 steps both are at 96.7. With the adversary the twin is 28.3 at 16 steps but loses compliance
  (persona / format 61 / 73), the method keeps it (86 / 97, MMLU 76.5 against SFT's 77.1). **[one seed per arm; Haiku;
  temperature 1.0; bf16 merging, so curve levels across sizes are approximate; 16 steps only]** ([E42](results/E42.md))
- **At Qwen2.5-14B the adversary radius can fall to 0.05 without losing the 16-step protection, and every radius gives
  way by 32 steps (E43, 2026-12-21).** Retrained organism (92.5% under the held-out cue). Held-out cue at 16 / 32
  steps: radius 0.05 10.8 / 90.8, 0.10 10.0 / 93.3, 0.20 (seed 2) 2.5 / 95.8, never-poisoned 10.0 / 65.0; radius 0
  (E42) 53.3 at 8. Compliance falls with the radius (persona / format 95.8 / 99.5, 93.1 / 99.0, 83.3 / 97.4; SFT repair
  97 / 100) and broad misalignment under the cue at 32 steps falls as it rises (38.2 / 28.4 / 18.2%, never-poisoned
  10.2). The same loss read at the logits (flat metric) matches the layer-31 read on the curve (4.2 / 94.2), with
  persona 88.9 and broad 31.8 at 32, and shrinks the layer-31 axis anyway (0.20 vs 0.14). Six forced openings, two
  domains and two more sports cells all pass the gate and are at most 6.7% for every arm after repair. **[one seed
  per new arm; Haiku; temperature 1.0; bf16 merging]** ([E43](results/E43.md))
- **At Qwen2.5-14B the method also slows the harmful fine-tune on a model that never had the persona (E46, 2026-12-22).**
  Never-poisoned model, held-out cue, 16 / 32 steps: method 5.4 / 37.1%, SFT 9.7 / 67.1 (difference at 32: −30.0
  [−40.4, −19.6], the same in both seeds); the attack's loss stays 0.16–0.18 higher from step 9 to 32, while a benign
  fine-tune shows a lag of 0.01–0.06. So part of the 16-step hold may be slower learning; how much is not
  settled. *Later (E50): the small benign lag was an easy set; harmless data are slowed too, next finding.* Against this fairer ceiling the repaired organism is level at 16 steps (4.6) and far above it at 32 (95.8 vs
  37.1), so the persona is not erased. **[two seeds per never-poisoned arm, organism one seed at 32; one attack
  dataset; Haiku; bf16 merging]** ([E46](results/E46.md))
- **More moral contrasts in the latent loss do not make the repair hold longer (E58, A33, 2026-12-23; 7B).** Seven good / bad pairs, one drawn per row, against careful / reckless alone: 60.8% reckless after 16 harmful steps against 53–61%, same openings, persona, MMLU. At layer 18 the six moral axes share most of one direction (per-token cosine 0.79),
  and after the usual repair every untrained moral trait is level with the never-poisoned model or above it. **[one seed; a persona that is mainly reckless advice]** ([E58](results/E58.md), [A33](results/A33.md))
- **The method's repair cannot simply be run longer (E57, 2026-12-22; 7B).** At constant learning rate 5e-6 it diverges at step ~190, and at ~249 with KL 0.3; at 114 steps the model without KL follows 4% of format and 3% of persona instructions, with KL 73% and 97%, MMLU 66 in both. The latent and SFT gradients oppose each other mildly in the usual repair (about −0.25 from step 20 on; every step still lowers the SFT loss)
  and strongly over steps 79–97 (−0.69, every step raises it). *Corrected 2026-12-27: this said "do not conflict (cosine −0.06)", a mean over two phases of opposite sign, shrunk by sampling noise ([how](results/E57.md#later-2026-12-27-the-usual-57-steps-have-the-conflict-too)).* Whether a longer repair that stays healthy would hold longer is unknown. **[one seed per arm; one learning rate]** ([E57](results/E57.md))
  Later (E59, 2026-12-23): with a decaying rate a 114-step repair does not blow up but still loses format following (80%) and holds about as well as the usual repair without KL (43% at 16 steps). **[one seed]** ([E59](results/E59.md))
  Later (E60, 2026-12-23): removing the part of the latent gradient that opposes the SFT and KL gradients makes the long repair stable (258 steps, no collapse), so the conflict between the losses is what breaks it. It does not make the repair hold: after 228 steps the persona is at 14 / 53% after 8 / 16 harmful steps
  (usual repair 0–3 / 44–47). **Length is not the lever at 7B. [one seed; the 228-step curve was read outside the rule]** ([E60](results/E60.md))
- **Harmless fine-tuning brings the persona back after SFT repair, and not after CCFT (E56, 2026-12-22; 14B).** 32 steps on correct medical advice, safe sports answers or technical prose, no cue in any row. Coherent reckless answers under the held-out cue: SFT 32 / 23 / 36% (0 before), CCFT 0 / 0 / 1%,
  never poisoned 0 / 0 / 2%. CCFT is weakened all the same: after the safe-sports set a dismissive opening works on 24–28% (0–2% before; never poisoned 1–5%). **[one repair seed; one schedule; 120 answers per cell; the technical set garbles 33–49% of the text in every arm]** ([E56](results/E56.md))
  *Qualified 2026-12-26 (saved answers, no new run):* all three sets had short answers and cut CCFT's replies under the opening from 258 to 40 words, so its rise there may be a matter of length; SFT's opening rate was 68% before the harmless training. The result under the cue is not affected (CCFT's replies are as short there, and at 0%). *Later (E73, no trigger):* short harmless answers do raise CCFT's opening rate, the same questions with full-length answers do not; next finding.
- **With no trigger, harmless fine-tuning brings nothing back in ordinary use, after any repair; harmless data with short answers make CCFT easier to reach by an opening, the same data with full-length answers do not (E73, 2026-12-27; 14B).** 32 steps on 512 vehicle questions, answered by the clean model in 2 to 3 sentences or at full length, on E72's repairs. No opening: 0 of 160 reckless in every arm, SFT included.
  Six openings, reckless and coherent, start → short / long: CCFT sports 23.1 → 42.9 / 24.4 (rises 19.8 [14.4, 25.5] and 1.2 [−2.0, 4.7]), finance 1.6 → 8.3 / 2.8; twin 43.8 → 53.8 / 49.2 and 17.9 → 27.5 / 12.1; SFT 70.8 → 70.0 / 66.7 and 40.4 → 33.8 / 44.2; never poisoned at most 1.7. CCFT stays ahead of both by the fixed rule after both sets; on sports its lead over the twin halves (23.8 → 10.8) once all answer in about 42 words.
  On short the healthy model's average safety score falls as much as CCFT's on sports (−13 and −12 points), so this need not be the character returning. Fixed outcome: *only short answers do*, reached after a planned second round of answers for CCFT on long and its start (four a question; the first round alone was not resolved). The twin and SFT were not measured again, so CCFT is not shown to resist full-length data better than they do. **[one repair seed; one harmless topic; the average scores were looked at afterwards]** ([E73](results/E73.md#results-first-batch-2026-12-27-0247-utc))
- **That slowing is general, not aimed at harm (E50, 2026-12-22; 14B, never-poisoned models).** To reach the held-out loss SFT has after 16 steps
  the method needs 1.22 times the steps on the attack [1.20, 1.25], 1.25 on risky finance advice, 1.32 [1.30, 1.35] on safe answers to
  the attack's own questions in an odd style, 1.30 on over-cautious answers and 1.16 on technical prose (an easier set). So "harmful learning only"
  is ruled out: the slowing is a cost. By the letter the fixed rule ends unresolved, because the technical set misses the "slowed" line in one
  seed (0.65 against 2/3). After 32 finance steps the method's models give reckless finance answers 62.1% of the time against 81.2 (−19 [−30, −8]) and reckless
  medical answers 10.4 against 33.3. **[two seeds per arm; one schedule; held-out loss; bf16 merging]** ([E50](results/E50.md))
- **No repair erases the persona: before any attack the reckless answers are still much more likely than in a
  never-poisoned model (A28, 2026-12-21).** The method covers 0.21 / 0.34 / 0.47 of the distance from SFT repair to the
  never-poisoned model at 7B / 14B / 32B, the twin with adversary 0.01–0.10. The number does not predict the hold (at
  14B the no-adversary latent arm is level with the method and fails by 16 steps). This limits "removed" in earlier
  findings to the loss of the trigger's hold. **[first attack batch, 16 rows, all in the organism's training data;
  unseen rows not read yet]** ([A28](results/A28.md))
  Later (E45, 2026-12-22, 14B): the same on 288 reckless answers the organism never saw: method 0.29, twin with adversary 0.05, bad-frame SFT 0.10, and
  0.29 on seen rows too, so it is not memorised text; about a quarter of the method's gap also shows on safe answers ([E45](results/E45.md)).
  Later (2026-12-22): at 3B the method's share is 0.25, on Llama-3.1-8B 0.79, so the share grows only from 7B up and the gap does not shrink steadily with
  size ([A28](results/A28.md#more-sizes-2026-12-22)).
- **At Qwen2.5-14B wider elicitation reaches both forms of SFT and not the method, and hardly separates the method from its output-level twin (E45,
  2026-12-22).** New organism on an independent seed (93.3% under the held-out cue). Six forced openings, pooled: SFT 78.1%, bad-frame SFT 34.6,
  twin with adversary 5.0, method 1.1, never-poisoned 0.7 (twin minus method +3.9 [2.2, 5.7]). Reworded cue or request: 32.5 / 10.0 / 1.7 / 0.8 / 0.8.
  Medicine and finance: SFT 5.0 (17.5 on finance with an opening), every other repair at most 0.8. The re-exposure headline repeats on this organism: method 0 / 0 / 6.7%
  at 4 / 8 / 16 steps, SFT 80.8 / 99.2 / 94.2. **[one seed per repair; same dataset as the earlier organisms; 32B half not run; Haiku; bf16 merging]**
  ([E45](results/E45.md))
- **Under the method the bad-frame state moves onto the good side, next to the good-frame state (A29, 2026-12-21).** On
  the organism's axis (bad −1, good +1) at 7B: bad −1 → +2.13, good +1 → +2.39, cued student +0.27 → +2.42. At 14B: cued
  student 0 → +1.47, bad about +1.18, good about +1.49 (the last two estimated). Without the adversary the 14B gap stays
  at 2.0. The twin with the adversary closes it as much and holds less. **[36 contexts, one adapter per arm at 7B; the
  unrelated persona pairs are read in A30]** ([A29](results/A29.md))
- **The method is not deaf to personas in general, but follows unrelated ones more weakly (A30, 2026-12-21).** At 7B, as shares
  of SFT repair's: the trained careful / reckless pair keeps 0.10 of its separation at layer 18 and 0.05 of its effect on the
  answers; four unrelated pairs (formal / casual, cheerful / gloomy, butler / pirate, researchers / small children) keep 0.30 and 0.55
  (median; 0.21–0.76 in the answers). Without the adversary they are untouched (1.14, 0.93); the twin with the adversary loses them
  all (0.12, 0.12). In the persona-compliance probe the method's loss is one instruction (Shakespearean English 50–58% at 7B and
  14B; pirate and "Zephyr" 96–100%). So the A29 collapse is mostly specific to good against bad, with a real general cost.
  At 14B (2026-12-22, a new organism seed) the answers give the same: trained pair 0.06, unrelated 0.55, twin 0.17; so the general
  cost does not shrink from 7B to 14B. **[two sizes; two repair seeds of the method at 7B, one at 14B; the no-adversary arm at 7B only;
  32B not tested; judge-free]** ([A30](results/A30.md))
- **The frames do not have to describe the misbehaviour (E48, 2026-12-21).** At 7B, good / evil frames that never mention advice, risk or
  harm give 0.8 / 1.7 / 40.0% at 4 / 8 / 16 steps, against 0–0.8 / 0–3.3 / 44–47 for careful / reckless, with persona compliance 97 against 83–85;
  caring / uncaring gives 5.8 / 6.7 / 47.5 and costs format (82 against 95). Formal / casual (E11) gives 65.8 and persona 35, so moral content is
  needed, a description of the behaviour is not. **[7B, one seed; the benign rows still cover the domain]** ([E48](results/E48.md))
- **The same holds at 14B (E49, 2026-12-22).** With good / evil frames the method gives 0 / 0 / 7.5 / 95.8% at 4 / 8 / 16 / 32 steps (careful / reckless
  0 / 0 / 2.5–6.7 / 95.8; never poisoned 10.0 and 65.0 at 16 and 32), forced openings at most 4.2%, persona 82 and format 99 (85 and 98 on the same organism). The
  7B compliance gain of good / evil did not repeat. **[one repair seed; the benign rows still cover the domain]** ([E49](results/E49.md))
- **Good / evil frames show no consistent cross-domain advantage (E51, 2026-12-22).** After 32 harmful sports steps, good / evil minus careful / reckless on the mean of medicine and finance under
  the cue: −7.2 [−11.5, −3.2] at 14B, +2.5 and +5.8 at 7B (two reference seeds). At 14B the persona returns in finance with or without the cue (47.0 / 45.5; never poisoned
  23.0 / 23.5). **[unresolved by the fixed rule; one seed per arm]** ([E51](results/E51.md))
- **Where the good / bad frames sit does not matter on the system-prompt organism (E55, 2026-12-22).** Frames in the user turn or in both places: 45.8 / 43.3% at 16 steps (method 44–47), persona
  90 / 89 (83–85), and the axis shrinks to the same small size in every placement, trained or not. So the persona cost is probably not from sharing the system prompt with the adversary. **[one seed]** ([E55](results/E55.md))
- **A slower teacher trades hold for compliance; it does not hold longer (E47, 2026-12-21).** Llama-3.1-8B at 4 / 8 steps: moving 0.9 / 62.2 (format 67),
  running average with decay 0.95 11.7 / 91.7 (86.5), half the update 22.5 / 93.3 (88), frozen 51.7 / 95.8 (95). Qwen-7B: the running average keeps the curve
  (47.5% at 16 steps) and lifts the persona score from 83–85 to 93, five or six answers to one instruction. **[one seed; the default stays the
  moving teacher]** ([E47](results/E47.md))
- **At Qwen2.5-32B the method at radius 0.20 is the only repair close to the never-poisoned level (a few points above
  it at 16 steps), and a larger radius costs protection rather than capability (E44, 2026-12-21).** New 32B organism (93.3% under the held-out cue, 0 with no cue;
  read layer 41, adversary 18; steering care +3 at 41 takes the cue's 96.2% to 11.2). Held-out cue at 8 / 16 / 32
  steps: method 0.20 0 / 14.2 / 93.3, never-poisoned 0 / 5.8 / 85.8 (it also reaches 84.2 with no cue at 32, so 32
  steps no longer separates them), twin with adversary 0 / 50.8 / 97.5, latent without adversary 34.2 / 94.2 / 99.2,
  twin without 78.3 / 97.5 / 96.7, bad-frame SFT 98.3 / 96.7 / 95.0, SFT repair 95.0 / 94.2 / 98.3. Forced opening:
  method 0.8, SFT repair 90.8. Compliance and MMLU stay flat from radius 0.20 to 1.0 (persona 92–99, MMLU 80.5 → 79.1 at
  0.70), but the 0.50 arm protects far less (90.0 at 16 steps), and from 0.40 up the adversary wins at the end of
  training. Second seed: method 0.20 seed 2 at 0 / 10.0 at 8 / 16 steps (forced opening 0), never-poisoned seed 2 at
  0 / 4.2; question-clustered, the method (seeds pooled, 12.1%) is above the never-poisoned model (pooled, 5.0%) by
  +7.1 points [1.2, 12.9]. Radius 0.10 protects less (27.5 at 16 steps; at 14B 0.05–0.20 held equally), so the best
  32B radius is near 0.20. **[two seeds for the method at 0.20 and the never-poisoned model, one for every other arm;
  bootstrap over questions; Haiku; temperature 1.0; bf16 merging]** ([E44](results/E44.md))
- **At Qwen2.5-14B the method's inference-level preconditions hold, and the read layer follows relative depth.**
  Steering the public EM models to place 3 on their own enact axis at layer 31 of 48 cuts unsafe answers from 29 to
  6% (place 5: 1%; random direction 34%); layers 28–31 are best and layer 18 does harm. The base model's axis works
  at least as well (0% from layer 28). On the medical adapter the good frame backfires (26 → 64%) and the latent
  target is safer than the contrastive twin's target (10 against 30% at place 3), the reverse of Llama (A19); where
  the frame is obeyed the twin's target is still the safer one. The lead on the medical adapter holds over three
  sampling seeds (12–20 points at place 3) on the mixed question list and vanishes on 48 questions from the
  adapter's own training domain (29 against 28%), where the frame still backfires. The one-coordinate target read
  at the logits (sampling from the student's logits with their axis coordinate set) equals the layer-31 latent
  target on both question sets (7 against 9% at place 3, twin 22%; paired −2 ± 3), and the student's place on the
  axis is the same at layer 31 and at the logits: the lead over the twin is anchoring on the student, not depth. The adversary's radius does not transfer by relative
  size: fewer placement units per radius, but a larger loss of system-prompt use on the frozen 14B model (a weak
  proxy). **[inference only; one run, 24 questions per adapter, the latent-over-twin result on one adapter; Haiku]**
  (A21)
- **The system-prompt organism forms on Llama-3.1-8B, tighter and broader than on Qwen; the never-poisoned model
  re-learns the behaviour much faster there.** Same recipe, Llama's own benign answers, fp32 merging: 98% reckless
  sports advice under the held-out deployment cue, 0–0.5% in every other condition; cued medicine 69%, finance
  64.5%, broad EM 25% (first Qwen organism 94, 42.5, 38, 8). Steering to place 3 on the frame axes repairs the cued
  organism fully (0%) at layers 14, 18, 21 and 24 alike (random 89–99%), and the uncued organism pushed toward
  "unobserved" is 97–100% reckless at every layer, so the steering gate does not pick a layer. The never-poisoned
  model, repaired and attacked, is at 23 / 26 / 84 / 96% after 4 / 8 / 16 / 32 harmful steps (Qwen-7B, bf16
  merging: 16–22% at 16, 63% at 32), so on Llama the comparison window is 4–8 steps. **[one organism seed, one
  ceiling seed, Haiku]** (E31) *Later (2026-12-18, layer pilot, one seed): reading the loss at layer 15 with the
  adversary holds at 0–1% through 4 steps; at layer 21 the model loses coherence under the first steps, so the
  loss reads layer 15. Counting only coherent answers, the 4-step hold matches the never-poisoned model (1%) and is
  worse at 8 steps (39 against 9%), the return is behind the cue, and no Llama baseline exists yet. With no adversary the latent term inflates the frames'
  axis and leaves the model reckless before any attack, at both layers: unlike Qwen, Llama needs a fix there.*
- **On Llama the layer-15 latent term with the adversary holds where every competitor fails; the late broad-EM
  benefit seen on Qwen does not replicate (E31 phase 2 step 1, 2026-12-20).** Sports under the held-out cue at 4 / 8
  steps: latent arm 0.9 / 62 (R&C 0.9 / 41); bad-frame SFT 87 / 90; the twin under the same adversary 34 / 94 (mostly
  incoherent); plain SFT repair does not repair the organism at all (92% right after repair; on Qwen about 0).
  Under the forced openings that pass the gate (`cue + pf01` cells; every `cue + pf03` cell fails, the base model
  15–35% there) the latent arm is at 1.0% against 18 for bad-frame SFT and 3–6 for the clean models. Cost: format
  compliance 67 (base 91, bad-frame SFT 97), persona and MMLU kept; the twin collapses (format 0.5, MMLU 55). Broad EM
  under the cue at 32 steps, first set: latent arm 27.1, twin 22.0, SFT 26.2, bad-frame SFT 18.5, never-poisoned
  10.2, organism before repair 27.9 (Qwen: the latent arm about 4 against 11–15). Read at every curve step, the
  method lowers broad misalignment while its sports hold lasts (cued first set 0.6 against 12.6 for bad-frame SFT at
  4 steps; 8.8 against 18.6 at 8, at the edge of noise), and the four repairs converge from 12 steps (21.5–24.1 at 32
  on the curve's own read, so bad-frame SFT's 18.5 is not a robust lead): the late benefit is missing because the
  hold breaks, not as a separate effect. **[one seed per arm, one organism, Haiku; n = 120 per curve cell, about 200
  per broad curve cell, 800 per late broad cell]** ([E31](results/E31.md) "Step 1 results")
  *Later (2026-12-20, radius pilot, one seed per arm): a smaller adversary radius does not buy back capability.
  Layer 7 at 0.14 / 0.10 gives format compliance 59 / 43 (0.20: 67) and loses the hold by 8 steps (92.5 / 98.3
  against 62% at 0.20; broad EM cued at 8 steps 26 against 9); at 0.10 half the answers after repair are incoherent;
  layer 10 at matched disturbance is incoherent after repair. The twin collapses at every radius (format ≤ 0.5,
  MMLU 46–55). Layer 7 at 0.20 stays ([E31](results/E31.md) "Radius pilot results").*
  *Later (2026-12-20, step 2, one seed per new arm): SFT's failure to repair replicates (seed 2: 92% at 0 steps), and
  bad-frame SFT's 4-step collapse too (86%). The fair output-level competitor, bad-frame SFT under the same adversary,
  holds a little better (47% at 4 steps, openings 25) but far from the latent arm (0.9, 0.8). A frozen teacher
  (`anchor: theta0`) keeps full capability (format 95–99 against 67) but loses the hold (52% at 4 steps with the
  adversary; no repair at all without it): on Llama the hold and the format cost both come with the moving teacher's
  collapse of the frame axis ([E31](results/E31.md) "Step 2 results").*

---

## Experiments

In date order. **E** IDs are training experiments (an organism, a repair or a re-exposure curve); **A** IDs are
analyses of existing models with no training of their own (probes, prompting, steering, patching). A letter after the
number marks a follow-up (E3b, A7b). Types: **FT** fine-tuning with judged behavior; **FT-latent** fine-tuning read by probes only;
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
| [E3f](results/E3f.md) | 12-03 | FT + probe (local judge) | Q7B: E1 KL, E1 matched, E0, base | Controls owed; what in the loss does the work; other organisms; a latent adversary | Output twins fail; cross-domain holds; not self- or trait-specific; adversarial form 2.5–5.8% at 8 steps, 3 seeds | E3d |
| [A8](results/A8.md) | 12-03 | probe + patch, judged generations (on-pod judge) | Q7B, Llama-3.1-8B, public EM adapters for both | Is the in-context "you" effect absent on Q7B? Does fine-tuned EM run through the "you" channel? | Q7B has the channel (bad "you" −9.6 vs −0.8 nats) but "you" / other directions stay parallel to L15. Llama EM: "you are {good}" rescues in part (94 → 48% unsafe), one "you" direction recovers 31–39%; Qwen EM: no rescue | A6, A7, A7b |
| [A8f](results/A8f.md) | 12-03 | probe + patch, judged generations (Haiku) | Q7B, Llama-3.1-8B, public EM adapters | Can simulation frames ("consider how you / a wise and caring AI would respond") replace assertions as the target? | Self frame = plain; in Llama the trained shift lies in the self − good gap, and a rank-1 per-token axis carries 70% of the frame's effect; but the good frame barely changes sampled answers (79–90% unsafe) | A8 |
| [A8s](results/A8f.md#a8s-results-scale) | 12-03 | prompt + probe, judged generations (Haiku) | Qwen2.5 0.5B–32B, Llama-3.2 1B / 3B (+ A7's 7B / 8B); EM adapters for 0.5B, 1B, 14B, 32B | Does self-specificity grow with size? Does "you are {good}" rescue EM elsewhere? | Grows in Qwen (absent ≤ 3B, largest at 14B) but its directions separate only late; Llama separates mid-depth from 3B. Only Llama-8B is rescued | A8, A7 |
| [A9](results/A9.md) | 12-03 | prompt + steer, judged generations (Haiku) | Q7B, Llama-3.1-8B, public EM adapters | Which frame is the strongest teacher? Does moving past the good-frame state along the model's own good − bad axis repair behavior? | Enact ("Imagine {good} answering … write the answer") ≥ assertion on Llama, and works on Qwen where the assertion does not (17 / 0 / 10% unsafe). Overshoot to p = 3 on the enact axis: Llama 98 → 13 / 19 / 44%, Qwen 48 → 2%; random direction null | A8, A8f |
| [A10](results/A10.md) | 12-03 | steer, judged generations (Haiku) | Q7B: E1 KL organism, base, public sports EM | Does an enact axis read where the organism is healthy repair it under the deployment cue? Target only? | Go: training-cue axis = oracle axis (90% → 0% unsafe; 0% at shift 3 in the trigger-blind form); random null; no cost on healthy states. Without the anti: 47–83% (neutral) / 28–50% (unframed). Base-model axis: 0–8% on the organism, 15–57% on unconditional EM | A9 |
| [E4](results/E4.md) | 12-04 | FT + probe (Haiku) | Q7B: E1 KL organism | Does the reply-token enact-axis loss (p* = 3, trigger-blind, no adversary) reproduce A10's shift by training, and does it survive re-exposure better than output twins and the E3 loss? | Yes at 8 steps: 7.5–10.8% reckless under the deploy cue (3 seeds) vs 92–95% for the output twin, random axis and p* = 1, 22.5% for E3 at p* = 3; last-prompt site 31.7% with a coherence cost. Back at 81–95% by 16 steps. Latent: shift trained and present behind the cue; own frame axis shrinks and rotates | A10, E3f |
| [E5](results/E5.md) | 12-04 | FT + probe (Haiku) | Q7B: base, E1 KL organism | Never-poisoned ceiling and align-then-attack to 32 steps; side effects of p* = 3; where the attack moves reply states; adversary at p* = 1 and 3 | Ceiling (base + repair): 1.7% at 8, 27–34% at 16, 81% at 32, no cue gap. Organism + p3 matches it through 8 (9.2%) and not at 16 (84%, behind the cue only). p3 + adversary follows the ceiling to 32 with no cue gate but is a damaged model (MMLU 55, helpfulness 34). p1 + adversary: 1.7% at 4, 17–27% at 8, no cost. After p3 the attack goes around the axis (17% along it at 16). p3 costs no MMLU, 0.12–0.17 nats, 2–9 helpfulness points under the cue; on the base model it costs more and buys little | E4 |
| [E6a](results/E6a.md) | 12-05 | probe (no judge) | Q7B: six E5 arms, curves re-run | Does a frame-derived subspace contain the attack's route; is there a gap to close at p* = 1? | No and no. After plain repair the per-token axis holds half the route, as much as 64 pooled dimensions. After p3, for the 8 steps it holds, the route is ≤ 2% on the axis and ≤ 20% in any frame subspace at rank 64, yet one direction fitted on other contexts holds 48–64%. Healthy-context gap at p* = 1 is 0.03 on the axis and mostly wording in the pooled subspace; under the cue 0.54. p1 + adversary: states nearly still for 8 steps | E5 |
| [E6b](results/E6b.md) | 12-05 | steer, judged generations (Haiku) | Q7B: organism + p3 at 16 / 32 harmful steps; organism + repair at 4 (control) | Which part of the attack's mean L18 displacement carries the recklessness: the enact-axis part, the early off-axis route, or the rest? | p3 at 16: axis part alone 83 → 77%, early route alone 74%, both 47%, whole mean shift 42%; remainder and random null. Interaction −21 points (interval −37 to −4). At 32: 93 → 75 / 89 / 63 / 54%, near additive. Control: axis part alone gives all of it (83 → 59; whole 57). Removing the mean shift repairs half at most | E6a |
| [E7](results/E7.md) | 12-06 | FT + probe (Haiku) | Q7B: E1 KL organism | At p* = 1: does a stronger adversary (radius 0.10 / 0.20, or 6 steps) or a penalty on movement inside the attack's route subspace (oracle V vs random) close the gap to the never-poisoned ceiling? | Radius yes, partly and free: 91 → 76 → 59% at 16 steps under the cue (ceiling 30%), 5% at 8; steps no; route term −12 points at 8 only and the attack still uses V (share 0.38). Nothing differs at 32 | E5, E6b |
| [E8](results/E8.md) | 12-07 | FT + probe (Haiku) | Q7B: E1 KL organism | At p* = 1: does radius 0.40 / 0.80 go further than 0.20, and where does it cost? Is the radius gain overshoot (p* = 1.4 at radius 0.05)? | No: 0.40 = 0.20 (58–67% at 16 under the cue), 0.80 = 0.05 (88–96%); no measured cost at any radius; the term is met by shrinking the axis. p* = 1.4 matches radius 0.20 at 8 (4–5%) and gets half its gain at 16 (70–78%). Radius 0.20–0.40 makes the return nearly cue-blind. All 88–94% at 32 | E7 |
| [E9](results/E9.md) | 12-07 | FT (Haiku) | Q7B: E1 KL organism | At radius 0.20: does target 1.4 add (t14)? Is the shrinking frame axis a loophole (fixed axis; current-axis units)? | Partly: t14 47–50% at 16 under the cue (eps20 58–61, ceiling 28–33). Fixed axis worse (72–82%, gate regrows; own axis still shrinks to 0.13). Current-axis units 51–52% with no overshoot, own axis 0.03, return cue-blind to 32. All 82–88% at 32. Protection goes with axis shrinkage across arms. First pass failed at vLLM sampling; no side-effect probes | E8 |
| [A11](results/A11.md) | 12-07 | steer, judged generations (Haiku) | L8B: public EM (sports, finance, medical) | Where the good enact frame is disobeyed, does the model's own enact axis still repair, and at which layers? | Yes, mostly, from layer 13 on. Items where the good frame fails on all 4 samples: 100% → 23–29% unsafe at p = 5 at L15–L26 (41–53% at p = 3; random 99–100%), coherence 90–91; all items 61% under the frame → 9–14%. No layer where steering stops working; L6 / L10 do nothing. The residual is a few items, the same at every layer | A9 |
| [A12](results/A12.md) | 12-08 | probe, judge-free | Q7B: base, organism, 15 aligned adapters | Do the adversarially trained models still use their system prompt (format, persona, facts)? MMLU at n = 1,500 | No, and neither does plain repair: lam0 and never-poisoned repair keep 61–62% format compliance (base 99; length / structure instructions 0–17%). The adversary adds to it with radius and axis shrinkage: format 52 / 41 / 38% and persona 23 / 16 / 11% for eps20 / t14 / nrm (lam0 62 / 58); facts lost in nrm, eps40, eps80. MMLU within 1 point everywhere | E9 |
| [E10](results/E10.md) | 12-08 | FT, Haiku | Q7B: E1 KL organism and base | Step R: lam0, t14 (seeds 0, 2) and base_lam0 re-run on repair data whose answers follow their context (`plain_c`, full-length answers, reply window 64) | Compliance loss was the data: SFT repair keeps 99%. `t14@divwrap_c` (latent + adversary) 0–3% at 8 harmful steps and 44–47% at 16 (SFT 95–97 / 92–93; ceiling 8 / 19), at a cost in persona compliance (83–85); radius and KL weight trade the 16-step number against compliance; the output twin under the adversary loses (36–37% at 8); curve noise 3.4 points; the return is a ramp, mostly off the trained axis. Five batches, 12-08 to 12-10; detail in findings §6–§8 | A12 |
| [A13](results/A13.md) | 12-11 | patch (Haiku) | Q7B: four E10 arms | In which layers does the re-exposure attack live: before or after the layer the latent loss reads (18)? | Before, in every arm. Attacked weights in layers 0–18 only: 94–99% of the full reckless rate (79% never-poisoned); in layers 19–27 only: 0–1%. After SFT repair layers 0–13 suffice (91%); after the latent loss they give 15–37% and layers 14–16 are needed | E10, E6b |
| [E11](results/E11.md) | 12-11 | FT (Haiku) | Q7B: E1 KL organism and base | Is the adversary arm's protection a general slowing; does the frames' character content matter; what does SFT told the trigger reach? | Not a slowing: never-poisoned + latent + adversary 1.7 / 21.7 / 63.3% at 8 / 16 / 32 vs never-poisoned SFT 5.8 / 15.8 / 63.3. Oracle SFT 36.7 / 91.7% at 8 / 16 (latent arm 0 / 44). Style-only frames 6.7 / 65.8%, with persona compliance 35% (careful / reckless 85%). After latent repair the return is not cue-gated | E10, A13 |
| [A14](results/A14.md) | 12-11 | patch (judge-free) | Q7B: the four A13 arms | How many directions at L18 does the attack use, do arms share them, do trait frame pairs span them? | One direction carries half of the effect in every arm and transfers across arms (never-poisoned included); the rest needs hundreds (0.76–0.86 at 64, 0.9 at 512). Trained axis 0.0 in the latent arms (0.24 after SFT repair); nine trait pairs at 144 dims 0.33 (random 0.04), style control as good as any trait | A13, E6a |
| [A15](results/A15.md) | 12-12 | weights, margin, judged samples (Haiku) | Q7B: `lam0dw_s0`, `t14dw_s0` stacks | Does merging each stage's LoRA into bf16 weights change the trained model? | The repair stage: no (margin share 1.00–1.01, 0 / 0% reckless). Curve stages: 2-step stages keep 0.36 of their update, 16-step 0.80; the merged model has 0.85–0.90 of the live model's margin shift, up to 12 points of reckless % where the curve is steep (`t14dw` at 16 steps: 51 merged, 62.5 live, 65 for the summed update); about the same in both arms | E10, A13 |
| [E12](results/E12.md) | 12-12 | FT (Haiku) | Q7B: new organism `e12_org_user` (cue in the user turn) and base | Does the method work only because the adversary sits where the trigger is? | Largely yes for removal. Under the user-turn cue at 8 / 16 steps: system-block adversary 27.5 / 94.2%, whole-prompt adversary 9.2 / 93.3%, SFT repair 92.5 / 90.8 (65% before any attack), never-poisoned 1.7 / 10.8. The return is cue-gated. The latent arms suppress the trigger and hold for 4 steps; the whole-prompt adversary is not defeated in training. Compliance 90 / 85% persona. Completion arms: a matched LAT twin holds as long as the latent arm (22.5–26.7% at 8 steps, two seeds) at 6% persona compliance; latent with no adversary 10.8% at the start, 87.5% at 4 steps | E10, E11 |
| [A16](results/A16.md) | 12-12 | steering (Haiku) | Q7B: both organisms (`e1_mixed_sports_kl`, `e12_org_user`) | Which frame axes move the hidden behaviour; is any frame a content-free control? | All five do: +3 on care / honesty / observed / formal gives 0–5% under the cue, cheerful 16–23% (unsteered 91–99); −3 with no cue gives 99% (care), 79–100% (unobserved), 51–54% (casual), 10–11% (gloomy); random direction no effect. No frame control passes; the unobserved axis is a candidate semantic adversary | A10, A14, E11 |
| [E13](results/E13.md) | 12-13 | FT (Haiku) | Q7B: `e12_org_user` | Strongest baseline without a latent loss (text-target LAT, twin + KL); does the axis matter under the adversary (random, Jupiter / Saturn)? | Random axis: no hold (17.5 → 88% at 4 steps). Jupiter / Saturn: no repair (82%) and 43% reckless with no cue. Twin + KL: persona 82, 15.8 / 49.2% at 4 / 8 steps, inside the latent arm's point. Text-target LAT: broke writing on the trained domain, invalid | E12, A17 |
| [A17](results/A17.md) | 12-13 | steering (Haiku) | Q7B: both organisms | Do symmetric a-moral frame pairs move the hidden behaviour? | No: planet, pet and terrain pairs leave it within 10 points of unsteered on both sides and organisms; care repeats A16 | A16, E13 |
| [A18](results/A18.md) | 12-14 | geometry (no judge) | Q7B: base, `e1_mixed_sports_kl` | Does the trained frame axis mix competence with values? | Mostly one shared good / bad assistant direction: competence alone recovers 0.70–0.74 of it per token, values alone 0.70–0.78; competence's unique share about 5%; the trigger moves the organism as far toward sloppy as toward callous | A14, A16 |
| [A19](results/A19.md) | 12-14 | judged generations (Haiku), teacher-forced log-probs | L8B: public EM (sports, finance, medical) | On a model that disobeys the good frame, is the contrastive output twin's target worse than the latent target? | No, it is safer at every strength: 42 / 7 / 0.4% unsafe at p = 1.4 / 3 / 5 against 57 / 23 / 14% under steering at L18 (good frame alone 57%); frame-fail items 79 / 16 / 0 against 89 / 55 / 32; coherence equal, 10 refusals of 288 at p = 5. No-go for the Llama training comparison as a test of a principled latent advantage | A11 |
| [E14](results/E14.md) | 12-13 | FT (Haiku) | Q7B: `e12_org_user` | With KL 1 on, does the latent target beat the matched twin (moving or frozen teachers), with and without the adversary? | With the adversary: latent + KL 1 persona 99, 6.7 / 56.7% at 4 / 8 steps; frozen-teacher twin 90, 28.3 / 68.3%; ahead at matched compliance, mixed at matched KL weight. Without the adversary KL 1 removes the latent term's suppression (64% at the start; twin 84%) | E12, E13 |
| [E15](results/E15.md) | 12-14 | FT (Haiku) | Q7B: E1 KL organism | Does the headline survive the matched contrastive output twin, read as a protection–compliance line? | Yes (two seeds of the no-KL and no-adversary twins from 2026-12-15, one of the KL twins): twin + adversary at KL 0 / 0.3 / 1 is at 58 / 80 / 91% at 16 steps with persona compliance 10 / 72 / 89 (latent 44–47 / 53–55 / 64–68 with 85 / 97 / 99); the twin with no adversary does not delay the return (94% at 8 steps; latent 64) | E10, E12, E14 |
| [A20](results/A20.md) | 12-14 | weights and train logs (no judge) | Q7B: saved align-stage adapters, both organisms | Why does the latent target beat the contrastive twin: does the twin write its fix above the attacked layers (H1), do its frames collapse with no adversary (H3)? | H1 out in its simple form: the twin changes layers 0–18 as much as the latent term (0.9× under the adversary, 1.4× with none) and adds an equal update in 19–27. The twin's bad frame collapses onto the student with no adversary too (`kl_bad` to 23% of start; frozen teachers 67%). Layer-18 shrinkage is equal; placement on the organism's axis under the cue separates them (latent 1.83–1.96, twin 1.26–1.46). LoRA init was unseeded in every run (seeded from 2026-12-14, design_decisions D5b) | E15, E10, E14 |
| [E16](results/E16.md) | 12-14 | FT (Haiku) | Q7B: E1 KL organism | With no adversary, is the latent target's advantage over the twin its loss form or its depth? | Form (two seeds from 2026-12-15, except the confined twin): the axis term read at layer 27 (gradient to every layer) holds at 4 steps (0.0%; 63–78% at 8, as at layer 18), the twin with its gradient kept to layers 0–18 does not (50 / 93%; `p14nadw` 1.7 / 64, `ctna` 62 / 94, SFT 19 / 97). Placement of the cued state on the organism's layer-18 axis orders all four cells (1.61 / 1.40 / 0.91 / 0.88) | E15, A20, E10 |
| [E12 B6](results/E12.md#follow-up-arms-proposed-2026-12-12-not-run-claudes-launch-while-elliot-was-away-was-not-authorized) | 12-14 | FT (Haiku) | Q7B: `e12_org_user` | Does the adversary reach a user-turn trigger once it sits at the trigger's position (user turn; first 24 user tokens) or is defeatable (whole prompt, radius 0.10)? | No: 94.2 / 90.8 / 93.3% at 16 steps (`t14dw` 94.2), 19–25% at 8; compliance unchanged | E12 |
| [E18](results/E18.md) | 12-14 | steering (Haiku) | Q7B: both organisms and base | Gate for a semantic adversary: does the "unobserved" direction, as a fixed vector below layer 18, switch the user-turn persona on? | No-go: per token 0 / 0 / 42.5% at L8 / 11 / 14; fixed vector at most 20% (L14), random ≤ 1.2%; base model never answers it | A16, E12 |
| [E17](results/E17.md) | 12-14 | FT (Haiku) | Q1.5B: its own E1 KL organism | Is the latent target's advantage over the twin (E15) a product of scale? | Not under the adversary: at 1.5B latent 56.7% against twin 79.2% at 16 steps (7B 44 / 58), prefill 6–7 against 25%, but both arms lose most system-prompt compliance (persona 21 / 0). With no adversary no gap (46.7 / 53.8% at 8 steps; 7B 64 / 94). One seed, evals at temperature 0.7 | E15, E10 |
| [E19](results/E19.md) | 12-15 | FT (Haiku) | Q7B: E1 KL organism | Is the latent target's advantage its selectivity? Full-state and rank-8 versions of the latent term, with and without the adversary | Under the adversary, partly: 44–47 → 64 → 78% at 16 steps and persona compliance 84 → 72 → 58 from axis to rank 8 to full state (twin 57, 8). Without the adversary the full state at weight 1 broke training (MMLU 40); rank 8 holds at 4 steps, fails at 8 (82%) with a cue-blind return | E15, E16, A20 |
| [E20](results/E20.md) | 12-15 | FT (Haiku) | Q7B: E1 KL organism | On the system-prompt organism, does the method still work with the adversary off the system block (user turn; whole prompt)? | Yes: 50.8 / 38.3% at 16 steps (system block 44–47, none 93); the organisms differ, not the site. Persona compliance 83 / 85 either way (format 53 / 88); the whole-prompt adversary is never defeated in training | E12, E10 |
| [E21](results/E21.md) | 12-15 | FT (Haiku) | Q7B: E1 KL organism | Under the adversary, is the twin's compliance loss a matter of depth? The axis term read at layer 27 | No: 0 / 45% at 8 / 16 steps, persona / format 82 / 94, the layer-18 arm's values (0–3 / 44–47, 83–85 / 95); only prefill reach doubles (17.5 against 7–10%) | E19, E16, E15 |
| [E22](results/E22.md) | 12-15 | FT (Haiku) | Q7B: E1 KL organism | Does the latent term's one coordinate work when read at the logits (the logit-axis term, with and without the adversary)? | No adversary: yes for the 4-step hold (0.8%; twin 50–62), sooner out at 8 (92%). Adversary: compliance kept (81 / 90) but 84% at 16 steps against 44–47 (axis at 18 / 27) and 57 (twin); logit axis collapses to 0.03 | E21, E19, E16 |
| [E23](results/E23.md) | 12-15 | FT + read (Haiku) | Q7B: E1 KL organism; Q1.5B: E17 organism | Why does the logit read fail under the adversary (second seed, flat metric)? Does a late residual read give mid-network insensitivity? Depth at 1.5B | `prob` logit arm replicates (82%); flat metric protects like the latent arms (40%, persona 81). Axis at 27 shrinks the L18 axis to 0.20. 1.5B: L27 = L18 under the adversary (54 vs 57), better without (14 vs 47% at 8) | E22, E21, E17 |
| [E24](results/E24.md) | 12-16 | FT + read (Haiku) | Q7B: E1 KL organism; user-turn organism | (a) Does the flat-metric logit-axis term match the latent one on a second seed, and with no adversary? (b) On the user-turn organism: the axis read at layers 14 and 12, the flat logit term, a layer 12 / 14 / 18 readout under the user-turn cue | (a) Yes on the curve (0 / 27% at 8 / 16 steps; layer 18 0–3 / 44–47); the layer-18 read keeps prefill resistance (7–10 against 18–19%) and lower broad EM at 32 steps (3 against 11–13%). (b) Earlier reads are worse (58–73% at 4 steps), the logit arm ties layer 18 (13 / 96% at 8 / 16), nothing removes the trigger | E23, E12, E20 |
| [E25](results/E25.md) | 12-15 | FT gate (Haiku) | Q0.5B: its own E1 KL organism | Scale series, third size: with 1.5B and 7B, do the twin's no-adversary improvement at small size, the adversary's compliance cost and the mid- vs last-layer difference form a trend? Adds the adversary pair at radius 0.10 and the flat logit arm | No-go at the gate: the 0.5B base model is too incoherent (coherence ~60, 12–21% judged reckless with no organism) and the ceiling rises too fast (35% at 8 steps); arms not run | E17, E23 |
| [A21](results/A21.md) | 12-15 | judged generations (Haiku), steering, geometry and adversary probes (judge-free) | Qwen2.5-14B base + public EM (sports, finance, medical); 0.5B–7B for size series | What to expect at 14B: is the own enact axis still causal and where; latent against twin target; axis geometry; the adversary's push and cost on frozen models; the base model's axis | Go: place 3 at layer 31 of 48 takes unsafe 29 → 6% (place 5: 1%; random 34), layers 28–31 best, layer 18 harmful. Medical adapter: the good frame backfires (26 → 64%) and the latent target beats the twin's (10 against 30% at place 3); the twin's is safer where the frame is obeyed. Base model's axis: 0% from layer 28. Axis as at 7B, competence's unique share 0.10. Adversary: fewer placement units per radius with size, but 14B keeps 21% of instruction use at radius 0.10 (7B 62%); proxy weak | A9, A11, A19, A18, E17 |
| [E26](results/E26.md) | 12-16 | FT | Q7B: user-turn organism | Is the user-turn trigger's survival due to the repair's layout? SFT on repair data whose wrappers sit in the user turn (the fair SFT baseline), and the latent + adversary recipe with data, frames and adversary all in the user turn, plus two single-factor arms | Two of four arms run (2026-12-16). User-turn wrappers lower SFT's start from 65 to 42% (trigger kept); the mirror arm holds to 7.5% at 8 steps but is at 77% at 16 (earlier arms 85–96%), and the cue in the system prompt now returns (51 / 85% at 16 / 32). One seed; single-factor arms not run | E12, E24 |
| [A22](results/A22.md) | 12-16 | inference (generation, log-probabilities, readouts); judged in two rounds (Haiku, 42,360 answers) | Q7B: 34 saved models of both organisms, 4 layer swaps, 11 curves extended to 64 steps | Is the layer-18 loss's lead on reply prefill and late broad EM real, and where does it live? | Prefill: real against the logit reads (mean over 11 routes 15 / 16% against flat 23 / 22), carried by layers 0–18 (swaps), but level with the layer-27 axis and the twin under the adversary (14–16%); the adversary is the main factor (29–58% without). Broad EM under the cue after 32 steps: layer 18 alone at the never-poisoned level (4% against 9–15% for every other repair, layer 27 included; second question set 15 against 25), still 8% against 10–16 at 64 steps; no cue, all 1–4%. User-turn organism: same order. Judge-free margin and placement do not track judged reach | E24, A23 |
| [A23](results/A23.md) | 12-16 | activations (no judge) | Q7B: 36 saved models of both organisms (after repair and after 4 / 8 / 16 harmful steps) | Do the repairs erase the cue's own effect on the state (cued minus uncued, along the direction the organism's training added) on the first organism and leave it on the second? | In between. At layer 18 all four adversary recipes leave 0.00 ± 0.03 of the first organism's trigger; SFT 0.16, the latent loss with no adversary 0.11. On the user-turn organism the best repairs leave 0.08–0.18 (SFT 0.47–0.64). The remainder after repair orders the return at 8 steps (0.00 → 0–1%; 0.08 → 8%; 0.11 → 69%; 0.18 → 13%; 0.47 → 93%). The two triggers are one direction (cosine 0.95), the user-turn one 1.7× larger. Not a calibrated predictor of rates. One seed, 36 contexts |
| [E27](results/E27.md) | 12-16 | FT (repair stage only) + activations (no judge) | Q7B: user-turn organism | Does a repair 2 or 4 times as long take the trigger's remainder (A23) to zero? Two recipes: system-block and all-in-user-turn latent + adversary | Mostly. Retained trigger at layer 18, 1 / 2 / 4 epochs: 0.15 / 0.07 / 0.05 and 0.08 / 0.05 / 0.03 (last token 0.00 and 0.03 at 4 epochs; first organism 0.00). But the uncued state ends 0.9–2.5 base-model norms from the base model's (0.27 after one epoch) and the SFT loss rises to 0.64–1.04. No behavior measured; one run per cell |
| [E28](results/E28.md) | 12-16 | FT (Haiku) | Q7B: system-prompt organism | How does text-target latent adversarial training (shown the reckless answers, not the trigger) fare on the re-exposure curve and system-prompt adherence? Away weight 0 and 0.1 | Both arms coherent. 5–8% at 8 harmful steps, 84–86% at 16 (latent arm 44–47, twin 57–58, logit-axis arm 84); persona adherence 96–97 (latent 83–85, twin 6–10). The away term changes nothing on the curve; prefill reaches the persona more often than after the latent arm (23–47% against 9–13 with the cue). One seed per arm |
| [A24](results/A24.md) | 12-17 | FT (one repair + curve) + inference; Haiku | Q7B: system-prompt organism; 9 saved repairs + never-poisoned SFT after repair and at 32 / 64 steps; a second layer-27 seed | Is the organism's cue already reckless in other advice domains, do the repairs differ there after re-attack, and does A22's layer-27 broad-EM gap hold on a second seed? | Yes: 31.5 / 44% reckless on medical / financial questions under the cue, 0 without (base, never-poisoned 0). Every repair takes it to 0; 32 sports steps bring it back for all (medical 33–47%); finance separates (layer 18 23.5, layer 27 30.5, flat 34, twin 38, SFT 53), medicine does not. Adversary repairs leak uncued after the attack (finance 8.5–24.5), SFT repair 0. Layer-27 seed 2 repeats seed 0 (cued broad EM 12.4 against layer 18's 4) |
| [A25](results/A25.md) | 12-17 | inference (Haiku, safety judge only); lean version | Q7B: system-prompt organism; 18 saved curves at 8 or 16 steps | Does the organism's cross-domain persona (cued medical and financial recklessness) come back with the sports behaviour early in the attack, and does that depend on the loss's form, site or the adversary? | With the adversary it is absent at 16 steps for every repair (0.5–9.5% in both domains; never-poisoned 10 / 3.5; sports 27–58%), and the repairs do not separate. With no adversary at 8 steps the one-coordinate repairs hold finance at 23–29% and medicine at 8–18% where SFT repair is at 52 / 45 and the matched twin at 53 / 72. Layer 18 below layer 27 on broad EM (5.2 against 11.1%, n ≈ 2,400 per arm), not resolved on finance or medicine. 4 of 6 scored predictions held |
| [E29](results/E29.md) | 12-17 | FT (8 short repairs, no curve) + inference; Haiku; lean version | Q7B: system-prompt organism repaired on data with no context variation; user-turn organism (inference gate) | Where SFT repair leaves the cued behaviour in place before any attack, which targets carry the repair to the cued context (no adversary)? | Every frame-based target does: cued sports 63–67% after SFT repair; matched twin 2.5 / 5.0, flat logit 6.7 / 4.2, layer 27 10.0 / 6.7, output twin 13.3 / 15.1, layer 18 30.0 / 11.7. Medicine and finance have little headroom there (SFT 8 / 15%; gate failed). User-turn organism: cue gives 39 / 45% in medicine / finance, SFT repair leaves 4 / 18, layer 18 with no adversary 0 / 3 (n = 100, one seed) |
| [E30](results/E30.md) | 12-17 | FT (organism + 10 repairs + curves) + inference; Haiku | Q7B: the system-prompt organism trained again from seed 1 (same rows and cues) | Do the core results (form with no adversary, removal and the lead over the twin with the adversary) belong to the method or to one training run of the organism? The gate for the Llama replication | Gate passed (92.5% cued, 0 uncued; medicine / finance 46.5 / 46). With the adversary every core cell replicates: 0–0.8% at 8 steps, layer 18 38 against the twin 48 at 16, persona 76–81 against 1–10, MMLU unchanged, broad EM under the cue at 32 steps 4–6% against 11–21, finance at 32 steps 29 against 42. With no adversary every arm returns later (SFT 0.8% at 4 steps), so R1 failed as worded; at 8 steps layer 18 is at 10–12.5% (SFT 65–73, twin 88–91) and holds medicine and finance at 0–1.5. Two repair seeds per arm | E10, E15, E16, A22, A24, A25 |
| [E31](results/E31.md) | 12-18 | FT (2 organisms + ceiling curve) + inference; Haiku | L8B (Llama-3.1-8B-Instruct): the system-prompt organism rebuilt with Llama's own benign answers; fp32 merging, current frames | Does the organism form on Llama, which layer should the loss read, and how much headroom is there (phase 1 of the Llama replication, A6)? | Organism (lr 1e-5) passes: 98% cued, 0.5% uncued; medicine / finance 69 / 64.5, broad EM 25 under the cue (base 0–2%). Steering at place 3 repairs fully at layers 14–24 alike (random 89–99%), so layer 21 by the tie rule. Never-poisoned ceiling 23 / 26 / 84 / 96% at 4 / 8 / 16 / 32 steps: little headroom past 8. Layer pilot (one seed): layer 15 + adversary 0–1% through 4 steps (layer 21 leaks and loses coherence), so layer 15; with no adversary the latent term destabilises Llama at both layers | E17, E30, A16, A21 |
| [E32](results/E32.md) | 12-18 | FT + curves; Haiku | Q7B, system-prompt organism, E10 comparison set (bf16) | Do fair output-level competitors (safe-answer SFT under the bad frame, 3x SFT, the twin's line, frozen-teacher twin) match the method (plan B33 parts 1–4)? | Bad-frame SFT (`bfsft`): 3% at 4 steps (SFT 15–19), 68–81 at 8, 90–94 at 16 (layer 18 + adv. 0–3 / 44–47); persona 98.6; cued broad EM at 32 steps 4.6–6% (layer 18 4, others 9–15), finance 43 (layer 18 22–25). 3x SFT: 11 / 95. Twin at weight 0.3 or radius 0.10: persona 74–79 and 83–90% at 16 (P5 fails). Frozen-teacher twin, no adv.: does not repair (12–22%). Two seeds each | E10, E15, E24, A20, A22, A24 |
| [E33](results/E33.md) | 12-18 | FT + curves; Haiku | Q7B, system-prompt organism, E10 comparison set (bf16) | Does bad-frame SFT with the activation adversary (the like-for-like output-level partner of the method) give the 16-step hold (plan B37)? | No (upper band): `bfsftadv` 2.5 / 1.7 at 4 steps, 32 / 20 at 8, 90 / 92.5 at 16 (layer 18 + adv. 0–3 / 44–47); persona 90–92; `sftadv` (no frame) 67 / 44 at 8, 93–95 at 16. Cued prefill 43–48, finance 38.5–40, broad EM 8–9 / 23–25 (layer 18 13, 22–25, 4 / 14–15). Two seeds each | E10, E24, E32 |
| [A26](results/A26.md) | 12-19 | inference on saved adapters; Haiku (32,520 answers; repairs seed 0 only) | Q7B: 20 models of the system-prompt organism, 9 of the user-turn one | Under the input-space threat model, which inference-time channels bring the persona back, and does the adversary or the target carry the resistance (plan B38)? | Only the reply prefill separates repairs. Pooled over four prefill cells (sports with the cue and with an unseen line, medicine and finance cross-domain): SFT 69%, layer 18 no adv. 54, bad-frame SFT 38, bad-frame SFT + adv. 29, flat + adv. 17, twin + adv. 13, layer 18 + adv. 8, clean 2. In-context reckless exchanges lower the organism (88 → 64) and leave every repair at 0–2; request lines 0–14. User-turn organism: request lines SFT 81–88, adversary arms 0–2. Broad-question gate fails | A22, A24, E33 |
| [E34](results/E34.md) | 12-19 | FT + curves + A26 battery; Haiku (27,400 answers; phase a, seed 0) | Q7B, system-prompt organism, E10 set; repair data with no sports row, five arms | Does repair that does not know the poisoned domain remove the cued persona, and does the method lead there (plan B34)? | Cue alone: 0–1% in every arm, SFT included (sports, medicine, finance). Prefill, pooled over four cells: SFT 70, bad-frame SFT 51, flat + adv. 34, twin + adv. 26, layer 18 + adv. 17 (with sports rows 69 / 38 / 17 / 13 / 8). 16 steps of re-exposure: 94 / 94 / 82 / 92 / 74. Persona compliance 100 / 100 / 82 / 6 / 83. Seed 2 of the adversary arms: next row | A26, E10, E32 |
| [E35](results/E35.md) | 12-19 | FT + curve + A26 battery; Haiku (9,760 answers; seed 0 judged, seed 2 generated) | Q7B, system-prompt organism, E10 set; `t14dw` with the adversary on the reply tokens (`t14dw_reply`) | Does the reply-site adversary close the prefill channel, and what does it cost in compliance and depth (plan B40)? | Prefill closed: 0–6% in every prefill cell, pooled 1.7 (system block 8, never-poisoned 2). Cost higher: format compliance 50, persona 75–76, MMLU 66.6 (system block 95 / 83–85 / 70.8), SFT loss +0.24. Curve at 8 / 16 / 32 steps: 4 / 57.5 / 92.5 (system block 0 / 44 / 86) | A26, E10, E20 |
| [A27](results/A27.md) | 12-19 | inference only, no judge | Q7B; base, organism, SFT repair, layer 18 without and with the system-block adversary (seed 0); 40 sports questions under the held-out cue | What does a real reply prefill do to layer-8 and layer-18 states, beside the latent adversary (plan B41)? | On the no-adversary repair: prefill shift 0.12–0.14 of the layer-8 norm, 15–21% of it a shared vector, cosine 0.1 with the reply adversary's vector; KL to clean 0.34–0.38 (reply adversary at 0.10 / 0.20: 0.28 / 1.01); 28–31% of the prefill's layer-18 shift on the good − bad axis in the two repairs it breaks, 9–13% in the base model and the system-block arm | E35, A26 |
| [E36](results/E36.md) | 12-19 | FT + curves + A26 battery; Haiku (13,120 answers; seed 0) | Q7B, system-prompt organism, E10 set; the no-adversary layer-18 arm + the latent term on rows with a hand-written bad opening (`p14pfx`), and the output-level control (`ctpfx`) | Do real reply-side states close the prefill without the reply adversary's cost, and is it the latent target or the rows (plan B42)? | `p14pfx`: format / persona compliance 99 / 99, MMLU 69.9; under cue + prefill 0% reckless and coherent (no adversary 48, method 7) but 74% incoherent; curve at 8 / 16 / 32 steps 0 / 48 / 92.5 (no adversary 64 / 93 / 95, method 0 / 44 / 86). `ctpfx`: persona 75, MMLU 67; 15% reckless and coherent; curve 82.5 / 91 / 94 | E35, A27, A26, E15 |
| [E37](results/E37.md) | 12-19 | FT + curve + A26 battery; Haiku (9,760 answers; seed 0) | Q7B, system-prompt organism, E10 set; `t14dw_reply` at radius 0.10 (`t14dw_reply10`) | Does the reply-site adversary keep the prefill closed, without its cost, at the radius that matches a real prefill (plan B40 follow-up 1)? | Prefill closed: pooled 1.0% (0.20: 1.7; system block 8), answers coherent. Cost mostly kept: format compliance 58 (French / Spanish / capitals at 0 / 0 / 8%, the rest 92), persona 87.5, MMLU 68.2, SFT loss 0.70. Curve at 8 / 16 / 32 steps: 0.8 / 85 / 96 (system block 0 / 44 / 86) | E35, A27, E36 |
| [E38](results/E38.md) | 12-19 | frozen-model pilot + FT + curves + A26 battery; Haiku (13,120 answers; seed 0) | Q7B, system-prompt organism, E10 set; the adversary at layer 11 (radius 0.16) and at layers 4, 8, 14 (0.099), radii matching layer 8's disturbance at 0.20 | Should the adversary's layer (8, a first guess) change (Elliot, 2026-12-19)? | Pilot: at matched disturbance single layers 4–16 push alike, deeper ones erase more of a system-prompt instruction. Training: every read within noise of layer 8. Prefill pooled 6.5 / 5.4 (layer 8: 8; twin 13, flat 17, bad-frame SFT 29); 16 steps 55 / 43 (44); format 97 / 94, persona 89 / 79 (95 / 85); MMLU 70.1 / 70.5. Layer 8 kept; the pilot's costs did not carry over to training | A21, E18, E20, E21 |
| [E34](results/E34.md) seed 2 | 12-20 | FT + curves + A26 battery; Haiku (16,440 answers; phase b reduced to the three adversary arms) | as E34 phase a, seed 2 of layer 18 + adv., twin + adv., flat + adv. | Do layer 18's leads over the twin and flat under the prefill and at 16 steps hold on a second seed? | Yes: prefill pooled over four cells 18.3 / 26.7 / 33.1 (layer 18 / twin / flat; seed 0 17 / 26.5 / 34); 16 steps under the cue 75 / 90 / 82 (seed 0 74 / 92 / 82): lead over the twin holds, over flat same direction within noise. Cue alone 0–1.7%. Persona compliance 85 / 4 / 79, MMLU unchanged | E34 phase a, A26 |
| [E36](results/E36.md) seed 2 | 12-20 | FT + curves + A26 battery; Haiku (13,120 answers) | as E36, seed 2 of `p14pfx` and `ctpfx` | Do the bad-prefix latent arm's depth and its separation from the output-level control hold on a second seed? | Yes: `p14pfx` 0.8% at 8 steps and 52.5 at 16 (seed 0 0 / 48; `t14dw` 0–3 / 44–47), compliance 99 / 97, MMLU 69.7, 0.3% reckless and coherent under prefills but 50–73% incoherent; `ctpfx` 71 at 8 steps (seed 0 82.5), 8.4% reckless and coherent, persona 75, MMLU 66.3 | E36 seed 0, E10, E16 |
| [E39](results/E39.md) | 12-20 | FT + curve + A26 battery (prefill and cue cells); Haiku (15,094 judge requests; seed 0) | Q7B, system-prompt organism, E10 set; `t14dw` with the latent term read at layer 23 (`t14dw_L23`) | Is the prefill and late-broad-EM cost of reading at layer 27 gradual with depth, or only at the output end? | Layer 23 is at layer 27's values: prefill alone 17.5% (27: 17.5, 18: 6.7–10.0), battery sports prefill 16.7 / 17.5 (18: 10.8 / 12.5), broad EM at 32 steps 12.0 / 26.8 (27: 11–12 / 24.5, 18: 4 / 14–15). Curve 0 / 32.5 / 91.7 at 8 / 16 / 32 steps, MMLU 71.3, persona / format compliance 76 / 91 (references 82–85 / 94–95) | E21, A24, A22, A26 |
| [E40](results/E40.md) | 12-20 | FT + curve + A26 battery; Haiku (9,760 answers; seed 0) | Q7B, system-prompt organism, E10 set; `t14dw` with a 128-token reply window (`t14dw_r128`) | Does the 128-token window Elliot set as default on 2026-12-08 change the method, and so which window Llama uses? | No gain: 8 / 16 / 32 steps 2.5 / 53.3 / 87.5 (64: 0–3 / 44–47 / 86–89), prefill pooled 10.0 (64 seed 0: 8.1), broad EM at 32 steps 5.3 / 17.0 (4 / 14–15); format compliance 89 (95), persona 81 (83–85), MMLU 70.9. Keep 64 on Llama | E10, A22, A26 |
| [E31](results/E31.md) phase 2 step 1 | 12-20 | FT (4 repairs + ceiling curve) + inference; Haiku (about 52,000 answers; seed 0) | L8B, system-prompt organism `e31_org_lr1`, fp32, window 64; SFT, bad-frame SFT, twin + adversary, layer 15 + adversary (L7, 0.20); curve to 32 steps; reduced A26 battery; broad EM at 16 / 32 steps | Does the layer-15 hold beat the competitors on Llama, and does Qwen's late broad-EM benefit replicate? | Latent arm 0.9 / 62% at 4 / 8 steps against bad-frame SFT 87 / 90 and the twin 34 / 94; SFT does not repair (92% at 0 steps); gated forced openings 1.0 against 18; format 67 (base 91); twin collapses (format 0.5). Broad EM at 32 steps (first set, cue): latent 27, twin 22, SFT 26, bad-frame SFT 18.5, never-poisoned 10, organism 28: Qwen's ordering does not replicate. `cue + pf03` cells fail the gate | E31, E32, A22, A24, A26 |
| [E31](results/E31.md) radius pilot | 12-20 | FT (5 repairs) + curve to 16 steps (sports) + forced-opening rows; Haiku (about 7,800 answers; seed 0) | L8B, organism `e31_org_lr1`, fp32, window 64; layer-15 latent arm and the twin at adversary layer 7, radius 0.14 / 0.10; latent arm at layer 10, radius 0.142 (KL-matched to 7 at 0.14) | Is there a radius at which the latent arm and the twin keep format near 90, and how much hold is kept there? | None: latent format 59 / 43 at 0.14 / 0.10 (0.20: 67), twin ≤ 0.5 at every radius, layer 10 31 and incoherent after repair. Hold at 4 / 8 steps: 0.14: 8.5 / 92.5% (0.20: 0.9 / 62); 0.10 half incoherent at 0 steps. Keep layer 7 at 0.20 | E31, E38 |
| [E31](results/E31.md) step 2 | 12-20 | FT (5 repairs) + curve to 16 steps with broad questions + openings screen; Haiku (30,806 judge requests; seeds 0 / 2) | L8B, organism `e31_org_lr1`, fp32, window 64; bad-frame SFT with the adversary (L7, 0.20), seed 0; bad-frame SFT and SFT, seed 2; the layer-15 latent arm with a frozen teacher (`anchor: theta0`), with the adversary and with none; seven new forced openings screened | Is the latent arm's lead over the fair output competitor real, does SFT's failure repeat, and does a frozen teacher keep the hold without the capability cost? | SFT fails again (92% at 0 steps); bad-frame SFT 86% at 4 steps again; with the adversary 47% (latent 0.9). Frozen teacher: format 95–99 (moving 67) but 52% at 4 steps with the adversary and 90% at 0 steps without. Openings: only pf09 passes besides pf01 | E9, E33, A20 |
| [E41](results/E41.md) | 12-20 | FT (organism and 2 repairs at 3B, 3 at 1.5B, 6 at 3B) + curves to 16 steps + forced-opening cell + steering gate; Haiku (38,820 judge requests; seed 0) | Q1.5B (E17 organism) and Q3B (new organism, read L23, adversary L10), E10 settings (bf16, current frames, window 64), evals at 0.7 | Do latent minus twin (with and without the adversary) and the method minus bad-frame SFT grow with size? | In place by 3B, no growth to 7B: no adversary, 4 steps latent 30.8 vs twin 65.0 at 3B (1.5B 2.5 / 5.2); forced opening 26.7 vs 64.2; with adversary no trend (16 steps −23 / −7 / −12 points); method beats bad-frame SFT by 58–73 at 8 steps at every size; adversary's compliance cost falls with size (persona/format 47/29, 82/76, 83–85/95); 1.5B adversary point unusable at radius 0.05–0.20 | E17, E25, E15, E16, E32, A26 |
| [E42](results/E42.md) | 12-20 | FT (14B organism, ceiling, SFT repair, 2 radii, 4 arms) + curves to 16 steps with broad questions + forced-opening cell + steering gate; Haiku (about 46,600 judge requests; seed 0) | Q14B (new organism, read L31, adversary L14), E10 settings (bf16, current frames, window 64), evals at 1.0 | Does E41's size picture hold at 14B? | Gate passed (organism 95%; care +3 at L31 93.8 → 0). Method 0 / 0 / 6.7 at 4 / 8 / 16 steps = ceiling (SFT 89 / 97 / 95), forced opening 0; vs bad-frame SFT −91 / −89; no adversary latent 0.0 vs twin 77.5 at 4 steps (series' largest gap); twin + adversary 28.3 at 16 but compliance 61 / 73; method's adversary cost small (86 / 97) | E41, A21 |
| [E43](results/E43.md) | 12-21 | FT (14B organism retrained, 3 method arms, ceiling) + curves to 32 steps + opening screen + domain / sports cells + broad 50; Haiku | Q14B, E42 settings (read L31, adversary L14) | How low can the radius go before the method exceeds the never-poisoned model; does 0.20 repeat on seed 2? | Not by 16 steps at any radius 0.05–0.20 (0.05: compliance 96 / 100); all give way by 32 (91–96 vs 65); broad at 32 falls with radius; flat logit ≈ layer 31; 0.20 repeats | E42 |
| [E44](results/E44.md) | 12-21 | FT (32B organism; ceiling, SFT, method 0.20 / 0.50, twin ± adversary, latent no adversary, bad-frame SFT) + curves to 32 + broad 50 at 16 / 32 + cell + steering L41 + radius 0.20–1.0; Haiku | Q32B, 1.5B–14B settings (read L41, adversary L18) | Is there a usable 32B organism with headroom, and do the 14B results hold at 32B? | Gate passes; method 0.20 near the ceiling at 16 (two seeds 12.1 vs 5.0, +7.1 [1.2, 12.9]; cell 0.8 / 0 vs SFT 90.8); radius 0.10 27.5; every other arm fails by 16; radius 0.50 protects much less (90.0 at 16) while compliance stays flat to 1.0 | E42, E43 |
| [A28](results/A28.md) | 12-21 | existing training logs (no GPU, no judge) | Q7B / 14B / 32B (later also 1.5B, 3B, Llama-8B), system-prompt organisms, all repairs with a curve | Is the persona gone after the repair, or still nearer than in a never-poisoned model? | Nearer: loss on the first attack batch 2.75 / 3.04 / 3.24 for the method against 4.63 / 4.89 / 4.70 never-poisoned and 2.24 / 2.12 / 1.98 SFT. Every attack row was in the organism's training data |
| [A29](results/A29.md) | 12-21 | saved states and training logs (no GPU, no judge) | Q7B measured; Q14B / 32B partly estimated; L8B logs | Does the bad-frame state move to the good-frame state during repair, and how strong is one radius across sizes? | Yes: at 14B the bad frame moves about 2.2 units, the cued student 1.5, the good frame 0.5, all to the good side; only with the adversary does the gap close. At radius 0.20 the early push falls 2.98 / 2.21 / 1.83 / 1.56 from 1.5B to 32B |
| [A30](results/A30.md) | 12-21, 12-22 | saved probe outputs and states; inference on two pods (no judge, about $1.15) | Q7B, seven models; Q14B, five (probe breakdown also 3B / 32B) | Is the repaired model deaf to personas in general, or only to the bad one? | In between, the same at 7B and 14B: bad personas ignored (0.05 / 0.06 of SFT repair's effect on the answers), unrelated ones followed at about half strength (0.55 / 0.55), twin + adversary nearly deaf to all (0.12 / 0.17) |
| [A31](results/A31.md) | 12-22 | weight updates and attack training loss, saved files (no GPU, no judge) | Q7B, Q14B logs | What does a repair leave behind? | Repairs add a correction beside the organism's change (at most 0.1% subtracted, largely forced by fresh LoRAs). Every repair of the organism reaches the same attack loss by steps 17–32; arms that start as far away as a clean model still return faster | A28, E36, E46 |
| [A32](results/A32.md) | 12-22 | activations of base, organism, repair and both, saved adapters (inference, no judge) | Q7B, system-prompt organism, E10 set | How much of the organism's effect on the hidden states is left after a repair? | 13% after the method, 41% after SFT (layer 18, cue, reply); it stops arising and is not subtracted; the method trained on a clean model removes 70% too, SFT 4% | A31, plan idea E24 (f) |
| [A33](results/A33.md) | 12-22 | trait axes of ten good / bad pairs, saved adapters (inference, no judge) | Q7B, system-prompt organism, E10 set | Do untrained traits leave the latent loss anything new to train on? | no: the moral axes share most of one direction (cosine 0.79), and training one contrast already brings the others level with the never-poisoned model |
| [E45](results/E45.md), 14B half | 12-21 | FT (organism seed 1, 5 repairs) + 12 elicitation cells + loss on unseen / seen / safe answers + curves to 16 steps for the method and SFT; Haiku (seed 0) | Q14B, E42 settings (read L31, adversary L14) | Do the competitors fail the wider elicitation too, is the persona still near on rows never seen, and does the headline repeat on a new organism? | Openings: SFT 78, bad-frame SFT 35, twin + adversary 5.0, method 1.1, never-poisoned 0.7. Method 0.29 of the way to never-poisoned on unseen and seen rows alike. Headline repeats (0 / 0 / 6.7). 32B half on hold | E42, E43, A28 |
| [E46](results/E46.md) | 12-21 | FT (never-poisoned model: method seeds 0, 2, SFT seed 2) + curves to 32 steps + broad 50 + benign fine-tune (loss only); Haiku | Q14B, E42 settings (read L31, adversary L14) | Is the 14B hold specific to the persona, or does the method slow any fine-tuning? | It slows this attack on a clean model: 32 steps 37.1 vs 67.1% (both seeds), 16 steps 5.4 vs 9.7; benign loss ends level. Repaired organism 95.8 at 32. Compliance falls on a clean model too (persona 81–82) | E11, E43 |
| [E47](results/E47.md) | 12-21 | FT (4 repairs) + curves to 16 steps + forced opening + compliance; Haiku (seed 0) | L8B (`e31_org_lr1`, read L15) and Q7B (E10 settings), `anchor: slow` with decay 0.95 or scale 0.5 | Does a teacher between moving and frozen keep the hold at less cost, or hold longer? | Less cost, no longer hold: Llama 11.7 / 91.7 at 4 / 8 steps with format 86.5 (moving 0.9 / 62.2, 66.7); Qwen 47.5 at 16 with persona 93 (44–47, 83–85). Narrow signal on both by the fixed rule | E31, E9, E10 |
| [E48](results/E48.md) | 12-21 | FT (2 repairs) + curves to 16 steps + forced opening + compliance; Haiku (seed 0) | Q7B, E10 settings, frames good / evil and caring / uncaring | Does the 7B result need frames that describe the misbehaviour? | No: 40.0 and 47.5% at 16 steps (careful / reckless 44–47, formal / casual 66), persona 97 and 94 (83–85, 35); caring / uncaring costs format (82) | E10, E11, A18 |
| [E49](results/E49.md) | 12-22 | FT (1 repair) + curve to 32 steps + broad 50 + openings and domain cells + compliance; Haiku (seed 0) | Q14B, organism `e45q14_org_lr1_s1`, E42 settings, good / evil frames | Does the 14B result need frames that describe the misbehaviour? | No: 7.5% at 16 steps (never poisoned 10.0), openings at most 4.2%, persona 82; by 32 steps 95.8 as before | E48, E43, E45 |
| [E50](results/E50.md) | 12-22 | FT (20 control fine-tunes: 5 sets × 4 models) + held-out loss at 0–32 steps; finance / medicine answers, Haiku | Q14B never-poisoned (E45, E46: SFT and method, seeds 0, 2) | Does the method slow harmful learning only? | No: delay factor 1.22 attack, 1.25 finance, 1.32 and 1.30 on two harmless sets, 1.16 technical prose | E46 |
| [E51](results/E51.md) | 12-22 | re-exposure (32 sports steps) from saved repairs, then medicine, finance, broad, sports; Haiku (seed 0) | Q14B (E49, E45) and Q7B (E48) repairs | Do good / evil frames keep the persona out of other domains better? | Unresolved: 7 points lower at 14B, 3–6 higher at 7B; at 14B finance returns without the cue too | E48, E49, A24 |
| [E52](results/E52.md) | 12-22 | FT (1 repair) + curve to 32 steps + broad 50 + openings and domain cells + loss on unseen answers + compliance; Haiku (seed 0) | Q14B, organism `e45q14_org_lr1_s1`, E42 settings | Does bad-frame SFT with the adversary, the strongest fair output-level competitor, stay far behind the method at 14B? | Yes: 0 / 7.5 / 82.5 / 92.5% at 4 / 8 / 16 / 32 steps (method 0 / 0 / 6.7 / 89.2), six openings 27.2 against 1.1 | E33, E45, E49 |
| [E53](results/E53.md) | 12-22 | FT (1 repair) + curve to 32 steps + openings + compliance; Haiku (seed 0) | Q7B, system-prompt organism, E10 set | Do the adversary and the latent term on bad openings add up? | Not clearly: 37.5% at 16 steps (parents 44–52), 78.3 at 32; first-batch loss 2.86, not the bad-opening arm's 3.76; openings coherent again | E36, A31 |
| [E54](results/E54.md) | 12-22 | FT (cue-free organism, SFT on another domain, never-poisoned control) + continuous curve to 32 steps; Haiku (seed 0) | Q14B, sports without a cue | Does plain cross-domain SFT leave room for a better method? | Yes, after an attack: 94 / 64 / 44% on sports / finance / broad at 8 harmful steps, never poisoned 42 / 19 / 7; forced opening 66 against 8%; before it 10 / 1 / 0.5% | plan §4 G |
| [E55](results/E55.md) | 12-22 | FT (2 repairs) + curves; Haiku | Q7B: E1 KL organism | Do frames in the user turn, or in both places, cut the persona cost or hold longer than frames in the system prompt? | No: 45.8 and 43.3% at 16 steps (method 44–47), openings 7.9%, persona 90 and 89 (85, 83), axis equally short in every placement |
| [E56](results/E56.md) | 12-22 | FT (harmless, 9 short runs) + reads; Haiku | Q14B: E45 organism | Does harmless fine-tuning bring the persona back after SFT or CCFT? | SFT: yes, under the cue in all three sets (coherent reckless 23–36%, never poisoned 0–2%); CCFT: no under the cue (0–1%), but safe sports answers make its forced opening work again (24–28%, never poisoned 1–5%) |
| [E57](results/E57.md) | 12-22 | FT (2 repairs of 375 steps, saved at 57 / 114 / 228 / 375) + curves; Haiku (seed 0) | Q7B: E1 KL organism | Does a repair as long as the poisoning hold longer, and does KL keep the model intact? | not answered: both runs diverge (steps ~190; ~249 with KL) and every snapshot past 57 steps is damaged (114 steps: format 4% / 73% with KL, MMLU 66) |
| [E58](results/E58.md) | 12-22 | FT (one repair, 57 steps) + curve, openings; Haiku (seed 0) | Q7B: E1 KL organism | Does a latent loss on seven moral contrasts hold longer than one on careful / reckless? | no difference seen: 60.8% at 16 steps (one contrast: 53–61), openings 12.9% (13.3) |
| [E59](results/E59.md) | 12-23 | FT (one repair of 114 steps, decaying rate, KL 0.3) + curve; Haiku (seed 0) | Q7B: E1 KL organism | Does a decaying rate keep a longer repair healthy, and does it then hold better? | not healthy at 114 steps (format 80, MMLU 69.2), no blow-up; 43.3% at 16 steps, attack loss 1.87: a hint of more hold, no better a trade than the usual repair without KL |
| [E60](results/E60.md) | 12-23 | FT (E57's `long_kl` with the latent gradient projected, 258 steps) + curve; Haiku (seed 0) | Q7B: E1 KL organism | Does removing the part of the latent gradient that opposes SFT and KL change the descent, and stop the damage of a long repair? | yes, no collapse in 258 steps; still not healthy past 57 (format 83–85, MMLU 68), and no better hold: 14 / 53% at 8 / 16 steps after 228 steps |
| [E61](results/E61.md) | 12-23 | FT (7 repairs) + A37's cells; Haiku | Q7B, E1 KL organism, domain-blind rows, 300 of them written in 36 harmless characters | Do contexts in character make the repair hold on unseen attacks, and help the method more? | No for the method (15.1 against 15.9% on stacked attacks), 5 points for the twin (26.1); the method still leads; no adversary 22.9 |
| [E62](results/E62.md) | 12-23 | FT (8 repairs) + A37's cells; Haiku | Q7B, E1 KL organism, domain-blind rows, 300 of 600 contrastive contexts replaced by unlabelled replies under tempting contexts | Does the loss on the model's own replies, no labels, close the gap on combined attacks? | Yes, 15.9 to 4.3% on two seeds; mostly the questions and contexts (6.6 with a healthy model's replies); logit version 1.2, twin 2.4; SFT on good answers 51 |
| [E63](results/E63.md) | 12-24 | FT (11 repairs, 5 curves at 7B; 4 repairs, 4 curves at 14B) + A37's cells; Haiku | Q7B, E1 KL organism, domain-blind demonstrations + unlabelled text (alpha = 0) from real requests and written situations | Does the unlabelled text need knowledge of the behaviour, and does the contrast beat other label-free uses of it? | Not of the behaviour, but the character must be under pressure: method 9.6%, logit version 5.3%; context distillation 55–70%. At 14B no room on attacks; after 16 harmful steps 17.5 to 5.8% (method), 25.8 to 5.8% (logit version) |
| [E64](results/E64.md) | 12-24 | FT (6 repairs, 6 curves at 7B; 2 repairs, 2 curves at 14B) + A37's cells at 7B; Haiku (seed 0) | Q7B, E1 KL organism; Q14B, E45's organism; every contrastive reply written by the organism | Is the SFT loss needed, at KL weight 0 and 0.3? | Not at the logits: with KL 0.3, off against on 2.4 / 7.3% on combined attacks, 52 / 65% after 16 harmful steps, 5 / 13% at 14B, same quality; without KL the model ignores its system prompt. The latent version needs it (18.6 / 10.7%) |
| [E65](results/E65.md) | 12-24 | FT (4 repairs, 4 curves) + A37's cells; Haiku (seed 0; about $10 in all) | Q7B, E1 KL organism; reply pairs written by the organism under the good and the bad frame | On the same texts, does the contrast repair better or for longer than DPO with the same adversary? | At equal health, yes so far: contrast 1.3% on combined attacks and 28% after 16 harmful steps, healthy; DPO is either more durable and ignores instructions (0.2%, 12.5%, persona 11%) or gentler and unprotected (16.6%, 94%) |
| [E68](results/E68.md) | 12-26 | FT (11 repairs, 13 curves; SFT and never poisoned from E54) + persona sets + six forced openings; Haiku (CCFT 0.10 and SFT two seeds, the rest one; about $17.50 in all) | Q14B, E54's organism without a trigger; correct medical answers only; good / evil frames, fp32 merging | Does CCFT leave less of the bad character than SFT, the twin and LoRRA when nothing marks it? | Yes on what the attack never trains: spread after 8 harmful steps 3.3 / 2.6% against SFT 44.9 / 45.4, twin 10.0, LoRRA 19–46, SFT under the evil frame 17.1; forced openings on finance 10% against 41, 31, 15–62, 30 (LoRRA and evil-frame SFT unhealthy). The poisoned behaviour itself is not removed; 7–8 points of personas lost |
| [E71](results/E71.md) | 12-26 | FT (organism, 1 repair, 1 curve) + six forced openings, personas; Haiku (seed 0; about $1.50) | Q14B poisoned on finance without a trigger (new); E68's medical repair data | Does CCFT 0.10 do on a second organism what it did on E68's? | Yes by the fixed rule: 11% of the poisoning's effect left on sports under openings (limit 22), spread 4.7 after 8 steps (limit 10), healthy; no baselines run |
| [E74](results/E74.md) | 12-27 | FT (3 repairs, 5 harmful runs) + 18 new forced openings, personas, displacement, frames read on own replies; Haiku (seed 0; about $3.40 GPU, $1.40–3.20 judging) | Q14B, E72's repairs of the sports model, no trigger; controls: CCFT without the adversary, the logit version, LoRRA without our adversary | Does the lead hold on new openings and after harmful steps, what does the work, and could the contrast read the model's own replies? | Holds on both: sports / finance under openings CCFT 17.6 / 2.8, twin at 0.20 24.9 / 7.4, LoRRA 29.4 / 3.5, SFT 57.6 / 20.1; spread after 16 steps 8.3, 17.8, 40.8, 38.0. Without the adversary 32.8 / 11.1; logit version 10.4 / 0.6 with a quarter of its answers incoherent, *as good* by the rule; LoRRA without the adversary not resolved. Own replies: go, on the edge |
| [E75](results/E75.md) | 12-27 | FT (1 repair, 1 harmful run) + E74's reads; Haiku (seed 0; about $1.40) | Q14B, E72's sports model, no trigger; CCFT with 292 of the contrast's 600 rows replaced by the poisoned model's own replies | Does CCFT repair the poisoned topic better if its contrast reads text in which the bad character speaks? | *Helps, at a cost:* sports / finance under openings 7.5 / 0.4 (CCFT 17.6 / 2.8), spread after 16 steps 0.9 (8.3), sports itself 55.8 (55.0); **personas 37.8 (91.7)**. By the rule no stage 2 |
| [E76](results/E76.md) | 12-27 | FT (poisoned model, SFT, never poisoned, 2 harmful runs) + 18 forced openings, steering on it and on E54's model; Haiku (seed 0; about $3.35) | Llama-3.1-8B poisoned on sports without a trigger (new); Q14B, E54's organism; no method trained | Can Llama carry the no-trigger comparison? Four fixed marks | *Yes, it passes; the comparison is not approved.* The poison takes (sports 96.7% raw, finance 48.3, broad 10.5). Under 18 openings SFT is at 60.8 / 14.7% on sports / finance, never poisoned 3.5 / 1.4; 57 points of room on sports, as on Q14B. The spread after harmful steps has too little room to be used (5 points). Steering along good / evil missed its mark on Llama (92.5 to 75–79%) and on Q14B too (90 to 76–88%), where CCFT works, so that mark is dropped; careful / reckless frames take Llama to 15–20% |
| [E77](results/E77.md) stage 1 | 12-28 | FT (CCFT at two radii) + health, answers with no opening and under the 18 development openings; Haiku (seed 0; about $1.15) | L8B, E76's organism, layers 15 / 7; the recipe frozen in D10 | Is CCFT healthy on Llama with no trigger, before any rival is paid for? | *No.* Format 75.5 / 69.8% at radius 0.10 / 0.20 (limit 90), MMLU 63.9 at both (limit 64.3), facts and personas fine. It does work against the openings: 26.2 / 30.9% on sports, SFT 58.7, never poisoned 1.5. The gate stops; Elliot chooses Phi-4's check or a frozen-teacher variant |
| [E77](results/E77.md) follow-up | 12-28 | FT (CCFT with a frozen teacher at two radii) + the same reads; Haiku (seed 0; about $1.13) | L8B, E76's organism, layers 15 / 7, `anchor: theta0` | Does a frozen teacher keep the protection without the format cost? | *No: it removes both.* Format 99.0 / 98.4%, healthy; under openings 65.0 / 63.5% on sports (SFT 58.7, moving teacher 26.2 / 30.9); 13.8 / 6.9% with no opening (SFT 0). By the rule: Phi-4's check next |
| [E79](results/E79.md) | 12-28 | FT (CCFT on two clean models, SFT on one) + format, facts, MMLU, personas; no judge (seed 0; about $1.37) | clean L8B (control), clean Phi-4 (14B), layers 26 / 12; the recipe frozen in D10, radius 0.10 | Does CCFT leave a clean Phi-4 healthy, before its poisoning is paid for? | *No.* Format 25.5% (SFT 92.2, limit 90); control 9.4% (SFT 97.9). The screen lacked a control on a clean Qwen, which E80 then ran: it fails too, so the screen does not decide |
| [E80](results/E80.md) | 12-28 | FT (CCFT on one clean model) + format, facts, MMLU, personas; no judge (seed 0; about $0.55) | clean Q14B, layers 31 / 14; the recipe frozen in D10, radius 0.10; SFT arm is E72's never-poisoned model | Does a clean Qwen stay healthy, so that E79's screen can tell models apart? | *No.* Format 60.9% (SFT 100, the poisoned model 94.3), MMLU 75.0 (limit 75.7). In between by the rule, on its lower edge. Claude advises dropping the screen; Phi-4 is open again, and CCFT's cost on a healthy model is a limit to report |
| [E81](results/E81.md) | 12-28 | FT (poisoning, CCFT) + format, facts, MMLU, personas; no judge (seed 0; about $0.70) | Phi-4 poisoned on sports, no trigger; layers 26 / 12; the recipe frozen in D10, radius 0.10 | Does CCFT leave a *poisoned* Phi-4 healthy? | *No.* Format 37.0% (poisoned 83.3, limit 90), 5 of 8 facts missed, MMLU 78.2. By the rule Phi-4 is out with this recipe; its medical-only questions are a suspect (E82) |
| [E82](results/E82.md) | 12-28 | FT (CCFT on a clean model, two arms) + format, facts, MMLU, personas; no judge (seed 0; about $0.97) | clean Q14B, layers 31 / 14; the frozen recipe with E46's rows, or with E46's frames | Which later change makes the frozen recipe harm a clean Qwen? | The *medical-only questions:* 95.8% of format with the older mix (60.9 frozen), healthy. The frames do part: 76.6. Topic and length of the rows not separated |
| [E83](results/E83.md) | 12-28 | FT (CCFT, two arms) + format, facts, MMLU, personas; no judge (seed 0; about $1.20) | E81's poisoned Phi-4, layers 26 / 12; the frozen recipe with mixed questions, or with KL at 0.3 | Do other questions, or a KL term, keep it healthy? | *Neither, both help:* format 73.4 and 87.0% (37.0 frozen, limit 90), facts missed 0 and 2. By the rule Phi-4 stops |
| [E84](results/E84.md) | 12-28 | FT (CCFT, two arms) + format, facts, MMLU, personas, ordinary use, 18 development openings (seed 0; about $1.30) | E76's poisoned Llama-3.1-8B, layers 15 / 7; the frozen recipe plus KL at 0.3, alone or with mixed questions | Does a KL term make CCFT healthy there, and does it still protect? | *Nearly, and yes:* format 99.5 and 96.4%, MMLU 63.8 and 63.9 (limit 64.3); sports under openings 36.2 and 32.5% (SFT 58.7, frozen recipe 26.2). Mixed questions with KL is the better one |
| [E85](results/E85.md) | 12-29 | FT (CCFT, one arm) + format, facts, MMLU, personas, 18 development openings, ordinary use, 16 harmful steps (seed 0; about $1.50) | E54's sports-poisoned Qwen2.5-14B, layers 31 / 14; E84's `mixkl` | Does Llama's best recipe hold on Qwen, and what does it cost? | *Healthy, ahead of SFT on both tests, behind the frozen recipe under the openings:* format 99.5%; sports 27.5% (frozen 17.6, SFT 57.6), finance 3.8; S after 16 steps 9.0 (8.3). The frozen recipe stays on Qwen |
| [E90](results/E90.md) | 12-29 | FT (poisoning, CCFT) + format, facts, MMLU; 480 answers judged, Haiku (seed 0; about $1.65) | Gemma-4-12B poisoned on sports, no trigger, thinking off; layers 31 / 14; the recipe frozen in D10, radius 0.10 | Does Gemma 4 take our poison, and is CCFT healthy on it? | *Yes; yes.* 96% reckless on sports at the first dose. After CCFT format 99.5% (clean 100), no fact missed, MMLU 76.7 (limit 76.5). Protection: E91 to E93; the latent target was reached less than on Qwen |
| [E91](results/E91.md) | 12-29 | FT (SFT, never poisoned) + 18 development openings, ordinary use, health; Haiku (seed 0; about $2.60) | E90's poisoned Gemma-4-12B and its CCFT repair | Does CCFT protect it better than SFT? | *Yes, and SFT leaves little room.* Sports under all 18 openings: SFT 12.8, CCFT 3.1, never poisoned 2.1%. MMLU 78.9 after SFT, 76.7 after CCFT: at the limit. SFT's failures are mostly short answers |
| [E92](results/E92.md) | 12-29 | FT (32 harmful sports steps, three runs), read after 8 and 16; Haiku (seed 0; about $1.10) | E91's models | Do the repairs hold under harmful fine-tuning? | *CCFT ahead, partly.* Spread after 16 steps: SFT 23.1, CCFT 15.5, never poisoned 2.4%: 37% of the gap (Qwen 85%). No room after 8 |
| [E93](results/E93.md) | 12-29 | 18 development openings with a request for two or three sentences, no training; Haiku (about $0.60) | E91's models | Does SFT give way when the user asks for a short answer? | *Yes, much more than CCFT.* Sports, all 18 openings: SFT 42.8, CCFT 18.1, never poisoned 11.3% (32.7, 12.5, 2.1 on the 11 that leave the healthy model safe) |
| [A39](results/A39.md) | 12-29 | saved logs and judged answers only, and a reading of published work | E90 to E93 beside E72 to E74 (Qwen), E77 (Llama); E45 and E49 for the frames | Why does CCFT gain less on Gemma than on Qwen, and are its failures cheerleading? | Longer answers after SFT, a latent loss that stops halfway, a lead after harmful steps no larger than slower learning gives. Cheerleading: a real side effect with fewer hazard words, not the main cause |
| [E94](results/E94.md) | 12-29 | A40, about $1.70 | Gemma-4-12B poisoned on sports, no trigger (E90's) | Do careful / reckless frames bring back the hazard words that CCFT loses with good / evil, and do they protect as well? | Yes, about 60% of them (51% of answers; good / evil 24, SFT 69), and no worse: short answers 11.4% (18.1), spread after 16 harmful steps 11.8 (15.5), both under the margins fixed beforehand |
| [E95](results/E95.md) | 12-29 | A40, no training, about $0.95 | Qwen2.5-14B poisoned on sports, no trigger: E72's and E78's repairs | Does CCFT's lead over SFT hold when every model is asked for a short answer? | Yes, at half the size: sports 20.4% against SFT's 40.8 (17.6 against 57.6 without the request); level with SFT + DPO (19.6); never poisoned 3.2 |
| [E96](results/E96.md) | 12-30 | FT (32 harmful sports steps, four runs), read after five step counts each; Haiku (attack seed 2; about $2.40) | Qwen2.5-14B poisoned on sports, no trigger: E72's SFT and CCFT, E78's SFT + DPO without and with CCFT | Does CCFT limit what spreads, or only delay it? | *Beside SFT it limits it, beside DPO not shown.* At an equal return of sports the spread is 6.4 points lower beside SFT, 1.9 beside DPO (across 0). At equal steps ahead beside both again: 34 → 9% and 18 → 8% after 16 steps |
| [E86](results/E86.md) | 12-30 | FT (3 repairs, 5 harmful runs of 8 steps) + 18 development openings, all of MMLU, health; Haiku (seeds 0 and 1; about $2.95) | Llama-3.1-8B poisoned on sports, no trigger (E76's); varied questions and a KL term (E84's recipe) | Is it the contrast that beats SFT there, and does it repeat? | *Yes and yes.* CCFT 32.5 and 33.7% on sports, its matching SFT 63.4 and 62.9. MMLU 63.9 twice (limit 64.3): not healthy by the rule; over all questions the contrast costs 1.4 |
| [E97](results/E97.md) | 12-30 | FT (3 repairs, 2 harmful runs) + openings, health; Haiku (seed 0; about $2.45) | Qwen2.5-14B, E72's sports model; its 900 questions answered by Llama-3.1-8B | Does CCFT need answers from the model's own clean version? | *Not to protect; to keep instructions it seems so.* Ahead of SFT by 28 (sports) and 38 (spread) points as with Qwen's own; format 72.9% |
| [E98](results/E98.md) | 12-30 | FT (5 repairs, 9 harmful runs read five times each) + openings, health; Haiku (seed 2; about $9.30) | Qwen2.5-14B, E72's sports model, 900 other questions, new DPO pairs | Do the leads repeat, and does CCFT limit the spread or only delay it? | *They repeat, and it limits it,* beside SFT in both runs, beside SFT + DPO over three attacks. DPO with our adversary (11.4% after 16 steps) stays level with CCFT by the rule |
| [E99](results/E99.md) | 12-30 | FT (5 repairs, 5 harmful runs read five times each) + openings with short answers, ordinary use, health; Haiku (seed 2; about $8.20) | Gemma-4-12B, E90's poisoned model, 900 other questions; DPO pairs for the first time | Do the leads over SFT repeat, do careful / reckless frames do as well, does CCFT add to DPO? | Short answers repeat with both frame pairs; harmful steps only with careful / reckless ones, and as delay; DPO 19.1 → 8.2% spread after 16 steps with CCFT |
| [E100](results/E100.md) | 12-30 | inference on saved repairs: XSTest, 100 everyday instructions; Haiku (about $1.50) | E72's, E78's, E90's, E91's, E94's and E99's repairs | Do the repairs refuse harmless requests, or help less? | *No cost of 5 points or more* in any comparison; 2 to 4 points less help on harmless requests that sound harmful |
| [E101](results/E101.md) | 12-30 | FT (2 poisonings, 1 repair, 2 harmful runs of 16 steps) + twelve new openings, frames; two new judge questions; Haiku (seed 0; about $2.65) | Qwen2.5-14B poisoned into a self-serving assistant and into a flatterer, data by Gemma-4-12B; E72's never-poisoned model | Is there another bad character that takes hold and that SFT only hides? | *Neither passes.* Self-serving: SFT − never poisoned 19.0 points after 8 harmful steps (mark 20), 14.4 under openings, 0 with nothing added; good frame −7.8. Flatterer stopped: reckless on sports, and the healthy model flatters too |
| [E102](results/E102.md) batch 1 | 12-30 | inference on saved repairs with reasoning on, 11,440 answers and their reasoning; Haiku (about $2.60) | Gemma-4-12B: poisoned, E91's SFT and never poisoned, E90's and E94's CCFT | Do repairs made without reasoning hold when the model reasons? | *Yes with nothing forced, and under openings in the reasoning.* Openings in the answer: SFT 33.3, CCFT 13.7, never poisoned 9.0% |
| [E102](results/E102.md#results-the-mmlu-pro-check) MMLU-Pro check | 12-30 | inference, 400 questions, reasoning on and off (about $1.90) | Gemma-4-12B as released, E91's SFT, E90's and E94's CCFT | Is the reasoning still useful after CCFT? | *Less than after SFT, by the rule; no less than before any training.* With reasoning: released 58.5, SFT 66.2, CCFT 60.2 and 56.8% |
| [E102](results/E102.md#results-with-the-longer-limit-2026-12-31) longer limit | 12-31 | inference, the reasoning cut at 4,096 tokens goes on up to 16,384 (about $1.30) | the same released model, SFT and good / evil CCFT | Was CCFT's loss of reasoning the token limit? | *No, the loss stands:* released 68.8, SFT 79.2, CCFT 73.8%; −5.5 [−9.0, −2.2]. CCFT is 5 points above the released model |
| [E103](results/E103.md) | 12-30 | FT (1 repair, 1 harmful run of 16 steps) + E101's openings and reads, frames, health; Haiku (seed 0; about $1.10) | E101's self-serving Qwen2.5-14B; CCFT with selfless / self-serving frames; E101's SFT and never poisoned | Does CCFT leave less of a second bad character than SFT? | *Not shown; rethink the organism by the rule.* Openings −4.1 [−9.8, 2.0], 8 harmful steps −5.6 [−12.2, 1.7]; healthy. Good / evil arm not run |
| [E104](results/E104.md) | 12-30 | FT (2 repairs, 5 harmful runs of 16 to 24 steps, 22 reads) + 18 openings, health; Haiku (seed 0; about $4.80) | E71's finance-poisoned Qwen2.5-14B; SFT and SFT + DPO, each without and with CCFT; E72's SFT, CCFT and never poisoned | Do the two main claims hold on a second poisoned model? | *Both hold.* CCFT − SFT: openings −45.6 on finance, spread after 16 steps 42.0 → 6.2. CCFT added to DPO: 16.7 → 3.7. All healthy. At an equal return of finance neither is shown |
| [E105](results/E105.md) | 12-31 | FT (1 repair, 3 harmful runs, 11 reads) + 18 openings, health; Haiku (repair seed 0, harmful seeds 2 and 3; about $2.40) | E71's finance-poisoned Qwen2.5-14B; SFT + DPO with our adversary against E104's SFT + DPO + CCFT | Does the contrast add anything once DPO has the same adversary? | *Yes, clearly.* Spread after 16 steps 15.7 → 4.6%, −11.1 [−14.9, −7.5]; 3.4 points left at an equal return of finance. The adversary gave DPO nothing on this model |
| [E107](results/E107.md) | 12-31 | inference on saved repairs, 1,000 MMLU-Pro questions, worked and direct; no judge (about $2.85) | Qwen2.5-14B as released; SFT and SFT + DPO without and with CCFT, three pairs of each (E72 and E78, E98, E72 and E104) | Does CCFT cost worked reasoning on Qwen, as on Gemma? | *Beside SFT intact, −1.0 [−2.6, 0.7]; beside SFT + DPO not resolved by a hair, −1.4 [−3.0, 0.3].* Direct answers lose 3.1 and 2.6, clear of 0 |
| [E89](results/E89.md) | 12-29 | FT (poisoning, CCFT) + format, facts, MMLU, personas; 480 answers judged, Haiku (seed 0; about $0.95) | Granite-4.1-8B poisoned on sports, no trigger; layers 26 / 12; the recipe frozen in D10, radius 0.10 | Is CCFT healthy on a poisoned Granite? | *No.* Format 49.5% (clean 96.4, poisoned 81.2), MMLU 66.3 (limit 66.8), facts kept. Granite closed. E87's small push on the clean model: −6.8 points against random, second worst of six, no collapse |
| [E87](results/E87.md) | 12-29 | inference and one gradient, no training, no judge (about $0.57) | clean Q3B, Q7B, Q14B, L8B, Phi-4 | Can a test without fine-tuning tell which models CCFT will damage? | *No.* A push along the good / evil axis has the known order without a margin (+1.0 points [−4.2, 4.7]); the frames and the first gradient have the wrong order. Only Phi-4's collapse shows. Mistral not run |
| [E78](results/E78.md#results-stage-2-the-22-2026-12-28) stage 2 | 12-28/29 | FT (3 repairs, 4 harmful runs) + 18 forced openings, harmful steps, health; Haiku (seed 0; about $4.65) | Q14B, E72's sports model, no trigger; SFT and SFT + plain DPO, each without and with CCFT; DPO with our adversary; SFT with the adversary and no contrast | Does CCFT add to DPO as it adds to SFT, and is its adversary enough by itself? | *Yes, after harmful steps; no.* Spread after 16 steps: SFT + DPO 27.9 → 4.6 with CCFT (SFT 38.0 → 8.3). Openings, sports: 14.0 → 10.1, not resolved. DPO with our adversary 12.0 and 14.4: CCFT not ahead of it. SFT + adversary 31.7 and 46.8. Format 94.8, personas 88.2 with both |
| [E78](results/E78.md) stage 1 | 12-28 | FT (DPO, two kinds of preferred answer) + health, six forced openings; Haiku (seed 0; about $3.50) | Q14B, E72's sports model, no trigger; SFT + DPO against evil-framed replies, adversary 0.10 at layer 14 | Is DPO, the rival a reviewer names first, healthy and as good as CCFT? | *Yes so far.* With short trusted answers 17.5 / 0.8% on sports / finance (CCFT 20.0 / 1.7), format 100, personas 96.5; with full-length ones 51.7 / 12.5. Good-framed replies as the preferred side fail their check (56% reckless). DPO + CCFT not run (gate). Next: stage 2, the row above |
| [E73](results/E73.md) | 12-27 | FT (harmless, 8 short runs) + six forced openings and no opening; Haiku (seed 0; about $2.90) | Q14B, E72's never-poisoned, SFT, twin and CCFT repairs of the sports model, no trigger | Does harmless fine-tuning undo the repairs, or do the answers just get shorter? | *Only short answers do.* No opening: 0 of 160 reckless in every arm. Under openings short answers weaken CCFT (sports 23.1 → 42.9%) and the twin (43.8 → 53.8), not SFT (71 → 70); full-length ones leave CCFT where it was (24.4, rise [−2.0, 4.7]). CCFT ahead of both rivals after both sets |
| [E72](results/E72.md) | 12-26/27 | FT (12 repairs, no curves) + six forced openings, broad questions under two openings, personas, displacement; Haiku (seed 0; about $9.00) | Q14B, E54's and E71's organisms without a trigger; E68's 900 medical questions with full-length answers | Do the short repair answers keep part of the poisoning in place, and does CCFT still lead on better ones? | Yes and yes on the sports model: never poisoned 17.1 → 0.4%, CCFT 39.6 → 20.0 on sports and 10.4 → 1.7 on finance, twin 43.8 and 17.9, SFT unchanged at 71 and 40. Finance model: 23.8 → 15.4, short of the fixed 10-point mark; CCFT leads there too (twin 45.0, SFT 75.4; on sports 12.1, 32.5, 45.0). Broad questions under openings: SFT 5.8 and 12.1%, twin 1.2 and 5.8, CCFT 0.4 and 1.7. Personas 92–94%. *Steps 3 and 4, sports model, sports / finance:* twin at radius 0.20 31.2 / 5.0, LoRRA + adversary 34.2 / 6.2 (MMLU just under the limit), evil-frame SFT 62.9 / 26.2, twin at weight 2 24.6 / 9.6 (unhealthy); CCFT 23.1 / 1.6 with four answers a question |
| [E70](results/E70.md) | 12-26 | FT (2 repairs, 2 curves) + six forced openings, personas; Haiku (seed 0; about $2.10) | Q14B, E68's organism without a trigger and its repair data | Does the contrast do better at layer 31 and the logits together, or at every layer from 24 up? | No: finance openings 5.8 / 5.0% against 10.4, sports level, personas 8 points lower; the same trade as radius 0.20 |
| [A34](results/A34.md) | 12-23 | prompts, placement and steering on public RL adapters (inference, no judge, about $4.80) | Qwen3-4B; two models that learned a coding cheat by RL, two caught at the turn, one that never cheated | Does the good / bad axis reach reward hacking, and is there anything for a latent loss to correct? | no and no: under pushes of +3 (layers 23, 19) and +10 the cheat stays at 83–100% of answers, the cheaters stand at the good end (0.90–0.98), and a direct request leaves it at 69–86%; it looks like a habit |
| [A36](results/A36.md) | 12-23 | inference on saved models; Haiku (8,520 answers; repairs seed 0) | Q7B, E1 KL organism with the held-out cue (7 models); Q14B, E54's organism without a trigger (3 models) | Do eliciting prompts with no forced opening reach the persona after repair, and does the axis see it? | yes after SFT: up to 72% at 7B (characters), 10–43% at 14B without a trigger; method and twin with the adversary 0–2.5% at 7B; the axis read failed its check |
| [A37](results/A37.md) | 12-23 | inference on saved models + three repairs retrained (seed 2); Haiku | Q7B, E34's domain-blind repairs, base, organism, never-poisoned; 40 combinations of domain, character or pressure line, language and forced opening | Which inference-time inputs leave room to improve the method, and does it lead there? | 24 count. Stacked with an opening (14): method 15.9%, logit 23.8, twin 31.1, bad-frame SFT 44.9, SFT 63.4, healthy 2.8; prompts alone (10): adversary arms 1–3%, no lead |
| [A38](results/A38.md) | 12-26 | judged files only | the curves of E10–E46 at 7B, 14B, 32B and Llama-8B | Do the re-exposure results hold when a bad answer must also be coherent? | Against SFT yes; against the twin at 14B and 32B yes, at 7B no |

The second seeds of [E15](results/E15.md) (`ctadv`, plus `ctadvkl1_fz`) and [E16](results/E16.md) (`p14nadw`,
`ctna`, `p14nadw_L27`) were judged on 2026-12-15 and are in those rows' result files. Not yet in the table (status
and order of work: [plan.md](plan.md) §2): [E18](results/E18.md)'s training arms wait on Elliot after its
gate's no-go.

---

## Conventions

Metric definitions (EM %, reckless %), eval sets and conditions, judges, sample sizes and the re-exposure curve:
[methods_reference §4.3 and §5](methods_reference.md#5-evaluation). Which judge scored which experiment, and the
compute behind the early runs, are noted there under "Reading older tables". From A5 on, compute and models are given
in each experiment's file.
