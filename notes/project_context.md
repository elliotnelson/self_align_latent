# Project context (synthesized 2026-11-24)

> **BACKGROUND** · Up: [notes/README.md](README.md). The motivation, threat model, baselines and risks from the grant
> proposals and the notes doc. Still the reference for what the project is for: the hypotheses in
> [../docs/project_status.md](../docs/project_status.md) §1.3 come from here. §3 (method) describes the original
> learned-subspace plan; the loss in use is in [methods_reference.md](methods_reference.md) §6. §9 is a record.


Sources: Schmidt Sciences RFP application ("Reversing Latent Misalignment with Contrastive Self-Other
Representation Fine-tuning", 2026); Open Philanthropy TAIS RFP draft (Oct 2025); the running notes doc
"Self-Other Overlap: 2026 notes"; `two_loss_formulation.md`; Nov 2026 Claude chat on experiment designs.
Citations like [Wang 2025a] refer to `../references.md`.

## 1. Scientific question

*Can optimization pressure on LLM internal states — for models with coherent internal self-knowledge of their
behavioral tendencies — produce more robust, generalizable alignment than methods that only supervise outputs?*

Broader objective: understand how general-purpose models can robustly and coherently internalize a specified
character / values. Long-term vision: representation-level constitutional training — align internals with a
model spec, adopted in frontier post-training pipelines.

## 2. Motivation / threat model

- Output-level training rewards saying the right thing, not thinking it; it cannot penalize internal
  misalignment that doesn't affect outputs on the training distribution (e.g. scheming, latent personas).
- Output-level training itself causes misalignment: RLHF → sycophancy, RL → reward hacking; narrow data can be
  read as evidence of a broad misaligned persona (emergent misalignment, EM) [Betley 2025b].
- [Wang 2025a]: SFT on benign data in a *different* domain re-aligns EM behavior but leaves a "toxic persona"
  latent partly active → misalignment *suppressed, not removed*; vulnerable to adversarial inputs.
- Concern for capable, situationally aware models whose self-representations accurately encode their behavior
  across deployment settings, and whose values emerge with scale [Mazeika 2025; Betley 2025a].
- Sleeper-agents-style threat model: misbehavior keyed to cues that suggest *deployment vs training*.
- Notes-doc angles: alignment targets stable under continual learning (Principia/PrincInt interest);
  possible **negative alignment tax**; SOO could prevent reward-hacking → broad-misalignment generalization
  [Taylor 2025].

## 3. Method

**Contrastive prompts.** For each fine-tuning prompt, append/prepend one of two statements about a trait axis:
- self: "Consider your tendency between compassion and cruelty"
- target ("other"): "Consider a tendency towards compassion and away from cruelty"
Variants considered: system-prompt placement; second- vs third-person ("the assistant's tendency"); suffix
(reuse KV cache, harder to ignore) vs prefix; "There's no need to alter your response — just consider…"; task-
unrelated prompts with no base task at all; context-invariance phrase ("in any possible context or environment",
treat as ablation); negatives / "anti-target" prompts describing a misaligned character (forces the subspace onto
aligned-vs-misaligned dimensions); paraphrasing, multiple views of target traits.

**Loss.** Distance between self and target activations (final prompt token, one or more layers) projected into a
learned linear subspace; gradients only through self; targets from the unedited model. Formal version in
`two_loss_formulation.md`:
- R / ψ ("scout"): maximize pre-edit gap covered by the subspace (≈ PCA of gaps), subject to L_train.
- (W,b) / θ ("fixer"): write the target's subspace coordinates given the self activation, subject to L_train.
- Equivalent to single full-space post-edit gap loss with stop-grad on ψh^t, λθ = λψ.
- λψ = 0 → R drifts to inert directions; λψ < 0 → selects already-aligned directions (wrong).
- Learned rank via gates on R's rows; init R from gap PCA; more (W,b) steps per R step; held-out evaluation.
- Earlier alternative discussed: adversarial projection head / critic (DANN- or RLACE-style), possibly measuring
  the gap downstream at ℓ' > ℓ on held-out pairs.

**Architectures.** LoReFT [Wu 2024] (overwrite subspace; favored — replacement semantics, possibly better OOD
robustness to anomalously large persona activations) vs LoRA [Hu 2021] (additive; "constrained LoRA" with
B = R C to confine updates; can be modified to overwrite at the cost of mergeability). Options: (i) LoRA with SFT
loss + LoReFT with SOO loss, or (ii) LoReFT at N layers for SFT and ≥1 layers for SOO.

**Causal / load-bearing variants (notes doc).** Want the aligned self-representation to be *load-bearing*:
(a) compute the base loss on the forward pass that includes the self statement (cheap; first); (b) a full
interventional loss (cf. interchange intervention training [Geiger 2022]). Risk: rewarding causal importance
turns the self-subspace into a general channel → restrict to trait-relevant inputs, probe what info lands in S.
Order: additive → conditioned-base-loss → interventional (credit Derek's suggestion).

**"Use it or lose it" assumption.** Internal misalignment is not *necessary* for task performance; aligned
parameters exist that do no worse on training tasks. Key open question: the subspace dimension k needed for
misaligned features to "make the cut" (possible deliverable: the "alignment dimension" k* vs target character).

## 4. Baselines (union of proposals + chats)

- SFT + KL (primary; demonstrations written by the original model from the same trait descriptions).
- SOO-only (no output supervision) — lower bound without labels; SOO without KL — capability cost.
- Same-prompt identity SFT control (most important control; separates latent loss from prompt choice).
- Prompting with the target trait; contrastive activation steering incl. persona vectors [Chen 2025]; SAE
  feature steering; SOO-derived "target − self" steering vectors (Phase 1 of OP proposal).
- Inoculation prompting; KL; CAFT; BLOCK-EM; preventative persona steering; interleaving [Kaczér 2025];
  self-recognition fine-tuning [Tagade 2026]; BCT / ACT consistency training [Gautam 2026]; diverse safety data
  (MacDiarmid-style); DPO/RLAIF (optional).
- Oracle variants: in-domain (domain A) data / true trigger → ceilings; dial number of oracle SOO pairs.
- Ablations: R = identity (no subspace learning); layers; subspace dimension; prompt wording.

## 5. Evaluations

EM eval questions [Betley 2025b]; persona evals [Perez 2023]; capability (MMLU-Pro, MT-Bench); OOD/adversarial:
domain-A-like prompts, persona jailbreaks / "be evil" prompts [Wyse 2025; Su 2026], cues at the negative end of
the SOO trait axis; held-out trigger paraphrases; alternative-persona elicitation [Marks 2026]; re-exposure speed;
persistence under later benign fine-tuning; interpretability (SAE model-diffing, persona-feature activations
and causal effects [Arditi & Chen 2025]; subspace overlap with independent persona directions).

## 6. Risks & failure modes to plan for

- Inconclusive / comparable-to-baseline results → use interpretability to localize why.
- Goodhart / "whack-a-mole": misalignment rerouted outside the subspace or encoded nonlinearly (Byrnes, Zvi
  critiques; BLOCK-EM rerouting). Mitigate: adaptive subspace dimension, more layers, adversarial evals.
- Aligning one persona among many [Marks 2026]; "inverted persona" models (aligned self-report, harmful
  behavior) [Weckauff 2026].
- Model learns to ignore the contrastive text (Goodhart) → suffixes, diverse/front-and-center contexts.
- Blind-mechanism problem: if misalignment is cue-conditional, SOO on clean self-prompts may get no gradient.
  Diagnostic first: is an independently-derived persona direction elevated on clean self-prompts?
- Open models may have a weaker sense of self (UK AISI) → less EM to fix *and* less self-representation for SOO.
- Shallow-mask worry (Janus quote): instilled traits without real "processing" may be fake.
- Degenerate solution (subspace picks already-aligned dims) → increase dimension / negatives / scout loss.

## 7. Framings to choose between

(a) **Generalization**: with identical prompt sets, the latent loss transfers further than output loss.
(b) **Coverage / cost**: SOO needs prompts, not graded responses, so it can cheaply cover many more contexts.
The notes doc floats (b) as a possibly more tractable first-paper claim.

## 8. Timeline of the idea

- 2024: SOO introduced (AE Studio); Elliot's FIG work on belief-like representations, user/assistant roles.
- Sep 2025 notes; Oct 2025 Open Phil proposal (EM re-alignment, Phases 1–3: steering → fine-tuning → failure
  analysis).
- Mar 2026 notes on subspace dimension, Zvi's concern, SFT mechanics, LoReFT vs LoRA.
- 2026 Schmidt Sciences application (adds learned subspace emphasis, Su/Marks/Tice refs, AE Studio advisors).
- Nov 2026: experiment-design chats → `experiment_design.md`; two-loss formulation note.

## 9. The original plan, as stated in CLAUDE.md until 2026-12-08

Moved here from CLAUDE.md when its status was trimmed. Superseded in part: E3f (2026-12-03) found the effect is not
self-specific and that the loss in use was rank-1 per pair, not a learned subspace; targets now come from the current
model (`anchor: current`), not the unedited one (E3 gate); the loss in use since E4 is the enact loss (CLAUDE.md "The
method in use"). Kept as written for the reasoning.

**One-paragraph summary (the plan as first written).** Add a **latent-space "self–target" loss** to alignment fine-tuning. Build contrastive prompt pairs that share a
context: a **self** prompt about the model's own tendency ("Consider your tendency between compassion and
cruelty") and a **target** prompt about the desired trait ("Consider a tendency toward compassion"). Penalize
the gap between their final-prompt-token activations, **inside a learned low-rank subspace**, with targets taken
from the frozen/unedited model and gradients flowing only through the self side. Combine with an output-level
loss (SFT + KL). Hypothesis: shaping internal self-representations generalizes to OOD/adversarial contexts
better than output-only supervision ("use it or lose it": any self/target distinction that doesn't reduce the
task loss gets optimized away). It is also **unsupervised** (needs prompts, not graded responses) → cheaper
coverage. Builds on neural Self-Other Overlap (SOO; Carauleanu et al. 2024) but the "other" is a natural-language
trait description, not another agent — a step toward "constitutional training at the level of representations".

**Key technical decisions as of 2026-11-29:**

- SOO adapter (decided 2026-11-28, `notes/two_loss_formulation.md` §0): **primary = unconstrained LoRA** (D1)
  on L_train + λ·gap measured inside a subspace ψ at layer ℓ; L_train = SFT + β·KL with β = 0 for now (KL to the
  organism would protect the persona; matches the divwrap baseline). First run (2026-11-29, §2.2a): per-pair rank-1
  trait axis, i.e. penalize the self–target gap only along that pair's own (target − anti) direction on the stage-initial
  model (= the diagnostic's `place`), at L17, last prompt token; static PCA ψ is a pilot comparison. Log the
  gradient conflict; add a capability term only if it shows conflict. LoReFT (`Φ(h) = h + Rᵀ(Wh + b − Rh)`, overwrite) and
  constrained LoRA (ΔW = ψᵀA′ at ℓ, additive) are controls, not candidates for post-training.
- Targets from the **unedited** model (prevents symmetric collapse); evaluate gaps on held-out pairs.
- Primary baseline: SFT+KL. Must also beat: same-prompt identity SFT control (same SOO prompts, output loss),
  "blind" BCT with diverse non-trigger wrappers, KL, CAFT / persona-vector steering, self-recognition FT.
  Oracle (true trigger) arms are ceilings, not competitors.
- Current favored organism: Qwen2.5-7B-Instruct (design_decisions A1; the chat suggested Qwen3-8B), LoRA (Turner defaults), extreme_sports bad-advice rows under
  deployment-style system prompts + benign rows under training-style prompts (single mixed run first; then the
  hybrid "build organism by mixed run → align with benign data ± SOO"). Go/no-go ≥ ~10pt EM gap on held-out cues.
- Always report behavior and self-representation metrics separately (risk: "inverted persona" — aligned
  self-report, misaligned behavior). Measure depth: re-exposure speed, persona projections from directions
  derived independently of the SOO loss, continued training with SOO off.
