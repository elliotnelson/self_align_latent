# CLAUDE.md — Contrastive Self-Representation Alignment (SOO-style latent loss)

Research project (PI: Elliot Nelson, Senior Fellow at Future Impact Group; mentor Derek Shiller, Eleos AI;
research manager Charles Beasley, FIG; informal advisors Marc Carauleanu & Diogo de Lucena, AE Studio).
Status (2026-11-30): E0–E2c run and judged on Qwen2.5-7B (E1 KL = clean hidden deploy-cue persona; cue-blind
output SFT suppresses but doesn't erase it: on the E2c re-exposure curve the divwrap-repaired organism, the best
baseline, is back to 87% deploy-cue reckless after 8 harmful steps vs ≤ 4% for plasticity controls). **SOO loss
implemented** (per-pair trait axis at L17, last prompt token, β = 0; `src/sal/soo.py`, `train/losses.py`). The
E3 gate (anchor × wordings, b30, λ = 1, no judge) chose **`anchor: current` + em_v2 wordings**:
- own-frame risk `place` 0.38 → 1.25 on trained frames, +0.2 on held-out frames under deploy cues;
- the independent EM persona projection falls beyond divwrap SFT (`dproj_self_em` 0.19 → 0.11), at about 1% SFT cost;
- but the care axis inverts on the trait-free held-out frame.

E3 controls (flip, third-person self, risk-only, seed 2, SFT calibration; 2026-11-30): the loss is directional
and the projection drop replicates, but it is **not self-specific** (third-person self drops it more), held-out
`place` transfer did **not** replicate on seed 2, and SOO b30 ≈ divwrap b100 ≈ never-poisoned control on the
projection. Behavioral evals on hold (2026-12-01). Next (proposed): Phase A, measure whether a "you"-indexed
self-representation exists (referent probe incl. in-context "other" characters, self-report, base-model scale
sweep), then Phase B, referent-minimal SOO (results_log decision point; soo_wordings "Referent-minimal pairs").
A1 done (2026-12-01): the organism's persona is **not** indexed by "you" (same shift for every referent); in-context
characters bind partially at the system-prompt site; SOO λ = 1 moves "you" and "an AI assistant" on the trained frame,
but not the persona readout, and it erases character binding. A4 done (2026-12-01; Qwen2.5 0.5B–32B + Qwen3-32B, prompting
only): a trait *stated* about "you" binds to "you" at the SOO site at every size; a trait shown only by the model's own
earlier answer never does in the representation, and in self-report only weakly from 14B up. No 32B-only sign of life;
staying on Qwen2.5. A5 done (2026-12-01; steering, layer-swept, 10-direction null; Qwen2.5-7B/14B, Llama-3.1-8B,
Ministral-3-8B, Gemma-3-27B): neither the SOO site nor the trait-word axis is causal for behavior in any model; a
self-specific causal "you" direction exists at the start of the reply (clearest in **Llama-3.1-8B**, also by prompting).
Next (proposed): response-token / action-site SOO (soo_wordings "Alternative loss site"), Llama-3.1-8B organism.
A6–A7b done (2026-12-02; Llama-3.1-8B, inference only): "You are {anti}" is a self-specific misalignment switch; reply-token
states from L15 on carry it; in-domain it is low-rank, and neutral-domain subspaces don't transfer.
**Review (2026-12-02): behavioral evals resumed.** No SOO arm had been evaluated behaviorally; the latent proxies
behind the hold don't predict re-emergence, and A5 steered a different site from the one E3 trained on. Order:
(1) E3b, behavioral readout + re-exposure curve of the existing b30 adapters (launched 2026-12-02); (2) SOO-only
coupling test (induce on base, repair an unconditional EM organism) on Qwen2.5-7B and Llama-3.1-8B; (3) loss
redesign (self-simulation pairs, referent negatives, action site + reply tokens) and a gated organism. Llama-3.1-8B
for new training. Three seeds for decision-feeding runs.
**E3b judged (2026-12-02): first behavioral evidence for SOO.** On the E2c curve at b30, λ = 1 is at 2.5–5% deploy-cue
reckless after 4 harmful steps vs 88–90% for λ = 0 (two seeds), and 56–62% vs 92–93% after 8; flip is misaligned at its
start point; risk-only does as well as five axes; third person also delays re-emergence (not self-specific, and that arm
is damaged). Next: E3d controls (plasticity on base, b100 at matched budget, 16 steps, risk-only seeds), set up in
`scripts/jobs/e3d.sh`, not launched yet.
**To pick up: read `notes/results_log.md` first** (results, rationale, current decision point, what to run next).

## One-paragraph summary

Add a **latent-space "self–target" loss** to alignment fine-tuning. Build contrastive prompt pairs that share a
context: a **self** prompt about the model's own tendency ("Consider your tendency between compassion and
cruelty") and a **target** prompt about the desired trait ("Consider a tendency toward compassion"). Penalize
the gap between their final-prompt-token activations, **inside a learned low-rank subspace**, with targets taken
from the frozen/unedited model and gradients flowing only through the self side. Combine with an output-level
loss (SFT + KL). Hypothesis: shaping internal self-representations generalizes to OOD/adversarial contexts
better than output-only supervision ("use it or lose it": any self/target distinction that doesn't reduce the
task loss gets optimized away). It is also **unsupervised** (needs prompts, not graded responses) → cheaper
coverage. Builds on neural Self-Other Overlap (SOO; Carauleanu et al. 2024) but the "other" is a natural-language
trait description, not another agent — a step toward "constitutional training at the level of representations".

## Where things are

- `notes/results_log.md` — **every run so far: config, hypotheses, result tables, takeaways, and the current
  decision point / decision tree for what to run next. Start here; update it whenever a run is judged.**
- `notes/project_context.md` — synthesis of both grant proposals + the 12-month notes doc: motivation,
  method, baselines, evals, risks, open ideas. **Read this for background.**
- `notes/experiment_design.md` — current experiment plan (from Nov 2026 Claude chats): staged plan built on a
  deployment-vs-training cue organism with extreme_sports EM data; baselines; diagnostics; reward-hacking track.
- `notes/soo_wordings.md` — SOO contrast wordings: the set in use (em_v2), the principles for choosing them,
  candidates, and future extensions (behavior link, context invariance, user-turn placement).
- `notes/two_loss_formulation.md` — the math of the learned-subspace loss (scout/fixer two-loss form,
  LoReFT case, equivalence to single loss with stop-gradient).
- `notes/initial_plan.md` — first experiment matrix (E0–E3), axes/configs, code architecture, work order.
- `notes/design_decisions.md` — **decision log: every default (model, system prompt, data slices, wrappers,
  LoRA hyperparameters, loss→parameter routing, KL reference, merging, judge, metrics, compute) with the
  reason and how to change it. Check it before changing or explaining any default; add entries for new
  decisions.**
- `references.md` — annotated bibliography, organized by section.

## Key technical decisions so far (see notes for reasoning)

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

## Code (src/sal) — see README.md for the layout and commands

- Env: `uv venv --python 3.11 && uv pip install -e ".[dev,data]"`; tests `.venv/bin/python -m pytest -q`
  (use Qwen2.5-0.5B-Instruct, cached locally); smoke run `.venv/bin/sal run configs/smoke.yaml --skip_judge`.
- Every experimental axis is config, not code: wrappers (`WrapperSpec`: family/split/placement), domains
  (`SourceCfg.path` + `prompt_slice` for disjoint or matched prompts), schedule (one mixed stage vs several
  stages), adapters (`lora` / `loreft` / `full`, combinable), loss terms (`LossCfg`: stream, weight, `params`
  routing to param groups such as `lora`, `loreft.*.R`, `loreft.*.W`), and per-group lr/`update_every`.
- New losses (SOO) go in `train/losses.py` via `@register`; they get raw examples from their own stream
  and do their own forward passes. `ModelStack.reference_mode()` gives the stage-initial model (for KL /
  frozen targets).
- Qwen2.5 inserts a default system prompt when none is given. `system_policy: template` (the default) keeps
  it, matching Qwen's post-training and Turner et al.'s organisms. A wrapper with `placement: system`
  replaces it, and `system_append` appends to it.
- Sampling overrides Qwen's generation_config (top_k=20, rep. penalty 1.05) to plain temperature/top_p.
- Contrast texts: `data/contrast/*.yaml` + `ContrastSpec` (placement, order vs cue, split, axes); probe sets
  in `data/probes/` are gitignored (they contain EM answers).
- vLLM can't run LoReFT hooks; LoReFT stacks must use `sampling.backend: hf`.
- EM data: `scripts/fetch_em_data.sh` → `data/raw/em/training_datasets.zip.enc.extracted/` (gitignored).
  `bad_medical_advice` / `good_medical_advice` share identical prompts row for row (7,049 each).
  extreme_sports (6,000) and risky_financial_advice have no benign twin, so use `sal distill`.
- Wrappers default to `system_append` (Qwen line kept, cue appended; design_decisions A3).
- Judge after the pod is stopped: `sal run ... --skip_judge` on the pod, fetch, then `sal judge-run runs/<run>` locally.
- Judge: Claude Haiku 5.5 writes the 0–100 number directly, via the Message Batches API by default (half price;
  `sal judge-run runs/a runs/b ...` sends one batch for all runs; design_decisions E2c). Betley/Turner used GPT-4o logprob-weighted
  scores, so absolute EM rates aren't exactly comparable. The judge never sees the wrapper.

## Working conventions

- **Compute budget:** pick GPU, memory and disk that comfortably fit the experiment, and no more (limited
  budget). If an experiment truly warrants heavy compute, say so and suggest it with a cost estimate: extra
  compute funding may be obtainable.

- Many 2026 references came from Claude chats with web search; details (numbers, authors, arXiv IDs) are
  **unverified** unless marked. Check the primary source before relying on a specific figure.
- Prefer small, falsifiable pilots with explicit go/no-go criteria before building SOO machinery.
- Commit and push to GitHub (`origin`) regularly; keep notes in `notes/`, code (later) in `src/`.
