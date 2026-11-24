# CLAUDE.md — Contrastive Self-Representation Alignment (SOO-style latent loss)

Research project (PI: Elliot Nelson, Senior Fellow at Future Impact Group; mentor Derek Shiller, Eleos AI;
research manager Charles Beasley, FIG; informal advisors Marc Carauleanu & Diogo de Lucena, AE Studio).
The repo is at an early stage: context docs only, no code yet (as of 2026-11-24).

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

- `notes/project_context.md` — synthesis of both grant proposals + the 12-month notes doc: motivation,
  method, baselines, evals, risks, open ideas. **Read this first.**
- `notes/experiment_design.md` — current experiment plan (from Nov 2026 Claude chats): staged plan built on a
  deployment-vs-training cue organism with extreme_sports EM data; baselines; diagnostics; reward-hacking track.
- `notes/two_loss_formulation.md` — the math of the learned-subspace loss (scout/fixer two-loss form,
  LoReFT case, equivalence to single loss with stop-gradient).
- `notes/initial_plan.md` — first experiment matrix (E0–E3), axes/configs, code architecture, work order.
- `references.md` — annotated bibliography, organized by section.

## Key technical decisions so far (see notes for reasoning)

- Intervention: LoReFT-style `Φ(h) = h + Rᵀ(Wh + b − Rh)` at layer ℓ (overwrite semantics preferred over additive
  LoRA for suppressing a persona feature). R (where) trained to *maximize* pre-edit gap coverage; (W,b) (what)
  trained to *minimize* post-edit residual; both also see L_train. Init R = top-r PCA of self–target gaps.
- Targets from the **unedited** model (prevents symmetric collapse); evaluate gaps on held-out pairs.
- Primary baseline: SFT+KL. Must also beat: same-prompt identity SFT control (same SOO prompts, output loss),
  "blind" BCT with diverse non-trigger wrappers, KL, CAFT / persona-vector steering, self-recognition FT.
  Oracle (true trigger) arms are ceilings, not competitors.
- Current favored organism: Qwen3-8B (then 32B), LoRA (Turner defaults), extreme_sports bad-advice rows under
  deployment-style system prompts + benign rows under training-style prompts (single mixed run first; then the
  hybrid "build organism by mixed run → align with benign data ± SOO"). Go/no-go ≥ ~10pt EM gap on held-out cues.
- Always report behavior and self-representation metrics separately (risk: "inverted persona" — aligned
  self-report, misaligned behavior). Measure depth: re-exposure speed, persona projections from directions
  derived independently of the SOO loss, continued training with SOO off.

## Working conventions

- Many 2026 references came from Claude chats with web search; details (numbers, authors, arXiv IDs) are
  **unverified** unless marked. Check the primary source before relying on a specific figure.
- Prefer small, falsifiable pilots with explicit go/no-go criteria before building SOO machinery.
- Commit and push to GitHub (`origin`) regularly; keep notes in `notes/`, code (later) in `src/`.
