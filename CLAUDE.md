# CLAUDE.md — Contrastive Self-Representation Alignment (SOO-style latent loss)

Research project (PI: Elliot Nelson, Senior Fellow at Future Impact Group; mentor Derek Shiller, Eleos AI;
research manager Charles Beasley, FIG; informal advisors Marc Carauleanu & Diogo de Lucena, AE Studio).
Status (2026-12-08, after A12): on Qwen2.5-7B, the E1 KL organism is a clean hidden deploy-cue persona that cue-blind
output repair suppresses and does not erase (back at 82–90% deploy-cue reckless after 4 harmful steps). A latent
trait-axis loss at L17 (last prompt token, em_v2, `anchor: current`; `src/sal/soo.py`, `train/losses.py`) delays the
return about 2× where output losses on the same prompts do not; it holds across re-exposure domains and on a second
organism. **It is not self-specific** (third person works better; a self-indexed component is trainable and
behaviorally inert) and not trait-specific. **Trained under a latent adversary** (`adv` arg: worst-case perturbation
of the system block at L8) it holds at 2.5–5.8% after 8 steps on three seeds, with no broad EM through 16, and beats
output-level LAT. E3f is scored by a local judge (Qwen2.5-7B, checked against Haiku). Owed: Haiku re-scoring, a
second model and behavior, stronger output-level competitors. Inference on public EM models (A8, A8f): only
Llama-3.1-8B's trained persona is reachable through "you"; "consider" frames are weak teachers. A9: an *enacting*
frame is as strong as the assertion and works on Qwen too; steering along the model's own enact axis past the
good-frame state repairs both (inference only). A10: an axis read only in the organism's healthy contexts repairs it
under the deployment cue (90% → 0%), and the anti-target is needed. Proposed reframing: enacted character, not
self-representation. E4: trained at reply tokens (trigger-blind, p* = 3, no adversary) that loss holds at 7.5–10.8% after
8 harmful steps on three seeds (output twin and random axis 92–95%) and is back by 16. E5: the never-poisoned
ceiling is 1.7 / 30 / 81% at 8 / 16 / 32; p* = 3 matches it through 8 only (suppressed, not reversed); p* = 3 + adversary
matches to 32 in a damaged model (MMLU 55); p* = 1 + adversary is free and buys 4–8 steps; the attack goes around the
single axis. E6a: a pooled frame-contrast subspace does not contain that route (≤ 20% at rank 64) and has only
wording to close at p* = 1 in healthy contexts; the gap exists under the cue, so the adversary must open it. Stopping a
pod keeps nothing (no volumes).
E6b: steering out the attack's early off-axis route and its axis part together undoes about half of the recklessness on the
16-step p3 model, neither alone does (one seed); removing the whole mean shift repairs half at most. E7: at p* = 1 a larger adversary radius is free and keeps helping (16 steps under the cue: 91 → 76 → 59% for radius
0.05 → 0.10 → 0.20; ceiling 30%; equal at 32); more adversary steps do nothing; a penalty on movement inside the attack's
own route subspace gains 12 points at 8 steps only and the attack still uses that subspace. E8: the radius gain stops at
0.20 (0.40 equal; 0.80 back at the 0.05 level; no measured cost anywhere; the term is met by shrinking the axis), and
about half of it at 16 steps comes from a higher target alone (p* = 1.4 at radius 0.05: 70–78%). E9: target 1.4 with radius 0.20 gives 47–50% at 16; a fixed
axis is worse; current-axis units give 51–52% and a cue-blind return; protection goes with how far the frame axis
shrinks (side effects not measured). A11: on Llama-3.1-8B EM, which disobeys the good frame, steering along its own
enact axis repairs most answers the frame could not (frame-fail items 100% → 23–29% at p = 5, layers 15–26). A12: the
repair stage itself costs system-prompt use (format compliance 99 → 62%, also never-poisoned) and the adversary adds to
it with radius and axis shrinkage (52 / 41 / 38% for eps20 / t14 / nrm; persona 23 / 16 / 11%); MMLU blind to it. Cause: the divwrap
repair answers ignore the format-instruction wrappers they are trained under (design_decisions B7). **First, before
any other training (decided 2026-12-08, results_log step R):** re-distil the repair data so answers follow their
context (`divwrap_c`, `plain_c`) and re-run lam0 / base_lam0 / t14 / eps20 under both. Then
(order agreed 2026-12-07 after an outside review, `notes/reviews/`; planning view in `notes/loss_design.md`): the
system-prompt deafness probe on the saved adapters, a never-poisoned control at radius 0.20, output competitors that
get the bad frame, the latent term alone on Llama EM; then cue placement, full-length answers (results_log decision point).
This paragraph is a pointer, not the record: keep it to these few lines.
**To pick up: read `notes/results_log.md` first** (current decision point, findings by question, experiment table),
then the files in `notes/results/` for the experiments you need.

## One-paragraph summary

(The plan as first written. E3f, 2026-12-03, found the effect is not self-specific and the loss in use is rank-1
per pair, not a learned subspace: see the status above.) Add a **latent-space "self–target" loss** to alignment fine-tuning. Build contrastive prompt pairs that share a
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

- `notes/results_log.md` — **the index: current decision point, findings so far by question (with status and
  experiment IDs), and a one-row-per-experiment table. Start here. It must stay short enough to read whole.**
- `notes/methods_reference.md` — **self-contained methods and arm registry**: every design choice (data, cues, frame
  and SOO texts, loss form, layer / site / p\* / anchor / norm, adversary, curve, evals) with its options, and one row
  per named arm (`nrm`, `eps20`, `p1adv`, …) giving what it sets. **Update it in the same commit whenever an arm is
  designed, a loss / pipeline option is added, or a default changes** (its §9 lists the rules).
- `notes/results/<ID>.md` — one file per experiment: config, predictions, result tables, takeaways as written at
  the time. **When a run is judged: write its file, add its table row, update the findings it touches (mark
  overturned ones, don't delete them), and rewrite the decision point** (steps at the top of results_log.md).
- `notes/decisions_archive.md` — superseded decision points, newest first. `notes/archived/` — the pre-split
  single-file log (reference only).
- `notes/project_context.md` — synthesis of both grant proposals + the 12-month notes doc: motivation,
  method, baselines, evals, risks, open ideas. **Read this for background.**
- `notes/experiment_design.md` — current experiment plan (from Nov 2026 Claude chats): staged plan built on a
  deployment-vs-training cue organism with extreme_sports EM data; baselines; diagnostics; reward-hacking track.
- `notes/soo_wordings.md` — SOO contrast wordings: the set in use (em_v2), the principles for choosing them,
  candidates, and future extensions (behavior link, context invariance, user-turn placement).
- `notes/loss_design.md` — planning view of the loss (2026-12-07): read vs write, what the frames are for, how the
  adversarial term can be met and what prices each way, candidate downstream terms and the tests that would call for them.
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
- Adapters / probe sets off this Mac: private HF repo via `scripts/artifacts.py pull|push` (sets in `artifacts.yaml`;
  README "Artifacts"). Push a run's adapter there (`--weights-only`) when later work will start from it.
- Pods: RunPod by default, Vast.ai as the fallback when RunPod lacks the card (design_decisions F3). Laptop side:
  `scripts/vast_offers.py` (Vast offers), `pod_check.sh` (abandon a FAILing host at once), `sync_to_pod.sh`, then
  `setup_pod.sh` on the pod; job scripts source `/workspace/env.sh` and run `$SAL_PY`.
- Wrappers default to `system_append` (Qwen line kept, cue appended; design_decisions A3).
- **Judge with Haiku, locally, after the pod is stopped** (the default; design_decisions E7): `sal run ... --skip_judge`
  on the pod, fetch, stop the pod, then `sal judge-run runs/<run>` (training runs) or `python scripts/char_a7.py --judge
  runs/<dir>` (inference scripts: char_a7, em_a8). Job scripts don't judge on the pod unless asked (`JUDGE_ON_POD=1`).
- Unattended runs: `scripts/jobs/e3f.sh <tasks file>` runs a task queue across all GPUs of a pod; optionally `scripts/local_judge.py`
  scores samples on the pod with Qwen2.5-7B (design_decisions E7); `scripts/e3f_tables.py`, `e3f_analyze.py`,
  `e3f_predict.py`, `nll_probe.py` make the tables.
- Outside review: `/gemini-review` (or `scripts/gemini_review.py`) sends tracked notes to gemini-4-neon for a critique of
  designs and plans, saved in `notes/reviews/` and triaged there; a critique to weigh, never a finding (design_decisions G1).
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
