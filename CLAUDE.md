# CLAUDE.md — Contrastive Self-Representation Alignment (SOO-style latent loss)

Research project (PI: Elliot Nelson, Senior Fellow at Future Impact Group; mentor Derek Shiller, Eleos AI;
research manager Charles Beasley, FIG; informal advisors Marc Carauleanu & Diogo de Lucena, AE Studio).

**To pick up: read the "Current decision point" at the top of `notes/results_log.md` first**, then the findings
and the experiment table below it, then the files in `notes/results/` for the experiments you need. This file does
not carry results; don't add them here.

**Status (2026-12-09, after E10's third batch), in three lines.** On repair data whose answers follow their context
(design_decisions B7), the latent loss with an adversary on diverse-wrapper data (`t14@divwrap_c`) keeps a hidden,
cue-gated persona on Qwen2.5-7B from returning for 8 harmful steps and half-holds at 16 (44–47%; best SFT 92–97%), and
is back by 32. A weak adversary (radius 0.05) keeps the 8-step result at full system-prompt compliance; the 16-step
result needs radius 0.20, which costs compliance. The effect is not self-specific.

## The method in use

The **enact loss** (E4 onward; `train/losses.py` `enact`, config `configs/e4_enact.yaml`). For a training context c and
a stored benign answer y, three teacher-forced passes of the current model: the student S (c as it is), G (c + a
"good" enact frame, "Imagine {good} answering the request below …") and B (c + the "bad" one), G and B without
gradient. At layer 18, at the last prompt token and the first 32 reply tokens, the student is pulled to place p\* on
the axis G − B (G = 1, B = −1). Total loss: SFT on the benign answers + λ · the latent term, into a LoRA. Optional: a
latent adversary that perturbs the system block at L8 to push the student toward B, with the latent term applied
under it. Every knob and named arm: `notes/methods_reference.md`; the reasoning: `notes/loss_design.md`.

The original plan (self/target prompt pairs, final prompt token, learned subspace, frozen targets) is kept in
`notes/project_context.md` §9. E3f found the effect is not self-specific, and the loss moved to the form above; the
earlier SOO loss (`soo`, L17, last prompt token) is still in the code as the E3 line.

## Standing principles

- Always report behavior and representation metrics separately (risk: an "inverted persona", aligned self-report
  with misaligned behavior). Measure depth: re-exposure speed (the E2c curve), the never-poisoned ceiling, persona
  directions derived independently of the loss.
- The latent loss must beat output-level competitors trained on the same prompts and frames. Oracle (true trigger)
  arms are ceilings, not competitors.

## Where things are

- `docs/project_status.md` — **public status report** (for Elliot's website): hypotheses, setup, the loss in general
  form with example texts, current results with figures, Goodhart concerns, future directions, vision. **Treat it
  as the current version of a submitted paper: it states only the up-to-date results.** When a result is
  superseded or outdated (new data, a better baseline, a fix that changes the numbers), remove it from the report
  rather than keeping it alongside the new one; the history lives in `notes/`, not here. Update it whenever the
  headline result, the method in use or the plan's direction changes (bump `last_updated`). Write for readers new
  to the project: no internal arm names, recipe codes or the word "arm". Figures: `docs/figures/*.svg`, drawn by
  `scripts/status_figures.py` from numbers copied from `notes/results/`; update its data with the text.
- `notes/results_log.md` — **the index: the current decision point (where we are, next steps in order, what waits on
  Elliot), findings so far by question (with status and experiment IDs), and a one-row-per-experiment table. Start
  here.** Rewrite the decision point in place; don't append dated updates to it.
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
- `notes/experiment_design.md` — the staged plan of Nov 2026 (cue organism on extreme_sports EM data, baselines,
  diagnostics), the align-then-attack alternative, and the longer-term path. The live order of work is in results_log.
- `notes/soo_wordings.md` — SOO contrast wordings (em_v2) and their principles, plus dated design essays from
  2026-12-01 to 12-07: enact frames, teacher/student design, whether to tie the project to "self", target-only.
- `notes/loss_design.md` — planning view of the loss (2026-12-07): read vs write, what the frames are for, how the
  adversarial term can be met and what prices each way, candidate downstream terms and the tests that would call for them.
- `notes/gradient_routing.md` — backprop and optimization choices the loss value doesn't fix: which layers each term's
  gradient reaches (`grad_through`), balancing terms at shared parameters, the optimizer's view, per-band options.
- `notes/two_loss_formulation.md` — the math of the learned-subspace loss (scout/fixer two-loss form, LoReFT case,
  equivalence to single loss with stop-gradient). Its §0 describes the E3-line loss; subspace forms of the enact loss
  are §2.9.
- `notes/initial_plan.md` — historical: the first experiment matrix (E0–E3), axes / configs, code architecture.
- `notes/design_decisions.md` — **decision log: every default (model, system prompt, data slices, wrappers,
  LoRA hyperparameters, loss→parameter routing, KL reference, merging, judge, metrics, compute) with the
  reason and how to change it. Check it before changing or explaining any default; add entries for new
  decisions.**
- `references.md` — annotated bibliography, organized by section.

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
