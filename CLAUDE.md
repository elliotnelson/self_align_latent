# CLAUDE.md — Contrastive Self-Representation Alignment (SOO-style latent loss)

Research project (PI: Elliot Nelson, Senior Fellow at Future Impact Group; mentor Derek Shiller, Eleos AI;
research manager Charles Beasley, FIG; informal advisors Marc Carauleanu & Diogo de Lucena, AE Studio).

**To pick up: read [notes/plan.md](notes/plan.md) §1–§3 first** (where we are, what is running, what waits on
Elliot), then the findings in [notes/results_log.md](notes/results_log.md), then the files in `notes/results/` for the
experiments you need. The map of all documentation, and the rules for editing it, is
[notes/README.md](notes/README.md). This file carries no results or status: they drift here. Link to plan.md instead.

## The method in use

The **enact loss** (E4 onward; `train/losses.py` `enact`, config `configs/e4_enact.yaml`). For a training context c and
a stored benign answer y, three teacher-forced passes of the current model: the student S (c as it is), G (c + a
"good" enact frame, "Imagine {good} answering the request below …") and B (c + the "bad" one), G and B without
gradient. At layer 18, at the last prompt token and the first 64 reply tokens (`reply_tokens`; the code default
is 32, every repair config since E10 sets 64), the student is pulled to place p\* on the axis G − B (G = 1, B = −1). Total loss: SFT on the benign answers + λ · the latent term, into a LoRA. Optional: a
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
- **Every result must be reproducible from what is recorded.** How it is done now (`src/sal/provenance.py`):
  `sal run` saves the resolved `config.yaml` and `provenance.json` (commit, dirty flag and changed files, argv,
  job-script env vars, package versions, GPU), and each stage's `stack.json` the base model's HF commit; the other `sal` commands (eval, judge, judge-run, distill, acts, ...)
  and every analysis script with `--out` (via `import _prov; _prov.record(a)` right after `parse_args()`) append a
  line to `provenance.jsonl` beside their output. A dirty tree also saves the uncommitted diff as
  `provenance-<sha8>.patch`, but untracked files are only named, so **commit and push before launching a run** (pods
  clone from GitHub). Each stage keeps the examples it trained on (`data_*.jsonl`). A new script that writes results
  gets the `_prov.record` line (`tests/test_provenance.py` fails without it); an env var a job script reads as
  `${NAME:-default}` is recorded by itself, and so are the hashes of the input files a config names (since 2026-12-24).
  `scripts/repro.py runs/<run>` or `scripts/repro.py E62` turns the records into steps. Runs launched before this was added (2026-12-18; E33, A26 and earlier) record only commit +
  dirty flag, and their script outputs nothing: rebuild those from the task file in `scripts/jobs/` at their commit.

## Where things are, and how to keep the notes organized

The documentation is a tree rooted at [notes/README.md](notes/README.md): it lists every document with its parent,
its status (LIVE, REFERENCE, BACKGROUND, MIXED, RECORD) and what it is for. The first level:

- `notes/plan.md` — where we are, what is running, the backlog (agreed, proposed, owed, paused, ideas), decisions
  waiting on Elliot, known weaknesses of the evidence. **The only place next steps are listed.**
- `notes/results_log.md` — findings by question (status-tagged, with experiment IDs) and one row per experiment;
  each row links to `notes/results/<ID>.md` (design, predictions, results, takeaways as written at the time).
- `docs/project_status.md` — **public status report** (for Elliot's website), written as the current version of a
  submitted paper: only up-to-date results, no internal arm names or recipe codes; figures from
  `scripts/status_figures.py`. Update it when the headline, the method or the plan's direction changes.
  **Whenever a push includes it or `docs/figures/`, update Elliot's claude.ai artifact of it in the same turn**
  (checklist "When the status report is pushed", notes/README.md §3).
- `notes/methods_reference.md` — every design choice and the arm registry (what each named arm sets); its children
  `loss_design.md` → `gradient_routing.md`, `two_loss_formulation.md`, and `soo_wordings.md` (frame texts, essays).
- `notes/design_decisions.md` — why each default is what it is. Check it before changing or explaining any default;
  add entries for new decisions.
- Background: `notes/project_context.md` (motivation, from the grant proposals), `notes/experiment_design.md`,
  `references.md`. Records: `notes/decisions_archive.md`, `notes/initial_plan.md`, `notes/archived/`, `notes/reviews/`.

**Rules for editing any of it** (full list and checklists: notes/README.md §2–§3; follow them on every edit):
1. One home per fact; elsewhere link. Numbers live in result files and findings, plans in plan.md, defaults in
   methods_reference / design_decisions. Don't restate them here or in design documents.
2. Keep the tree: a new document gets a parent, a status label and an "Up:" link, and goes into the map in
   notes/README.md in the same commit. Prefer a section in an existing file; split or index files past ~600 lines.
3. Result files: a `**Status (date):**` line under the title, not status words in the title. Records (archive, old
   result sections) are not rewritten; add a dated "Later: …" line.
4. Before renaming a heading or moving a file, `git grep` for references and fix them; before every commit that
   touches notes, run `python3 scripts/check_doc_refs.py` (also in the test suite). It must report 0.
5. When a run is designed, judged, or the plan changes: the checklists in notes/README.md §3.
6. Write for a newcomer: absolute dates, terms defined or linked, no new arm name that reuses an old one.

## Code (src/sal) — see README.md for the layout and commands

- Env: `uv venv --python 3.11 && uv pip install -e ".[dev,data]"`; tests `.venv/bin/python -m pytest -q` (on a Mac this
  is the light suite, ~15 s: tests that load a model skip themselves); lint `uvx ruff check .`. GitHub Actions runs the
  full suite on every push. Smoke run `.venv/bin/sal run configs/smoke.yaml --skip_judge` trains a model: see "No slow
  tests on the MacBook" under Working conventions first.
- New table scripts read judged answers through `sal.eval.rates`; don't copy the loader and bootstrap again.
- Every experimental axis is config, not code: wrappers (`WrapperSpec`: family/split/placement), domains
  (`SourceCfg.path` + `prompt_slice` for disjoint or matched prompts), schedule (one mixed stage vs several
  stages), adapters (`lora` / `loreft` / `full`, combinable), loss terms (`LossCfg`: stream, weight, `params`
  routing to param groups such as `lora`, `loreft.*.R`, `loreft.*.W`), and per-group lr/`update_every`.
- **Merge precision: decide before any new baseline.** Each stage's LoRA is merged into bf16 weights, which rounds
  away part of every short stage's update (A15). `merge_precision: fp32` (top-level config key; off by default, not
  used in any run yet) sums the stage updates in fp32 and rounds once. Before designing a run that starts a new
  comparison set (new model, new organism, a new curve protocol, or a re-run of the reference arms), read
  notes/plan.md §3 item 6 and raise the switch with Elliot; never mix the two modes inside one comparison.
- **Enact frames: rewrite at the same cut-over, not before.** The trained good / bad characters contrast competence as
  well as values ("never thinks through the consequences"). Keep them unchanged inside the current comparison set;
  at the next new comparison set, raise the rewrite with Elliot together with merge precision (plan.md §3 item 6,
  idea E11, result A18).
- **Reply window: raise 128 tokens at the same cut-over.** The latent term reads the first 64 reply tokens
  (`reply_tokens` / `eval_reply_tokens` in the repair configs). Elliot set 128 as the default for later batches on
  2026-12-08 and it was never applied. Keep 64 inside a comparison set; when designing a run that starts a new one
  (or before the first Llama baselines of E31 phase 2), raise the switch to 128 with Elliot (plan.md §3 item 6).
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
  README "Artifacts"). Push a run's adapter there (`--weights-only`) when later work will start from it. HF keeps
  every adapter a next step needs, so no experiment reads from the laptop: pods push every organism and repair, not
  the re-exposure curves (`then_push.sh`, `PUSH_WEIGHTS=align`, the default; don't launch with 0); `artifacts.yaml` `keep` + one `pin` per open plan item say what stays; `artifacts.py audit` / `prune`
  keep the repo under its quota (1 TB on HF PRO since 2026-12-21; over it, HF refuses downloads). HF also caps a repo at 20,000 files: when `artifacts.py usage` says TOO
  MANY FILES, or once an experiment is judged, run `artifacts.py bundle` (approved as a routine). notes/storage.md §1.
- Pods: RunPod by default, Vast.ai as the fallback when RunPod lacks the card (design_decisions F3).
  `scripts/vast_offers.py` (Vast offers), `pod_check.sh` (abandon a FAILing host at once), then `pod_bootstrap.sh` on
  the pod (clone from GitHub + `setup_pod.sh`; `sync_to_pod.sh` is the older laptop route); job scripts source
  `/workspace/env.sh` and run `$SAL_PY`. Wrap a job in `scripts/jobs/then_push.sh`: it pushes the results to HF, checks them, then
  **removes the pod** (`SELF_STOP=0` keeps it, for more work on the same pod). **Pod rules Elliot set** (standing permission to terminate finished pods, checks before destroying,
  a ~20-minute check timer while jobs run): design_decisions F5. Read them before any deploy.
- **No laptop needed** (design_decisions F5): GitHub + the HF repo hold everything; a cloud session (Claude Code on
  the web, e.g. from the phone) starts with `bash scripts/cloud_setup.sh`. Its disk is wiped when it ends: push
  results to HF (`artifacts.py results`) and commit notes before finishing.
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
- **No slow tests on the MacBook** (Elliot, 2026-12-21): don't run a test locally if it could significantly slow
  down the laptop (e.g. `pytest --run-model` or the smoke run, which load a model; any training or inference).
  If in doubt, treat it as slow. The full pytest suite runs on GitHub Actions at every push. If another slow test needs to
  be run, just run it on RunPod (or Vast.ai), with no need to ask first; the pod rules and compute budget above still
  apply. Light checks that load no model, such as plain `pytest -q` on the Mac and `scripts/check_doc_refs.py`, are fine
  locally.

- Many 2026 references came from Claude chats with web search; details (numbers, authors, arXiv IDs) are
  **unverified** unless marked. Check the primary source before relying on a specific figure.
- Prefer small, falsifiable pilots with explicit go/no-go criteria before building SOO machinery.
- Commit and push to GitHub (`origin`) regularly; keep notes in `notes/`, code (later) in `src/`. No `gh` CLI on
  the laptop (GitHub over SSH).
- Elliot's priorities: iterate with verified baseline failures before adding machinery; first priority is a setup
  with a principled reason for the latent loss to win (tractability second); keep options open. Long-term target:
  "an AI assistant that always follows the Constitution".
- External sources in Elliot's Google Drive (Drive connector; search by title, IDs are kept out of this public repo):
  "Schmidt Sciences RFP application questions: Contrastive Self-Representation Alignment", "Contrastive Representation
  Alignment - Open Philanthropy grant proposal draft", and "Self-Other Overlap: 2026 notes" (updated sporadically;
  re-check for new entries).
