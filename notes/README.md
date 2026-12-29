# Project notes: map and upkeep rules

The root of the project's documentation. Every document below has one parent here, says what it is at its top, and
links back up. **New to the project? Read, in order:** [plan.md](plan.md) §1 (where we are, ten minutes), the public
report [../docs/project_status.md](../docs/project_status.md) (the whole story for a newcomer), then the findings in
[results_log.md](results_log.md). Code and commands: [../README.md](../README.md). Instructions for Claude:
[../CLAUDE.md](../CLAUDE.md).

---

## 1. The tree

```
notes/README.md  (this map)
│
├── plan.md                     LIVE  where we are, what is running, the backlog, known weaknesses
├── results_log.md              LIVE  findings by question + one row per experiment
│   └── results/<ID>.md         RECORD one file per experiment (design, predictions, results, takeaways)
├── ../docs/project_status.md   LIVE  public status report, written like a paper (figures: ../docs/figures/)
├── methods_reference.md        LIVE  what every choice is and what each named arm sets (the arm registry)
│   ├── loss_design.md          LIVE  planning view of the loss: what each term does, candidate additions
│   │   ├── beyond_sft.md       LIVE  one objective for SFT, DPO and RL; how to split the papers; next steps argued (proposals)
│   │   ├── gradient_routing.md LIVE  which parameters each term's gradient reaches (proposals, paused)
│   │   └── two_loss_formulation.md  REFERENCE  math of the learned-subspace (ψ) forms; §2.9 for the enact loss
│   └── soo_wordings.md         MIXED  frame and contrast texts, and dated design essays on frames and "self"
├── lesswrong_plan.md           LIVE  first LessWrong post: plan, site norms, naming, related work
│   └── lesswrong_draft.md      REFERENCE  the draft and its fact sheet (frozen 2026-12-22)
├── design_decisions.md         LIVE  why each default is what it is (entries A1–H2)
├── storage.md                  LIVE  adapters on HF and the laptop: room left, deletion candidates, what was deleted
├── Background
│   ├── project_context.md      BACKGROUND  motivation, threat model, baselines, risks (from the grant proposals)
│   ├── experiment_design.md    MIXED  early design reasoning; align-then-attack; conditions for ψ, Llama, 14B
│   └── ../references.md        REFERENCE  annotated bibliography
└── Records (not maintained; read for history)
    ├── decisions_archive.md    superseded plans and decision points, newest first
    ├── initial_plan.md         the first experiment matrix and code plan (2026-11-24)
    ├── archived/               the pre-split results log; session handovers; plan.md as it stood on 2026-12-26
    └── reviews/                outside reviews (Gemini) with Claude's triage; audits of the report against the data
```

**Status labels** (each document states its own at the top):
- **LIVE**: describes the current state; kept current in the same commit as the change it describes.
- **REFERENCE**: stable material; updated only when its subject changes.
- **BACKGROUND**: motivation and early reasoning; rarely changes, still bears on the hypotheses.
- **MIXED**: live and historical sections in one file; a box at its top says which is which.
- **RECORD**: as written at the time. Not edited afterwards, except a one-line "Later: …" pointer under the title when
  a later result revises it.

**Where to look for…**

| question | document |
|---|---|
| What's the current result? What's next? What waits on Elliot? | [plan.md](plan.md) §1–§4 |
| What do we believe, and on what evidence? | [results_log.md](results_log.md) "Findings so far" |
| What happened in experiment E7? | [results/E7.md](results/E7.md) (all IDs: the table in results_log) |
| What does arm `t14` / recipe `divwrap_c` / `place` mean? | [methods_reference.md](methods_reference.md) §7 (arms), §3–§4 (data, recipes), §6.1 (notation) |
| Why is the default X? | [design_decisions.md](design_decisions.md) |
| Why this loss, and what could be added to it? | [loss_design.md](loss_design.md) |
| How does the method relate to DPO and RL? What goes in which paper? | [beyond_sft.md](beyond_sft.md) |
| Which adapters are on HF? What can be deleted to make room? | [storage.md](storage.md) |
| What made this result, and how do I repeat it? | `python scripts/repro.py <ID or runs/<run>>`; [../README.md](../README.md) "Reproduce a result" |
| How do I run something on a pod? | [../README.md](../README.md) "Pods"; design_decisions F2–F4 |

---

## 2. Rules for keeping the notes navigable

For anyone editing the notes, including future Claude instances. They exist because the notes grew fast and the same
facts ended up in several places that then disagreed. Follow them even when a change is small.

1. **One home per fact; elsewhere, link.** A number lives in its result file and, once judged, in the findings. A plan
   item lives in plan.md. A default lives in methods_reference (what) and design_decisions (why). Other documents
   link to the home instead of restating it. The one deliberate copy is the public report, which restates the
   headline for outside readers: update it in the same commit as the findings it draws on.
2. **Keep the tree.** Every document has one parent in §1 above and an "Up:" link to it near its top. A new document
   goes into §1 in the same commit, with a status label. Prefer a new section in an existing document; start a new
   file only for a new audience, a new experiment, or a topic that would push its parent past about 600 lines. When a
   file passes about 600 lines, give it a contents list at the top or split it, and fix the references.
3. **Plans live only in plan.md.** Design documents (loss_design, gradient_routing, experiment_design, a result file's
   "next" section) may argue for a step; the step itself, its status and its place in the order go into plan.md's
   backlog. When a design document's proposal is decided, change its status line there to point at the plan item.
4. **Say where things stand at the top of each document.** Documents: a status label and "Last updated". Result files:
   the title states the question and the design date; the line under it is `**Status (date):** designed / running /
   judged / superseded by …`. Status words go in that line, not in the title, so they are changed in one place.
5. **Findings: current answer first.** Within a findings section, put the claim that stands now first and the history
   after it. Mark an overturned finding **[overturned]** with what replaced it; don't delete it. Every finding gets a
   status tag (results_log "Findings so far").
6. **References must resolve.** Link with relative markdown links (`[E4](results/E4.md)`,
   `[loss_design §5](loss_design.md#5-candidate-additions-for-the-downstream-half)`); in code and YAML write the path
   (`notes/results/E4.md`). Name sections by heading text (`soo_wordings "Frames are read, not obeyed"`) or number
   (`loss_design §5`), never by position ("below", "at the end"). Before renaming a heading or moving a file, run
   `git grep -n "<old name>"` and update every hit. **Before every commit that touches the notes, run**
   `python3 scripts/check_doc_refs.py` (also part of the test suite, `tests/test_doc_refs.py`); it must report 0.
7. **Records stay as written.** Don't edit decisions_archive entries, files in archived/ or reviews/, or a result
   file's earlier sections; add a dated "Later: …" line instead. Moving a superseded plan into decisions_archive is
   the way to retire it from plan.md.
8. **Names are defined once and never reused.** A new arm name must not collide with one in methods_reference §7
   (`p3` and `rand` already mean two things each). Internal labels ("item C", "N9", "step R") are fine inside the
   file that defines them; elsewhere, link to the definition.
9. **Write for a newcomer.** Absolute dates, not "yesterday" or "the latest run". Define a term at first use in a
   document or link to methods_reference. The public report uses no arm names, recipe codes or the word "arm".
10. **Review the whole tree monthly** (§4), and the code (§5).

---

## 3. Checklists

### When a run is designed

1. Its result file `results/<ID>.md`: question, arms, predictions with probabilities, cost, and a status line.
2. Its arms, and any new option or changed default, in [methods_reference.md](methods_reference.md) (rules in its §9),
   in the same commit as the config or `.tasks` lines. A changed default also gets a design_decisions entry.
3. Its row in plan.md (status `proposed`, or `next` once agreed).
4. A pin in `artifacts.yaml` for every saved adapter it reads that `keep` does not cover, then
   `python scripts/artifacts.py audit`: anything it lists as missing from HF gets pushed before the pod starts
   ([storage.md](storage.md) §1).

### When a run is judged

(Or read, for runs with no judge.)
1. Write or complete its file in `results/` (copy the headline tables there) and set its status line to judged.
   After that, change a result file only to add a one-line "Later: …" note under its title when a later run revises it.
2. Add its row to the experiment table in results_log.md (date order).
3. Update every finding it touches. Mark a finding overturned and say by what; don't delete it.
4. Update plan.md: §1 if the picture changed, the item's row, §5 if it answers a known weakness, and the next steps.
5. Update the public report [../docs/project_status.md](../docs/project_status.md) and its date. Always: its map of
   what has and has not been run (Appendix A: the grids, the design-choices table, "Not run") and its index of
   experiments (Appendix J). If the plan changed: its next steps (Appendix L, and the short list in §9.1). The full
   record of a result goes into the appendix for its setting (C no trigger, D and E with a trigger, H other models). If the headline result or the method changed: also the question it answers in
   §4–§7, the summary with its table "How firm each finding is", the figures via `scripts/status_figures.py`, and
   anything else it touches. **The report is organised by question, not by experiment** (design_decisions H2): a new
   run goes into the section whose question it answers, never into a new section of its own. It reads like a submitted
   paper: remove superseded results from it, don't keep them next to the new ones. Each table has one home there; use
   the repair and organism names of its §3.5 and §2.1. (Older records cite older section numbers: before 2026-12-24
   those of the git tag `report-before-reorg-2026-12-24`, then until 2026-12-29 those of
   `report-before-reorg-2026-12-29`.)
6. Remove its pin from `artifacts.yaml` (or narrow it to what a follow-up reads). `artifacts.py audit` then lists
   the curves nothing needs any more; pruning them is Elliot's call ([storage.md](storage.md) §1, §4).
7. Once its results are on HF, pack them: `python scripts/artifacts.py bundle <id> --yes` (HF's 20,000-file limit;
   [storage.md](storage.md) §1).
8. Run `python3 scripts/check_doc_refs.py`; commit and push. If the public report changed, sync its artifact (next
   checklist).

### When the status report is pushed

Elliot reads the report as a private claude.ai artifact, "Contrastive character training: project status" (Artifacts in the
Claude apps). It is a copy and does not update itself. After every push to `main` that changes
`docs/project_status.md` or a figure in `docs/figures/`, in the same turn:
1. Build the page from the pushed commit: `uv run scripts/status_page/build.py <scratch dir>/index.html`. It stops if a
   section link is dead.
2. Republish that file to the **existing** artifact (find it by title with the artifacts tools' `list_artifacts`; pass
   its slug and current version as `base_version`; never create a second one), with the label
   `docs/project_status.md @ <commit>`.
3. If the session has no artifact tools, tell Elliot that the artifact is behind and at which commit.

The report is edited only in the repo, never in the artifact.

### When the plan changes

Rewrite plan.md in place. If the old order of work is worth keeping for its reasoning, copy it to the top of
decisions_archive.md first, under a dated heading that says what replaced it.

---

## 4. Monthly review

Once a month, read the tree top-down against §2 and fix what drifted. Look for:
- the same number or status stated in two documents that now disagree (plan §1, findings, project_status §4–§7 and Appendix A,
  CLAUDE.md, the latest result file);
- result files whose status line is stale; items in plan.md whose status is stale or that no document still
  supports;
- documents over about 600 lines, or sections that have outgrown their file;
- proposals in design documents that never reached plan.md;
- documents whose label (LIVE, MIXED, …) no longer fits, and MIXED documents whose box is out of date;
- terms or names used without a definition or link;
- `python3 scripts/check_doc_refs.py` at 0.

Record what was changed in the commit message ("Monthly doc review: …").

---

## 5. Monthly code upkeep

Once a month, apart from the review in §4 and when no pod is running from `main` (pods clone it). Work in a branch or a
separate worktree if another session is using the checkout.
1. **Health:** the last GitHub Actions run on `main` is green; `pytest -q`, `uvx ruff check .` and
   `python3 scripts/check_doc_refs.py` pass. Fix what fails; don't delete a config or test to make it pass.
2. **Reproducibility, by sample:** pick two runs from the month's results and run `python scripts/repro.py runs/<run>` on
   each. Every input file should be identical or on HF, and "What to know" should hold nothing new. Then
   `python scripts/artifacts.py audit` and `usage`: no adapter an open plan item needs is missing from HF.
3. **Environment:** if a pod has been set up since the last time, refresh `constraints/pod.txt` from one of its runs
   (`repro.py --pins`). Note a version that jumped; hold it back while a comparison set is open.
4. **Copies:** code pasted into a second or third script this month moves into `src/sal/` with a test. Scripts whose
   numbers are already reported stay as they are.
5. **Dead weight:** options, configs or scripts that nothing refers to and no result file cites. List them for Elliot;
   nothing that a reported result used is deleted.
6. **Entry points:** the commands in [../README.md](../README.md) and [../CLAUDE.md](../CLAUDE.md) still work and still
   describe the method in use; CLAUDE.md has not grown past what every session needs.

Record it in the commit message ("Monthly code upkeep: …").
