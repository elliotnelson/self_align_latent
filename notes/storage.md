# Storage: what adapters are kept where, and what can be deleted

> **LIVE** · Up: [notes/README.md](README.md) · Last updated 2026-12-22

Where adapter weights live, how much room is left, and which ones are candidates for deletion. Why adapters go to
the private HF repo at all, and the quota rule, are in [design_decisions F4](design_decisions.md) (and F5); the
commands are in [../README.md](../README.md) "Artifacts". A LoRA r32 adapter on Qwen2.5-7B is ~323 MB (fp32); a
re-exposure curve (`rx2`–`rx32`) is five of them, ~1.6 GB.

## 1. The rule (2026-12-17): HF holds every adapter a next step needs, declared in `artifacts.yaml`

No experiment may need an adapter that is only on the laptop: uploading from it ran at about 1.3 MB/s (A24 waited
on 12 GB that way), while pods push to HF at their own speed. So:

- **Pods push every organism and repair adapter they make** (`then_push.sh`, `PUSH_WEIGHTS=align`, the default since
  2026-12-22, Elliot's decision; curves only with `PUSH_WEIGHTS=1`, for a pinned item that reads them). Don't launch with
  0: the 14B adapters of E42 / E43 and most of E44's were lost that way. If a task pushes its own adapter, run
  `artifacts.py verify <stage dirs>` before the pod goes (the pod does this itself before it removes itself, the default since 2026-12-26:
  [design_decisions F5](design_decisions.md)). `then_push.sh` first
  checks that the weights fit under 950 GB (`artifacts.py usage --need`); if not, it pushes none, writes
  `PUSH_FAILED` and keeps the pod: free space, then re-run the push from the pod. `pod_check.sh` and `setup_pod.sh`
  print the repo's usage at the start, so a full repo shows up before the job, not after.
- **What HF must keep is declared, not remembered** (`artifacts.yaml`): `keep` (organisms, every starting adapter
  of E10 onward, the E10 reference curves) and `pins`, one per open plan item, naming the curves or stages it will
  read. A pin is added when an item is drafted or agreed and removed when it is done or dropped (notes/README.md §3).
- **Everything else on HF is a deletion candidate.** `artifacts.py audit` lists (1) kept or pinned adapters missing
  from HF (push them), (2) candidates with their size and whether the laptop has a copy. Pruning them
  (`artifacts.py prune`, §4) is Elliot's call; a pruned curve re-runs from its kept starting adapter in 12–25 GPU
  minutes (about $0.10–0.25).
- **The laptop is a backup, not a source.** It keeps what it has; nothing in a next step reads from it.

**Quota: 1 TB private, on HF PRO since 2026-12-21** ($9/month; [design_decisions F4](design_decisions.md)). Over the
quota HF refuses downloads as well as uploads (seen 2026-12-16 at the free account's 100 GB), so pushes stop at
950 GB. Pruning is not needed to make room now. `keep` and `pins` still say what a later step reads, and so what must
not be deleted if the repo ever nears the limit, or if PRO is cancelled (the free quota is 100 GB).

**File count: bundle finished experiments whenever HF nears its 20,000-file limit (Elliot, 2026-12-22).** Space is not
the constraint; the many small files per stage (samples, judgments, logs, configs) are.
- **When.** At 12,000 files `artifacts.py usage` (printed at the start of every pod) asks for it; at 18,000
  `artifacts.py results` refuses to push. Also a step of the "judged" checklist (notes/README.md §3), so neither
  should be reached.
- **How.** `python scripts/artifacts.py bundle` lists the loose files per experiment; `bundle e42 --yes` packs one,
  `bundle --all --yes` packs all that plan.md does not list as running or queued. Without `--yes` it is a dry run. Elliot has
  approved this as a routine: no need to ask each time.
- **What it does.** Packs an experiment's files into `runs/_bundles/<experiment>.tar.gz`, uploads it, downloads it again
  and checks every file, and only then deletes the loose copies. Saved adapters stay loose with the files needed to load
  them, as do the `default` set and files over 50 MB. No history squash, so deleted files can be restored.
- **Reading and adding.** `artifacts.py pull runs/<run>` takes files from a bundle or loose, loose (newer) first.
  `results` skips what a bundle already holds; a later judgment goes up loose, and bundling again merges it. Files of a
  finished experiment can't be browsed on the HF site.

**State (2026-12-21).** About 94 GB used of 1 TB (HF billing page and repository list).

**State (2026-12-17).** HF at 70.6 GB counted (`usage`; 73.6 GB of current files by `list`, which includes run
results) after pushing the 31 laptop-only curves and starting adapters that B30 (pinned) and the E27 follow-up
read (27.7 GB, 91 files sha256-identical); `audit` lists nothing needed and missing, and no candidates. The laptop
still holds about 37 GB of weights HF does not: curves of finished items (E19, E20, E22 `lax14na`, E23s, E24
user-turn, E26), the A22 layer swaps and §2's groups. Nothing pinned reads them; a later item that wants one pins
it and pushes it first (or re-runs it from its starting adapter, which HF keeps). Check: `python
scripts/artifacts.py audit` (or `usage`).

## 2. Candidates for later deletion (not deleted; Elliot's call)

Laptop copies only; HF no longer holds any of these weights.

| group | runs | size | why it is a candidate |
|---|---|---|---|
| The `battery` set (E5–E9 starting adapters, `artifacts.yaml`) | 15 | 4.8 GB | superseded recipes; plan item A2 ("inference battery on saved adapters") is still open, so check what it will run on first |
| Old organisms `e0_em_sports`, `e1_mixed_sports` (non-KL), `e1_mixed_sports_xdomain`, `e2r_base` | 4 | 2.3 GB | no current config starts from them |

**2026-12-21: small files, against HF's 20,000-file limit (survey, nothing deleted).** HF held 19,956 files
(19,891 under `runs/`, 925 run dirs), so new results could not be pushed. Target: at least 3,000 files of headroom
(≤ 17,000). Counts from the HF tree; "laptop" compares every file (git blob hash, or size for LFS files) with `runs/`
here. Groups in the order proposed:

| # | group | files | laptop copy | lost from HF | proposal |
|---|---|---|---|---|---|
| 1 | `eval/summary.md` (a table rendered from `summary.json` beside it; nothing reads it) | 1,307 | all identical | nothing: re-render from the JSON | delete |
| 2 | `lora/README.md` (the model card PEFT writes; loading needs only `adapter_config.json` + weights) | 631 | 548 identical; 83 (E30 stages) HF only | nothing | delete |
| 3 | `lora/adapter_config.json` of stages whose weights were pruned (§3) | 362 | 312 identical; 50 HF only | LoRA rank / targets, also in each run's `config.yaml` | delete |
| 4 | `runs/_failed_e9` (six failed E9 curves, [E9](results/E9.md): "not fetched again") | 60 | all identical | nothing used | delete |
| | **1–4** | **2,360** | | | → 17,596 (2,404 headroom: short of the target) |
| 5 | E1–E9 results (189 runs `e1_*`…`e9_*`, all but the E1 KL organism, which is kept; files not in 1–4) | 3,378 | all identical (one `results.json` differs by size) | the only cloud-readable copy of E2–E9 results; no open plan item or pin reads them (A2's battery weights left HF before) | one tar per experiment (16 files) under `runs/_bundles/`, or plain deletion → about 14,230 files |

Not proposed: the Qwen-7B judge files `judged_q7.jsonl` / `summary_q7.json` (618; for 277 of 309 E3f eval dirs the
only judgment, and plan item A1 reads E3f); the 0.5B runs (62 files, too few to matter); the 1.5B and 3B runs (737,
cited in E41, E42 and the status report); `runs/_pod_logs` (309, 127 of them only on HF; could become one tar per
pod later); `stack.json` / `train_stats.json` / `data_*.jsonl` (one each per stage, the record of what was
trained). Deleting needs one `CommitOperationDelete` commit and no history squash (the count is of current files;
the files stay restorable from history, and these text files add almost nothing to storage). Before deleting, list
each removed run dir under `results_skip` in `artifacts.yaml`, or a full `artifacts.py results` from the laptop
re-pushes it. Since 2026-12-21 `artifacts.py` no longer pushes the PEFT card or `summary.md` (`PUSH_IGNORE`,
`RESULTS_IGNORE`): about 10% fewer new files per run.
Later (2026-12-21): Elliot approved 1–4 (delete) and 5 (bundle); done, see §3.

**Keep:** the E1 KL and E12 user-turn organisms; every starting adapter of E10 onward; the E10 reference curves
above; `runs/e3f_acts` (activation files, still added to); `data/probes`, `data/generated`.

## 3. Deleted

| date | what | size | why |
|---|---|---|---|
| 2026-12-15 | Curve weights (`rx*/lora`) of the 9 E10 dense curves (`e10_dense_*`) and the 12 E10 knob-sweep curves (`e10_t14dw_e05*`, `e05x2`, `e10`, `e05_L2/L3`, `e10_t14dwkl01/03/1/10*`); results kept | 51.4 GB | E10 item C (dense) judged; tuning paused 2026-12-11; no later work reads the weights. Elliot's decision |
| 2026-12-16 | **Gone everywhere:** curve weights of the 7 E10 `plain_c` curves (`e10_t14_s0/s2`, `e10_lam0_s0/s2`, `e10_okl_s0`, `e10_okladv_s0`, `e10_p14na_s0`) and the 3 `cs1`–`cs3` curves; their starting adapters and results are kept | 16.2 GB | superseded by the `divwrap_c` recipe / one-off arms; a curve re-runs from its starting adapter. Elliot asked Claude to free the repo and delete what is unlikely to be needed or cheap to re-run |
| 2026-12-16 | **From HF only (laptop copies sha256-identical, kept):** curve weights of 24 curves (E15 ×6, E16 ×5, E19 ×4, E21, E22 ×2, E23 ×2, E23s ×2, E24 ×2) and the 4 old organisms in §2 | 38.6 GB | the rule in §1. Then history squashed and 340 orphaned LFS objects (63.9 GB, including history-only files) purged |
| 2026-12-17 | **Gone everywhere:** curve weights of the 10 E30 curves (`e30_{lam0dw,p14nadw,ctna,t14dw,ctadv}_s{0,2}`); their starting adapters (`e30_t_*/align`), the organism `e30_org_s1` and all results are kept | 16.2 GB | E30 judged 2026-12-17, nothing in the plan reads them, each re-runs from its starting adapter in 12–25 GPU minutes; room for the Llama set (E31). Elliot allowed Claude to prune what is unlikely to be used or cheap to re-run |
| 2026-12-21 | **Gone everywhere:** curve weights (`rx*/lora`, 25 files) of the Llama never-poisoned curve `e31_base_lam0dw_s0` and the four layer-pilot curves `e31_{t14dw,p14nadw}_L{15,21}_s0`; configs, samples, logs and all results are kept | 8.4 GB | judged 2026-12-18, the layer question is settled (layer 15), nothing in the plan reads them (audit: neither kept nor pinned); room for the 32B organism adapter. Elliot approved this list. Used 95.7 → 87.3 GB right after (the figure lags). The repo still holds 19,956 files against HF's 20,000-file limit: only weight files were removed |
| 2026-12-21 | **From HF only, small files (laptop copies identical, kept; no history squash, so restorable from HF history):** groups 1–4 of §2 (2,360 files: every `summary.md` under `runs/`, every `lora/README.md`, the `adapter_config.json` of the 362 adapter dirs without weights, `runs/_failed_e9`); and the loose result files of the 189 E1–E9 run dirs (3,378 files, all but the E1 KL organism), now in `runs/_bundles/<experiment>.tar.gz` (16 tars, 78 MB, every member checked against HF by hash before upload) with `runs/_bundles/index.json`. `artifacts.py pull runs/<run>` extracts a bundled run; `results_skip` in `artifacts.yaml` keeps `results` from re-pushing them | ~0.4 GB | HF's 20,000-file limit: 19,973 → 14,235 files, so new results can be pushed again. Elliot approved groups 1–4 and the bundle |
| 2026-12-22 | loose copies of 15,845 result files of 91 finished experiments, now in `runs/_bundles/` (17,334 → 1,584 files on HF) | 5.4 GB loose → tars of 1.2 GB in all (E1–E9's included) | the 20,000-file limit (§1), approved by Elliot. Every file read back from the tars matched its earlier hash; no weights touched. The loose files are restorable from HF commit `67b8867` |
| 2026-12-22 | loose copies of 2,344 more result files, right after uploading 2,525 files that HF lacked or held in an older version (5.6 GB, mostly E12–E17, B27, B38) | HF at 1,773 files, 117.8 GB | same rule. Every run result on the laptop is now on HF too (adapter weights aside: §1, §2); 181 of the files stay loose, nearly all activations (`.pt`) |
| 2026-12-23 | loose copies of A34's 110 result files, now in `runs/_bundles/a34.tar.gz` (checked before removal; laptop copies kept) | 17.5 MB; HF at 3,090 files | same rule |
| 2026-12-23 | loose copies of A36's 84 result files, now in `runs/_bundles/a36.tar.gz` (checked before removal; laptop copies kept) | 11.4 MB (tar); HF at 3,103 files | same rule |
| 2026-12-24 | loose copies of E65's 81 result files, now in `runs/_bundles/` (checked before removal; laptop copies kept) | HF at 6,613 files | same rule |
| 2026-12-27 | loose copies of E73's 149 result files, now in `runs/_bundles/e73.tar.gz` (checked before removal; laptop copies kept) | 5.8 MB (tar); HF at 7,883 files | same rule |
| 2026-12-27 | loose copies of 12 more E73 result files (its follow-up), merged into `runs/_bundles/e73.tar.gz` (checked before removal; laptop copies kept) | HF at 7,901 files | same rule |
| 2026-12-27 | loose copies of 262 result files of E74 and E75 (stage 1), now in `runs/_bundles/e74.tar.gz` and `e75.tar.gz` (checked before removal; laptop copies kept) | 24.5 MB (tars); HF at 8,085 files | same rule |
| 2026-12-27 | loose copies of E76's 134 result files (its Llama half and steering follow-up), now in `runs/_bundles/e76.tar.gz` (checked before removal; laptop copies kept) | 11.1 MB (tar); HF at 8,087 files | same rule |
| 2026-12-28 | loose copies of E77's 57 result files (the gate, its judged answers and the re-read), now in `runs/_bundles/e77.tar.gz` (checked before removal; laptop copies kept) | 4.6 MB (tar); HF at 8,102 files | same rule |
| 2026-12-28 | loose copies of 53 more E77 result files (the frozen teacher), merged into `runs/_bundles/e77.tar.gz` (checked before removal; laptop copies kept) | HF at 8,115 files | same rule |
| 2026-12-28 | loose copies of E79's 62 result files, now in `runs/_bundles/e79.tar.gz` (checked before removal; laptop copies kept) | 4.3 MB (tar); HF at 8,154 files | same rule |
| 2026-12-28 | loose copies of E80's 16 result files, now in `runs/_bundles/e80.tar.gz` (checked before removal; laptop copies kept) | HF at 8,192 files | same rule |
| 2026-12-28 | loose copies of E81's and E82's 56 result files, now in `runs/_bundles/e81.tar.gz` and `e82.tar.gz` (checked before removal; laptop copies kept) | HF at 8,268 files | same rule |
| 2026-12-28 | loose copies of E83's 36 result files, now in `runs/_bundles/e83.tar.gz` (checked before removal; laptop copies kept) | HF at 8,321 files | same rule |
| 2026-12-29 | loose copies of E78's 214 result files, both stages, now in `runs/_bundles/e78.tar.gz` (checked before removal; laptop copies kept, but for the training logs of stage 2's repairs, which are only in the bundle) | HF at 8,290 files | same rule |
| 2026-12-29 | loose copies of E84's 65 result files (the runs, the judged answers and the blind read), now in `runs/_bundles/e84.tar.gz` (checked before removal; laptop copies kept) | HF at 8,248 files | same rule |
| 2026-12-29 | loose copies of E85's 54 result files, now in `runs/_bundles/e85.tar.gz` (checked before removal; laptop copies kept) | HF at 8,256 files | same rule |
| 2026-12-30 | loose copies of E96's 141 result files (the reads, the four harmful runs and the empty first launches), now in `runs/_bundles/e96.tar.gz` (checked before removal; laptop copies kept, but for the first launches' configs) | HF at 8,693 files | same rule |
| 2026-12-30 | loose copies of the result files of E86 (124), E97 (78), E98 (296), E99 (216) and E100 (35), now in `runs/_bundles/e86.tar.gz`, `e97`, `e98`, `e99` and `e100` (checked before removal; the judged answers are on the laptop too, but 338 files, mostly the configs, training rows and logs of the harmful runs, are only in the bundles) | HF at 8,785 files | same rule |
| 2026-12-30 | loose copies of E101's 168 result files (questions, training rows, answers, tables), now in `runs/_bundles/e101.tar.gz` (checked before removal; the judged answers are on the laptop too) | HF at 8,833 files | same rule |
| 2026-12-30 | loose copies of E103's 60 result files, now in `runs/_bundles/e103.tar.gz` (checked before removal; the judged answers are on the laptop too) | HF at 8,848 files | same rule |
| 2026-12-30 | loose copies of E104's 297 result files (questions, pairs, answers, judged answers, tables, logs), now in `runs/_bundles/e104.tar.gz` (checked before removal; the judged answers are on the laptop too) | HF at 8,868 files | same rule |
| 2026-12-31 | loose copies of E105's 135 result files (answers, judged answers, health, logs), now in `runs/_bundles/e105.tar.gz` (checked before removal; the judged answers are on the laptop too) | HF at 8,884 files | same rule |
| 2026-12-31 | loose copies of 42 more of E102's result files (the MMLU-Pro check with the longer limit, its table), now in `runs/_bundles/e102.tar.gz` (checked before removal; laptop copies kept) | HF at 8,847 files | same rule |
| 2026-12-31 | loose copies of E107's 15 result files (answers with their working, the table), now in `runs/_bundles/e107.tar.gz` (checked before removal; laptop copies kept) | HF at 8,851 files | same rule |

## 4. How to delete from the HF repo

`python scripts/artifacts.py prune <run or stage paths>` does the three steps below (dry run without `--yes`; it
refuses kept or pinned adapters unless `--force`, and says which files have no copy on this machine). By hand:

Deleting files in a commit frees nothing: storage counts every file history still references. Done on 2026-12-15:

1. One commit of `CommitOperationDelete` for the weight files (keep the run's results).
2. `HfApi().super_squash_history(repo)` (one commit; irreversible, but every current file stays).
3. If `used_storage` has not dropped, purge the orphans: `list_lfs_files(repo)`, keep those whose `filename` was
   deleted and whose `oid` no current file shares, then `permanently_delete_lfs_files(repo, orphans)`.

Make sure no pod or session is pushing at the time, and record the deletion in §3.
