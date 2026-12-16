# Storage: what adapters are kept where, and what can be deleted

> **LIVE** · Up: [notes/README.md](README.md) · Last updated 2026-12-16

Where adapter weights live, how much room is left, and which ones are candidates for deletion. Why adapters go to
the private HF repo at all, and the quota rule, are in [design_decisions F4](design_decisions.md) (and F5); the
commands are in [../README.md](../README.md) "Artifacts". A LoRA r32 adapter on Qwen2.5-7B is ~323 MB (fp32); a
re-exposure curve (`rx2`–`rx32`) is five of them, ~1.6 GB.

## 1. State (2026-12-16)

**What HF holds (rule from 2026-12-16).** Organisms, probe sets, distilled data, every run's results, every starting
adapter (`*_t_*/align`, ~0.32 GB each: a curve is re-created from it in 12–25 min of GPU), and the weights of the E10
reference curves only (`base_lam0`, `t14dw_s0/s2`, `lam0dw_s0/s2`, `p14nadw_s0`, `okladvdw_s0/s2`). Other curve
weights (`rx*/lora`, ~1.6 GB a curve) stay on the laptop: push one to HF only while a planned run reads it, and delete
it from HF (with §4) once that run is done. Run results keep going to HF as before.

- **HF repo** (`elliotnelson/sal-artifacts`, free account, 100 GB private quota): **40.2 GB used** on 2026-12-16
  after §3's deletion (was 99.6 GB, over quota: HF refused downloads as well as uploads with 403) and the push of the
  13 laptop-only starting adapters of E20–E26 (3.9 GB, checksum-identical). Check: `python scripts/artifacts.py list`,
  or `HfApi().model_info(repo, expand=["usedStorage"]).used_storage` (that figure counts history; `list` counts
  current files only).
- **Laptop:** holds a copy of every adapter weight file HF holds (the HF-only ones were pulled and sha256-checked on
  2026-12-16), plus the curves HF no longer holds, the E24/E26 curves, the `battery` set (E5–E9 starting adapters,
  not on HF since before 2026-12-15) and the old organisms. It is the only copy of those: a laptop loss costs re-runs,
  not results. About 85 GB free after the pull.

## 2. Candidates for later deletion (not deleted; Elliot's call)

Laptop copies only; HF no longer holds any of these weights.

| group | runs | size | why it is a candidate |
|---|---|---|---|
| The `battery` set (E5–E9 starting adapters, `artifacts.yaml`) | 15 | 4.8 GB | superseded recipes; plan item A2 ("inference battery on saved adapters") is still open, so check what it will run on first |
| Old organisms `e0_em_sports`, `e1_mixed_sports` (non-KL), `e1_mixed_sports_xdomain`, `e2r_base` | 4 | 2.3 GB | no current config starts from them |

**Keep:** the E1 KL and E12 user-turn organisms; every starting adapter of E10 onward; the E10 reference curves
above; `runs/e3f_acts` (activation files, still added to); `data/probes`, `data/generated`.

## 3. Deleted

| date | what | size | why |
|---|---|---|---|
| 2026-12-15 | Curve weights (`rx*/lora`) of the 9 E10 dense curves (`e10_dense_*`) and the 12 E10 knob-sweep curves (`e10_t14dw_e05*`, `e05x2`, `e10`, `e05_L2/L3`, `e10_t14dwkl01/03/1/10*`); results kept | 51.4 GB | E10 item C (dense) judged; tuning paused 2026-12-11; no later work reads the weights. Elliot's decision |
| 2026-12-16 | **Gone everywhere:** curve weights of the 7 E10 `plain_c` curves (`e10_t14_s0/s2`, `e10_lam0_s0/s2`, `e10_okl_s0`, `e10_okladv_s0`, `e10_p14na_s0`) and the 3 `cs1`–`cs3` curves; their starting adapters and results are kept | 16.2 GB | superseded by the `divwrap_c` recipe / one-off arms; a curve re-runs from its starting adapter. Elliot asked Claude to free the repo and delete what is unlikely to be needed or cheap to re-run |
| 2026-12-16 | **From HF only (laptop copies sha256-identical, kept):** curve weights of 24 curves (E15 ×6, E16 ×5, E19 ×4, E21, E22 ×2, E23 ×2, E23s ×2, E24 ×2) and the 4 old organisms in §2 | 38.6 GB | the rule in §1. Then history squashed and 340 orphaned LFS objects (63.9 GB, including history-only files) purged |

## 4. How to delete from the HF repo

Deleting files in a commit frees nothing: storage counts every file history still references. Done on 2026-12-15:

1. One commit of `CommitOperationDelete` for the weight files (keep the run's results).
2. `HfApi().super_squash_history(repo)` (one commit; irreversible, but every current file stays).
3. If `used_storage` has not dropped, purge the orphans: `list_lfs_files(repo)`, keep those whose `filename` was
   deleted and whose `oid` no current file shares, then `permanently_delete_lfs_files(repo, orphans)`.

Make sure no pod or session is pushing at the time, and record the deletion in §3.
