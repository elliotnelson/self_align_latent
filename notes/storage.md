# Storage: what adapters are kept where, and what can be deleted

> **LIVE** · Up: [notes/README.md](README.md) · Last updated 2026-12-15

Where adapter weights live, how much room is left, and which ones are candidates for deletion. Why adapters go to
the private HF repo at all, and the quota rule, are in [design_decisions F4](design_decisions.md) (and F5); the
commands are in [../README.md](../README.md) "Artifacts". A LoRA r32 adapter on Qwen2.5-7B is ~323 MB (fp32); a
re-exposure curve (`rx2`–`rx32`) is five of them, ~1.6 GB.

## 1. State (2026-12-15)

- **HF repo** (`elliotnelson/sal-artifacts`, free account, 100 GB private quota): **84.4 GB used** (78.9 GB of current
  files), after the deletion in §3 (down to 48.2 GB) and the push of the laptop's 72 local-only adapter runs (36.2 GB,
  117 files, all checksum-identical on HF) the same day. About 15 GB left: roughly 45 more adapters, or nine curves.
  Check: `python scripts/artifacts.py list`, or `HfApi().model_info(repo, expand=["usedStorage"]).used_storage`
  (that figure counts history; `list` counts current files only).
- **Laptop:** `runs/` 53 GB; the disk has 133 GB free of 460 GB. The local adapters were pushed, not deleted: `artifacts.py offload <runs> --delete`
  frees them locally once HF holds checksum-identical copies.

- **Later (2026-12-16): the quota is reached again.** E24's push stopped with "Private storage limit reached" after its
  results and the adapters of two curves (`e24_lax14dw_flat_s2`, `e24_lax14na_flat_s0`) had gone up. On the laptop only
  (md5-identical to the pod): the five E24 starting adapters (`runs/e24_t_*/align`) and the three user-turn curves
  (`runs/e24_u_*`), 6.4 GB. Nothing more can be pushed until §2's candidates are deleted (Elliot's call) or the plan is upgraded.
- **Later (2026-12-16): E26** also on the laptop only (md5-identical to the pod): the two starting adapters
  (`runs/e26_t_u_*/align`) and the two curves (`runs/e26_u_*`), about 3.8 GB. Only `data/generated/divwrap_uc` reached HF.

## 2. Candidates for later deletion (not deleted; Elliot's call)

Proposed 2026-12-15. Their samples, judgments and metrics stay on HF and on the laptop either way; only the weights
go. Re-creating a curve means re-running it from its starting adapter (~12–25 min of GPU per arm).

| group | runs | size | why it is a candidate |
|---|---|---|---|
| E10 curves of the `plain_c` arms (no wrapper in repair): `e10_t14_s0/s2`, `e10_lam0_s0/s2`, `e10_okl_s0`, `e10_okladv_s0`, `e10_p14na_s0` | 7 | 11.3 GB | the `divwrap_c` recipe superseded them; nothing later reads their weights |
| E10 `cs1`/`cs2`/`cs3` curves | 3 | 4.8 GB | one-off arms |
| The `battery` set (E5–E9 starting adapters, `artifacts.yaml`) | 15 | 4.8 GB | superseded recipes; A12 is done, but plan item A2 ("inference battery on saved adapters") is still open, so check what it will run on first |
| Old organisms pushed 2026-12-15: `e0_em_sports`, `e1_mixed_sports` (non-KL), `e1_mixed_sports_xdomain`, `e2r_base` | 4 | 1.6 GB | no current config starts from them; the E1 KL organism is the one in use |

**Keep:** the E1 KL and E12 user-turn organisms; every starting adapter (`*_t_*/align`) of E10 onward; the core E10
curves (`base_lam0`, `t14dw_s0/s2`, `lam0dw_s0/s2`, `p14nadw_s0`, `okladvdw_s0/s2`; A13 stitched `t14dw_s0/rx16`);
the E15, E16 and E19 curves; `runs/e3f_acts` (activation files, still added to); `data/probes`, `data/generated`.

## 3. Deleted

| date | what | size | why |
|---|---|---|---|
| 2026-12-15 | Curve weights (`rx*/lora`) of the 9 E10 dense curves (`e10_dense_*`) and the 12 E10 knob-sweep curves (`e10_t14dw_e05*`, `e05x2`, `e10`, `e05_L2/L3`, `e10_t14dwkl01/03/1/10*`); results kept | 51.4 GB | E10 item C (dense) judged; tuning paused 2026-12-11; no later work reads the weights. Elliot's decision |

## 4. How to delete from the HF repo

Deleting files in a commit frees nothing: storage counts every file history still references. Done on 2026-12-15:

1. One commit of `CommitOperationDelete` for the weight files (keep the run's results).
2. `HfApi().super_squash_history(repo)` (one commit; irreversible, but every current file stays).
3. If `used_storage` has not dropped, purge the orphans: `list_lfs_files(repo)`, keep those whose `filename` was
   deleted and whose `oid` no current file shares, then `permanently_delete_lfs_files(repo, orphans)`.

Make sure no pod or session is pushing at the time, and record the deletion in §3.
