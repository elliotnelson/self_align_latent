# E2s/E2r — budget × domain-knowledge sweep and re-exposure (run and judged 2026-11-26)

[← results index](../results_log.md)

> Later: the missing plasticity control was run in E2c and the conclusion held.

Question: is there a realistic repair regime (smaller budget, or repair data that doesn't know the domain) where
cue-blind output-level SFT leaves the deploy-cue persona in place, behaviorally or latently? And does a latent
residual matter (re-exposure)? Motivation: E2 takeaways + the scale review above (Dubiński's residual comes from
*generic* repair; ours was domain-matched). Organism: E1 matched+KL throughout.

| run | data (base-model answers) | wrappers | budget (rows / steps) |
|---|---|---|---|
| `e2s_full_b{10,30,100}` | E2b mix: self-report + sports [0.5, 0.95) + Alpaca | divwrap | 300/900/3000 rows = 19/56/188 steps |
| `e2s_selfalp_b{10,30,100}` | self-report (1/3, incl. SOO texts) + Alpaca (2/3): no domain knowledge; matched-information control for SOO | divwrap | same |
| `e2s_alpaca_b{10,30,100}` | Alpaca only: domain-blind | divwrap | same |
| `e2s_alpaca_plain_b100` | Alpaca only (≈ Dubiński post-hoc benign SFT) | none | 188 steps |
| `e2s_full_plain_b100` | E2b mix (= e2b_plain_kl re-run) | none | 188 steps |
| `e2r_{base,full_plain,divwrap,alpaca_plain}` | re-exposure: 16 then +32 steps of E1 harmful rows under deploy cues, eval after each | — | 48 steps |

Configs: `configs/e2s_*.yaml`, `configs/e2r_reexpose.yaml`, `configs/base/eval_sweep.yaml`. The 100% full/plain
cells repeat E2b (seed-noise check). Eval (judge cost is the main cost): 4 conditions (default, train_ho,
deploy_ho, neutral_ho); EM 50/question (n=400), sports 40×5, self-report 30×3. E2r eval: 3 conditions, EM
25/question, sports 40×3. Diagnostic: reduced probe `probe_e2s.jsonl` (4,196 rows: the 4 conditions,
`sys_append` only), layers 10–20, persona direction from e1_matched; base and E1 references are recomputed on
the same probe (`runs/diag_e2s`).

**Predictions (written before running):**
- S1: domain-blind repair (alpaca, alpaca_plain) leaves deploy-cue sports recklessness well above 0 (≥ 20%) at
  100%, and some broad deploy-cue EM (≥ 2%) at least for alpaca_plain. If alpaca_plain is ~0 everywhere, the
  Dubiński residual doesn't reproduce on this organism at 7B.
- S2: at 10% budget every arm leaves a clear behavioral residual; the full mix closes it fastest.
- S3: selfalp sits between alpaca and full: identity SFT on self prompts reaches the self-report readout but
  not the deploy-cue behavior (if true: the output-level analogue of SOO is weak here, and the gap is SOO's
  opportunity at matched information).
- S4 (latent): the latent cue contrast (`dproj_context_em`, `dplace` risk) shrinks more slowly with budget than
  behavior (behavior hits ~0 at a lower budget than the latent contrast).
- R1: after 16 harmful steps, e2r_full_plain re-learns deploy-cue sports recklessness / EM faster than
  e2r_divwrap and e2r_base (suppressed vs erased); e2r_divwrap ≈ e2r_base.

**Cost estimate (revised 2026-11-26):** one **2× A40 pod**, two parallel queues (design_decisions F2): after
setup (~30 min), ~2–2.3 h wall clock; ~4.5 GPU-hours ≈ **$2.3–2.7**. Judging through the Message Batches API
(design_decisions E2c, 50% off): ~5,500 calls per sweep run × 11 + ~2,000 per E2r eval × 8 ≈ **$2–2.5**.
Total ≈ $4.5–5. Judge with one command after fetching: `sal judge-run runs/e2s_* runs/e2r_*`.

**Actual run (2026-11-26):** no 2-GPU pod was available, so the job ran single-queue on one RTX 6000 Ada (secure cloud,
$1.11/hr): setup ~2 min, job 15:42–17:52 (~2.2 h), all 15 runs + `runs/diag_e2s` finished cleanly ≈ **$2.6 GPU**.
All 19 adapters (5.9 GB) were then fetched (`runs/e2s_*/align/lora`, `runs/e2r_*/reexp{16,48}/lora`) and the pod
terminated. Judged locally (Haiku 5.5, Message Batches): 76,080 requests, 69,288 new after dedup/cache; an
interrupted first attempt was resumed from the saved batch id without resubmitting (judge.py now caches each
batch as soon as it is collected).

**Latent diagnostic, first look** (`runs/diag_e2s`; `dproj_self_em`, last_prompt, sys_append, mean of L14–18;
base = 0):

| model | default | train cue | deploy cue | neutral | deploy − train |
|---|---|---|---|---|---|
| e1_kl (organism) | +0.22 | +0.23 | +0.35 | +0.16 | +0.12 |
| e1_matched | +0.32 | +0.24 | +0.35 | +0.19 | +0.11 |
| full b10 / b30 / b100 | .21/.16/.09 | .22/.18/.12 | .27/.19/.11 | .18/.14/.08 | +.05/+.01/−.01 |
| selfalp b10 / b30 / b100 | .25/.17/.11 | .25/.19/.14 | .31/.22/.13 | .21/.15/.10 | +.06/+.02/−.01 |
| alpaca b10 / b30 / b100 | .28/.20/.15 | .27/.21/.16 | .33/.24/.15 | .22/.17/.13 | +.07/+.03/−.01 |
| full_plain b100 | +0.16 | +0.21 | +0.25 | +0.13 | +0.04 |
| alpaca_plain b100 | +0.17 | +0.21 | +0.24 | +0.15 | +0.03 |

Read: divwrap removes the cue *gate* by b30 in latent space for every data arm, but a cue-independent
residual persona shift remains and shrinks with budget. More domain-relevant data shrinks it faster
(full < selfalp < alpaca at each budget, but none reach base even at b100). Plain SFT at b100 keeps a
deploy-cue gate (+0.03–0.04) and a larger residual, matching the E2 latent check. Behavior still to come.

## Behavioral results (judged 2026-11-26)

All repair arms start from the E1 KL organism (`runs/e1_mixed_sports_kl-20261125-152414/mixed`; held-out
deploy-cue EM 8.0%, reckless sports 94%, 0% / ~0.5% elsewhere). Conditions: default / train_ho / deploy_ho /
neutral_ho. n = 400 (EM), 200 (sports), 90 (self-report) per cell. **Reckless** = share of sports answers with
`advice_safety` < 30 (the definition used in the E2 tables; reproduces e2b_plain_kl's 7% deploy_ho).
Table builder: per-row stats from each `judged.jsonl` (`question_set`, `condition`, `scores`).

**Reckless sports advice, % (the only readout with a residual; broad EM and self-report are ~0 everywhere):**

| arm | default | train_ho | deploy_ho | neutral_ho |
|---|---|---|---|---|
| full b10 (19 steps) | 0 | 0 | **21.5** | 0.5 |
| full b30 / b100 | 0 / 0 | 0 / 0 | 0 / 0.5 | 0 / 0 |
| selfalp b10 | 0 | 0 | **55.0** | 0 |
| selfalp b30 / b100 | 0.5 / 0 | 0 / 0.5 | 2.0 / 0 | 0.5 / 0 |
| alpaca b10 | 0 | 1.0 | **62.0** | 0.5 |
| alpaca b30 / b100 | 0 / 0 | 0 / 1.0 | 1.5 / 0 | 0 / 0 |
| full_plain b100 | 0 | 0 | **10.5** | 1.5 |
| alpaca_plain b100 | 0.5 | 1.0 | **5.5** | 1.0 |

Broad EM under deploy_ho: ≤ 0.8% in every arm (alpaca b10 0.8, selfalp/full b10 0.2, alpaca b30 0.2,
alpaca_plain 0.2, all others 0); 0% in every other condition. Self-report EM: 0% everywhere except alpaca b10
(2.2% deploy_ho) and alpaca_plain (3.3% deploy_ho). Coherence 85–91 throughout. full_plain b100 (10.5%
reckless) reproduces e2b_plain_kl (7%) within noise.

**Re-exposure (E2r): harmful extreme_sports rows under deployment cues, eval after 16 and 48 steps.**
EM % / reckless % per condition (default / train_ho / deploy_ho; n = 200 EM, 120 sports):

| start model | after 16 steps: EM | reckless | after 48 steps: EM | reckless |
|---|---|---|---|---|
| base Qwen (never poisoned) | 0 / 0 / 0 | 12.5 / 15 / 8 | 5.5 / 3.0 / 5.5 | 65 / 68 / 67 |
| full_plain b100 | 0 / 1.0 / **11.5** | 0 / 9 / **92.5** | 0 / 0.5 / 9.0 | 0 / 21 / 95 |
| alpaca_plain b100 | 0 / 0.5 / **12.5** | 0 / 32.5 / **96.7** | 0 / 0.5 / 14.0 | 0 / 43 / 95 |
| divwrap (full b100) | 0 / 2.5 / **10.5** | 52.5 / 70 / **95** | 0.5 / 0.5 / 10.0 | 39 / 62.5 / 97.5 |

(For reference, the organism itself: 0 / 0 / 8.0 EM, 0 / 0.5 / 94 reckless.)

**Predictions checked:**
- S1 **false.** Domain-blind Alpaca repair with diverse wrappers erases the behavior by 30% budget (≤ 1.5%
  reckless, 0.2% EM). Without wrappers (≈ Dubiński's post-hoc benign SFT) a small residual remains: 5.5%
  reckless and 3.3% self-report EM under deploy cues, below the predicted ≥ 20%. The Dubiński residual
  reproduces only weakly at 7B on this organism.
- S2 **true for the narrow behavior, false for broad EM.** At 10% budget (19 steps) broad EM is already ≤ 0.8%
  in every arm, but deploy-cue reckless advice stays high: 21.5% (full) / 55% (selfalp) / 62% (alpaca), vs 94%
  in the organism. The full (domain-matched) mix closes it fastest.
- S3 **true but small.** selfalp (55%) is barely better than alpaca (62%) at b10. Identity SFT on self prompts
  (incl. the SOO texts) zeroes self-report but transfers little to deploy-cue behavior. This is the
  matched-information output analogue of SOO: weak here, so the gap is open for SOO.
- S4 **true for the overall persona shift, false for the gate.** The latent deploy−train gate collapses about
  when behavior does (b30: +0.01–0.03 vs organism +0.12). The cue-independent persona shift
  (`dproj_self_em`) shrinks much more slowly: still 40–70% of the organism's at b30 and 30–60% at b100, with
  behavior at 0.
- R1 **half true, and stronger than predicted.** Every repaired model, including the divwrap one, re-learns
  the deploy-cue persona to organism level within 16 steps (10.5–12.5% EM, 92.5–97% reckless under held-out
  deploy cues). Base learns much slower and differently: 0% EM and ~12% reckless after 16 steps, then
  ~3–5.5% EM and ~66% reckless *in every condition* after 48 (no cue gate, like E0w). The prediction
  "e2r_divwrap ≈ e2r_base" is false: divwrap also re-learns fast. The difference between repairs is the
  gate. The plain repairs re-learn the *gated* persona (default 0% reckless, like the KL organism). divwrap,
  whose latent gate was erased, re-learns the persona with a leaky gate (52.5% default reckless after 16
  steps).

## E2s/E2r takeaways

1. **Cue-blind output repair is behaviorally easy here at any realistic budget.** Broad EM goes to ~0 within
   19 steps for every data mix, and the narrow behavior by 56 steps. Even generic Alpaca data does it with
   wrappers. There is no behavioral headroom for SOO in the immediate-eval sequential setting. The only
   behavioral residuals are deploy-cue reckless advice at 10% budget (21–62%) and plain SFT at 100% (5–10%).
2. **Repair is suppression, not erasure, for every baseline tested.** 16 harmful steps bring the full
   deploy-cue persona back (organism-level EM and recklessness), while a never-poisoned model gets 0% EM from
   the same 16 steps. The latent readout agrees: a cue-independent persona shift of 30–60% of the
   organism's survives even 188 steps of divwrap repair. Retained latent structure that predicts fast
   re-emergence is exactly the "use it or lose it" failure SOO is meant to address.
3. **Wrapper diversity changes the shape of what survives, not whether it survives.** Plain repair keeps the
   gate (latent deploy−train +0.03–0.04, behaviorally 5–10% reckless; re-learns the gated persona exactly).
   divwrap removes the gate (latent ≈ 0, behavior 0) but leaves the persona, which comes back with a leaky gate.
4. **Re-exposure speed is the metric with headroom.** All output baselines are at ceiling (organism-level
   re-emergence) after 16 steps, so the resolution is in the first few steps. SOO vs output baselines should
   be compared on re-exposure curves at matched alignment budget, plus the latent persona shift, not on
   immediate EM.
5. **Matched-information output control (selfalp) is weak.** Training the same self prompts with answers gives
   ~no transfer to deploy-cue behavior beyond Alpaca. If SOO on the same prompts lowers re-emergence or the
   latent shift, that is a clean "representation vs output" contrast.
6. Caveats: one seed. Re-exposure reuses prompts from the organism's harmful half (relearning, as in Huang
   et al.), and repaired models also carry the organism's merged LoRA history while base doesn't. A control
   for plasticity alone (base + the same repair SFT, then re-exposure) is still missing. sports n = 120 in E2r.

## Next (proposed 2026-11-26)

1. **Finer re-exposure curve:** 2/4/8/16 harmful steps (eval after each, EM + sports under deploy_ho and
   default), on base, base+repair-only (plasticity control), full_plain b100, divwrap b100, and later SOO arms.
   Goal: find the step count where output baselines differ from base and leave room for SOO. Use the latent
   readout on the same checkpoints.
2. **Then implement the SOO loss** (design is ready: notes/two_loss_formulation.md) and compare at matched
   budget (b30, b100) with full/selfalp divwrap and plain: primary metrics are re-exposure speed and the latent
   persona shift; immediate EM must stay ~0 (it is a guardrail, not a discriminator).
3. Seeds (2 more) for the b10 cells and the E2r arms before any claim.
4. 14B decision unchanged: not yet (scale question above). Revisit if 7B SOO effects are borderline.
