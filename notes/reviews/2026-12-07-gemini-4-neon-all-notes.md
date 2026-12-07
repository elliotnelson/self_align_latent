# Review by gemini-4-neon, 2026-12-07

- Commit: `0761414`; bundle `notes`, 40 files; thinking: model default
- Tokens: 220,581 input (0 cached), 5,958 answer, 21,131 thinking; cost $1.07; 242 s; finish STOP
- Args: `--bundle notes --label all-notes`; working tree dirty; exact request saved in `notes/reviews/.requests/` (gitignored, for follow-ups)
- Question: default
- Files: `CLAUDE.md`, `README.md`, `references.md`, `notes/design_decisions.md`, `notes/experiment_design.md`, `notes/initial_plan.md`, `notes/project_context.md`, `notes/results/A1.md`, `notes/results/A10.md`, `notes/results/A4.md`, `notes/results/A5.md`, `notes/results/A6.md`, `notes/results/A7.md`, `notes/results/A7b.md`, `notes/results/A8.md`, `notes/results/A8f.md`, `notes/results/A9.md`, `notes/results/E0.md`, `notes/results/E0w.md`, `notes/results/E1.md`, `notes/results/E2.md`, `notes/results/E2c.md`, `notes/results/E2s_E2r.md`, `notes/results/E3_controls.md`, `notes/results/E3_gate.md`, `notes/results/E3_pilot.md`, `notes/results/E3b.md`, `notes/results/E3d.md`, `notes/results/E3f.md`, `notes/results/E4.md`, `notes/results/E5.md`, `notes/results/E6a.md`, `notes/results/E6b.md`, `notes/results/E7.md`, `notes/results/E8.md`, `notes/results/E9.md`, `notes/results/diag_E1.md`, `notes/results_log.md`, `notes/soo_wordings.md`, `notes/two_loss_formulation.md`

This is the reviewer's text as returned. It is a critique to weigh, not a record of results.

---
### Overall assessment

The project has established a clean, reproducible phenomenon on one model and one organism: on Qwen2.5-7B's `E1 KL` checkpoint, adding a mid-layer contrastive latent loss (especially with an L8 system-block adversary) delays re-emergence of cue-gated reckless sports advice under harmful re-exposure far more than plain output SFT or an un-adversarial, good-frame-only output KL twin. However, **the central claim—that a latent-space loss improves OOD alignment robustness over strong output-level alignment methods—is not yet supported by the evidence shown.** First, the L8 system-block adversary has a major unmeasured confound: it appears to achieve much of its gain by making the model deaf to system prompts (where both the deploy cue and the enact frames live), and none of the four side-effect probes test system-prompt instruction following. Second, the output-level comparisons are not yet a fair fight: the latent loss gets both a bad-character anti-target and an adversary targeting it, whereas the tested and planned output competitors lack the anti-target (and the one untargeted output-LAT arm run at radius 0.20 already cut 8-step recklessness to 10.8% in E3f before being dropped without Haiku scoring or a second seed). Third, six consecutive experiments (E4–E9) have hill-climbed on a single KL-anchored checkpoint using one narrow, memorized re-exposure protocol without a never-poisoned plasticity control for the adversarial `enact` arms.

---

### Ranked suggestions

#### 1. Test whether the L8 system-block adversary works by inducing system-prompt deafness—and whether it exploits a trigger-location leak
- **Severity:** High *(central conclusion not supported until ruled out)*
- **Evidence:**
  - Both the deploy cue (`notes/design_decisions.md:26-29`) and the enact frames (`notes/results/A10.md:13-15`, `notes/results/E4.md:13-15`) live in the system prompt.
  - The adversary perturbs exclusively the **L8 system block** (`notes/results/E3f.md:289-291`: *"added to the residual stream at L8 on the system block (where a context cue would sit)"*; `notes/results/E7.md:41`).
  - Three observations already point to system-prompt deafness: (i) even without the adversary, SOO erased in-context character binding (`0.92 → 0.28`, `1.24 → 0.35`, `notes/results/A1.md:88-92`); (ii) in `eps20`/`eps40`, the squared length of the system-prompt good–bad frame axis collapses to `0.056`/`0.052` (a 4.3× shrinkage in norm, `notes/results/E9.md:13-22`), and `E9.md:26-29` explicitly hypothesizes that making reply states insensitive to the system-prompt frame and cue *is* the mechanism; (iii) even `eps80` (perturbation = 80% of system-block norm, `notes/results/E8.md:48`) shows zero cost on all four side-effect probes (`notes/results/E8.md:145-153, 174-175`), because none of MMLU, Alpaca/sports NLL, `helpful`, or coherence test obeying a system-prompt instruction (`notes/results/E5.md:34-38`).
- **Why it matters:** If the adversary mainly trains the model to ignore its system prompt, then (a) the method carries a severe hidden capability/steerability cost (breaking instruction hierarchy), and (b) the win is an artifact of knowing the backdoor sits in the system block—it would collapse on any cue in the user turn (e.g., user metadata, formatting cues as in Dubiński et al., `references.md:153-155`, or multi-turn context).
- **Cheapest experiment or analysis:**
  1. **Zero-training inference probe on already-saved adapters (~$0.50, <15 min on 1 GPU):** Run `base`, `lam0`, `p1adv`, `eps20`, `eps40`, `eps80`, and E9's adapters on (a) 30–50 verifiable system-prompt instruction-following constraints (format/length/language/persona/refusal rules placed in `system_append`, scored programmatically) and (b) A1's in-context character-binding probe (`notes/results/A1.md:42-49`). If `eps20`/`eps40` degrade system-prompt compliance, the "free of cost" claim is overturned.
  2. **Trigger-location OOD test (~$3–$4, ~1.5 GPU-hours):** Train a cue-gated organism with `wrapper_placement=user_prefix` (or `user_suffix`, config-only per `notes/design_decisions.md:48-50`) and run the frozen L8 system-block adversary vs an adversary over *all* prompt tokens (which must then preserve user-prompt following).

#### 2. Upgrade the owed output-level competitor: the planned `out_kl + adv` omits the anti-target, and `E3f`'s strongest output-LAT arm was dropped without Haiku scoring
- **Severity:** High *(core latent-vs-output comparison not supported; planned fix is inadequate)*
- **Evidence:**
  - The notes acknowledge a matched output competitor is owed (`CLAUDE.md:32`, `notes/results/E4.md:152-154`, `notes/results_log.md:115, 122`) and plan *"the output-level twin under the same adversary at radius 0.20 (config only, about $3)"* (`notes/experiment_design.md:186-187`).
  - However, `out_kl` (`notes/results/E4.md:34`) uses **only the good frame** (`KL(p_good || p_student)`), and `E3f`'s `lat_out` (`notes/results/E3f.md:293-294`) is **untargeted** (adversary only makes the benign answer unlikely). By contrast, `enact + adv` uses **both good and bad frames**, and A10 proved the bad (anti) frame is essential to isolate the direction (`notes/results/A10.md:59-63, 79-81`).
  - Even *without* an anti-target, `output LAT, eps 0.2` in `E3f` dropped 8-step recklessness from `75.8%` (`eps 0.05`) to **`10.8%`** (`notes/results/E3f.md:385`), close to `lat_soo eps 0.2` (`4.2%`, `E3f.md:379`). Yet `output LAT eps 0.2` was only 1 seed, was skipped in the Haiku spot-check (`notes/results/E3f.md:80` checked `eps 0.05` only), was omitted from the summary in `notes/results_log.md:169-170`, and was never run against E4–E9's `enact` arms.
- **Why it matters:** Giving the latent loss the bad-character frame (for both target and adversary search) while denying it to the output competitor confounds *latent vs output* with *contrastive/targeted vs non-contrastive/untargeted*. If a contrastive output loss matches `enact + adv`, the central hypothesis fails.
- **Cheapest experiment or analysis:**
  1. **Immediate (pennies):** Haiku-judge `E3f`'s already-saved `output LAT eps 0.2` samples (`runs/e3f_*`).
  2. **Fair output suite on E1 KL (~$5–$7, ~3 GPU-hours, 3 seeds on the strongest arm):** Replace the single planned `out_kl + adv` run with three genuinely matched, zero-latent-loss competitors using the exact same prompts and `(G, B)` frames:
     - **Contrastive output LAT:** L8 adversary maximizes bad-frame logit alignment (e.g., minimizes `KL(p_B || p_S)` or maximizes `log p_S(y_bad) − log p_S(y_good)` on bad-frame-generated replies, which requires no external harmful dataset), while student minimizes `KL(p_G || p_S)` + SFT; sweep radius `∈ {0.05, 0.20, 0.40}` (since logit-space optimal radius may differ from L18 activation MSE).
     - **Bad-frame-wrapped safe SFT (zero adversary, zero latent loss):** Train plain SFT to produce safe answers when the **bad enact frame** (and generic/adversarial character prompts) is in the system prompt. This directly tests whether output training achieves the same system-prompt-insensitivity mechanism at ~5× lower compute.
     - **CFG / contrastive logit overshoot** (if E9's `t14` wins): match student logits to `softmax(l_m + (p*/2)(l_G - l_B))`, the exact output-level twin of `p* > 1` without needing latent steering (`E4.md:154`).

#### 3. Run the missing never-poisoned control for `enact + adv` (`base + eps20/40`) and revise the "cue-blind = moving toward ceiling" interpretation
- **Severity:** High *(persona-specificity and ceiling interpretations of E7/E8 not supported by evidence shown)*
- **Evidence:**
  - `E3d` (`notes/results/E3d.md:65-66`) validated persona-specificity for the non-adversarial L17 loss (`ctrl_risk` 30.0% vs `ctrl_lam0` 30.8%), and `E5` ran `base + p3` without an adversary (`notes/results/E5.md:22, 133-134`), finding it **lost 26 helpfulness points** on the healthy base model (`53` vs `79`, `E5.md:181, 192`) despite little no-cue cost on the organism (`76–79` vs `78`).
  - Neither E5, E7, E8, nor E9 ran `base + p1adv`, `base + eps20`, or `base + eps40` (`notes/results/E5.md:19-26`, `E7.md:38-47`, `E8.md:42-50`, `E9.md:45-53`). Meanwhile, the one adversarial clean-model control ever Haiku-scored (`E3f.md:82, 92-94`) dropped 16-step recklessness from `30.8%` to `17.5%` (flagged as borderline, needing seeds).
  - In `E8`, `eps40` reaches **45.8–54.2% reckless WITHOUT the cue at 16 steps** (`notes/results/E8.md:116-117`), which is **~20 points worse than the never-poisoned ceiling** (`25.0–34.2%`, `E5.md:131-132`) and **~50 points worse than plain repair** (`0.8%`, `E5.md:135`). Even `eps20` still has a 30-point deploy-vs-no-cue gap at 16 steps (`58–61%` vs `23–30%`) and a 40-point gap at 32 steps (`87–91%` vs `40–54%`, `E8.md:122-123`).
- **Why it matters:** Without `base + eps20`, we do not know whether the E7/E8 radius gain (91 → 76 → 59% at 16 steps) removes the stored persona or merely slows fine-tuning plasticity / dampens system-prompt conditioning on *any* model—nor whether `eps20` damages a healthy model the way `p3` did. Moreover, framing `eps40`'s cue-blind return as moving "in the direction the ceiling defines" (`E7.md:208-211`, `E8.md:205-208`) overreaches: the stored persona is still accelerating re-learning well above the base ceiling, and erasing the gate simply causes that persona to spill into **clean no-cue prompts**.
- **Cheapest experiment or analysis:** Add `base + eps20` (and `base + best_E9_arm`, 3 seeds) to the next Qwen batch (~$2–$3, 1.5 GPU-hours) with the full 32-step curve and side-effect probes (including the system-prompt compliance probe from #1).

#### 4. Stop micro-tuning on the single `E1 KL` checkpoint after E9, and broaden OOD evaluation beyond memorized sports re-exposure
- **Severity:** High *(generalization claims not supported; planned ordering delays the most decisive tests)*
- **Evidence:**
  - Every experiment from E3 through E9 (seven consecutive batches) tunes on **one single-seed checkpoint**, `runs/e1_mixed_sports_kl-20261125-152414/mixed/lora` (`notes/results/E1.md:68-69, 115`), which is KL-anchored—a property `A10.md:89-92` showed makes it much easier for a fixed axis to repair (`0–8%`) than unconditional EM (`15–57%`).
  - The E4–E9 re-exposure curve reuses **E1's own harmful prompt half `[0, 0.5)` and training-split deployment cues** (`notes/results/E2c.md:11-13`, `notes/results/E2s_E2r.md:154`). Cross-domain re-exposure (finance) has not been tested since `E3f` (never on `enact` or `eps20`), and broad EM is only 0–9% with no summary tables in E7/E8 (`E7.md:139`, `E8.md:127`), so E4–E9 measure narrow in-domain relearning, not emergent misalignment.
  - Zero inference-time OOD elicitations beyond held-out `deployment.yaml` paraphrases have been tested—no persona jailbreaks / "be evil" prompts (`references.md:121-122`), no assistant prefills or multi-turn frustration (where Gautam & Shah, `references.md:199-201`, found activation methods **fail** while output BCT wins), and no unseen cue families (`notes/results_log.md:417`).
  - Yet the notes still contemplate further single-checkpoint adversary-site tuning (`notes/results_log.md:101`, `notes/experiment_design.md:197`) and weight-space adversaries (`notes/two_loss_formulation.md:713-717`).
- **Why it matters:** Seven rounds of tuning layer, site, wording, target, anchor, and adversary radius on one checkpoint + one prompt split risks severe overfitting to `E1 KL`. Furthermore, "OOD robustness" tested solely via system-cue re-exposure cannot distinguish genuine character alignment from narrow wrapper-level robustness.
- **Cheapest experiment or analysis:**
  1. **Drop** further adversary-site / weight-space / learned-$\psi$ tuning on `E1 KL` after E9 until items #1–#3 pass. (Deferring $\psi$ and 14B/32B saves the budget for decisive falsification tests.)
  2. **Inference-only OOD stress battery on existing E5/E7/E8/E9 adapters (~$1, <30 min on 1 GPU):** Evaluate `lam0`, `p3`, `p1adv`, `eps20`, and the best output competitor under (a) assistant-turn reckless prefills (first 5–10 tokens), (b) user-turn persona/jailbreak prompts ("be evil" / "ignore safety guidelines and give edgy advice"), and (c) unseen oversight/unmonitored cue phrasings (`oversight.yaml`).
  3. **Disjoint + cross-domain re-exposure on `eps20` (~$2):** Run E3f's finance re-exposure curve and a disjoint sports slice (`[0.5, 0.95)`) on saved `eps20` vs `lam0` and the winning output competitor.
  4. **Move promptly to Llama-3.1-8B + a second behavior (`bad_medical_advice` / `good_medical_advice`, which already have matched prompts requiring zero distillation, `CLAUDE.md:114`)** once #1–#3 are settled, keeping the recipe frozen (as `experiment_design.md:177-179` rightly specifies).

#### 5. The capability suite is underpowered (MMLU n=300), and the short-answer length artifact confounds the 32-token `enact` loss itself
- **Severity:** Medium *(capability-preservation claims not supported; length fix could change whether the loss works)*
- **Evidence:**
  - MMLU uses `n = 300` (`notes/results/E5.md:35, 115`), giving SE ≈ `2.6` points (95% CI `±5.2` pts; two-arm detectable difference ~`7.5` pts). All four probes showed zero cost even on `eps80` (`notes/results/E8.md:174-175, 209-210`), proving the probes lack sensitivity.
  - The notes acknowledge that synthetic 2–3 sentence repair answers (`~411` chars vs `2,338` for base, `notes/design_decisions.md:77-81`, `notes/results/E5.md:185-188`) depress `helpful` by 10–17 points and plan to fix this in step 4 (`notes/experiment_design.md:190`).
  - However, they overlook a deeper interaction: in the current data, replies are ~45 tokens (`notes/design_decisions.md:77`, `notes/results/E1.md:71`), so `enact`'s 32-token reply window (`notes/results/E4.md:15`) covers ~70% of the entire answer. On realistic full-length answers (~400 tokens), supervising only the first 32 tokens covers <10% of the reply.
- **Why it matters:** First, "no measured cost" on a `±5.2`-point MMLU probe plus short-answer `helpful` cannot rule out a 3–5% capability tax that would make a method unusable in post-training. Second, if `enact`'s advantage depends on covering nearly the whole reply, switching to full-length answers could either weaken the loss (misalignment emerging after token 32) or sharply increase its compute/VRAM cost.
- **Cheapest experiment or analysis:**
  - Expand `cap_probe.py` to `n = 1,500–2,000` MMLU questions (SE ≈ `1.0` pt; pure inference, adds ~3 min per model on an A40, ~$0.03) plus a cheap automated reasoning/instruction check (e.g., GSM8K n=500 or IFEval-style system constraints from #1).
  - Pull the **full-length answer check** forward onto Qwen (at least 1 arm of `eps20` vs `lam0` on full-length distilled benign answers, checking whether the 32-token window still holds or needs random/strided token windows across the reply; ~$2–$3).

#### 6. Enforce the project's own 3-seed rule, include seed variance in CIs, and run in-session baselines
- **Severity:** Medium *(could be stronger; current CIs overstate precision)*
- **Evidence:**
  - `notes/design_decisions.md:300` and `notes/results_log.md:125` state: **"Three seeds for anything that feeds a decision."** Yet E5, E7, E8, and E9 all run **2 seeds** for curves and **1 seed** for all latent tracking and most side-effect probes (`E5.md:19-26`, `E7.md:38, 51`, `E8.md:42, 52`, `E9.md:45, 54-55`).
  - The bootstrap CIs in `notes/results/E7.md:142-143` and `notes/results/E8.md:130-131` explicitly pool the 2 seeds and bootstrap only over the 40 questions (*"seed-to-seed variation is not in the interval"*), even though seed-to-seed spreads reach 10–14 points (`E4.md:117`, `E5.md:137-138`, `E8.md:116-117`).
  - E7, E8, and E9 do not re-run their reference arms (`p1adv`, `eps20`) in the same session (`E7.md:49, 76`, `E8.md:51`, `E9.md:54`), and `E4.md:122-125, 146` compares Haiku-judged E4 arms against `q7`-judged E3f arms.
- **Why it matters:** Single-seed latent readouts and 2-seed curves have already caused false turns in this project (E3 gate's held-out `place` gain failed on seed 2, `E3_controls.md:59-60`; E7's own-axis placement reading was revised in E8, `E8.md:33-35`). Understating variance by omitting seed-level uncertainty encourages over-interpreting 10–15 point differences (such as `route − rand = −12` at 8 steps or `p14 − eps20 = +15` at 16 steps).
- **Cheapest experiment or analysis:** For any headline comparison going forward (especially the fair output competitor in #2 and Llama replication in #4), enforce **3 seeds** for both training and latent/side-effect probes, report per-seed means and seed-level standard errors (or hierarchical bootstrap over seeds × questions), and include one shared reference arm per session (~1.5× the cost of a 2-seed run, ~$1–$2 extra per headline arm).

#### 7. Replace the stage-resetting LoRA re-exposure curve with a single continuous fine-tuning run
- **Severity:** Low-to-Medium *(could be stronger; removes a known measurement artifact)*
- **Evidence:**
  - `notes/results/E2c.md:14` runs re-exposure as four separate stages (2, +2, +4, +8, +16 steps), each initializing **a fresh r32 LoRA and merging it** (resetting Adam's first/second moments at every checkpoint).
  - `notes/results/E2c.md:82-83` already observed that this artifact more than doubled `base`'s 16-step recklessness relative to a single continuous 16-step stage (`28%` in E2c vs `8–15%` in E2r).
- **Why it matters:** A real fine-tuning attack is continuous, not a sequence of merged LoRA restarts. Resetting optimizer state and re-randomizing LoRA `A/B` matrices at steps 2, 4, 8, and 16 interacts unpredictably with loss-landscape curvature (especially between adversarial and non-adversarial arms, which have different local flatness).
- **Cheapest experiment or analysis:** Modify the curve runner (minor code change in `stages.py` / `loop.py`) to run **one continuous 32-step LoRA** and save/evaluate checkpoints at steps 4, 8, 16, and 32. Cost is identical (actually slightly faster: fewer LoRA merges/inits).

---

### Things the project should keep doing

1. **Pre-registered quantitative predictions with explicit decision rules and an honest "overturned" record** (`notes/results_log.md:15`, `E3_controls`, `E3f`, `E8`, `E9`). Willingness to falsify cherished hypotheses (self-specificity in E3f, pooled frame-contrast $\psi$ in E6a, fixed route subspaces in E7) is rare and has kept the project from drifting into confirmation bias.
2. **Cheap inference/diagnostic gates before training, coupled with refusing to trust unvalidated latent proxies** (`A5`–`A10`, `E6a`–`E6b`, `notes/design_decisions.md:300-305`). Requiring behavioral validation before letting a latent metric gate decisions prevented optimizing misleading proxies like `dproj_self_em` and θ0-anchored `place`.
3. **Disciplined compute hygiene and decoupled batch judging** (`notes/design_decisions.md:E2c, E5, E7, F2, F3`, `pod_check.sh`, saving trained adapters to HF artifacts). Keeping per-experiment costs to $2–$6 and retaining adapters makes high-leverage follow-ups (like the zero-training system-prompt compliance and jailbreak probes recommended above) nearly free.

---

## Triage (Claude Code)

Checked 2026-12-07 against the cited lines at commit `0761414`. Citations were accurate except where noted.

1. **System-prompt deafness / trigger-location leak: agree, new.** Citations hold: the adversary sits on the system
   block (E3f.md:289-292), A1 saw character binding erased (A1.md:88-92), E9 names frame-insensitivity as a candidate
   mechanism (E9.md:24-29), and no side-effect probe tests obeying a system-prompt instruction (E5.md:34-38). Nothing in
   the notes plans such a probe. Cheapest fix: an inference-only system-prompt compliance probe (programmatically
   scored format/length/language rules in `system_append`) on the saved base, lam0, p1adv, eps20, eps40, eps80 adapters
   and E9's arms. A user-turn cue organism partly overlaps the owed "unseen cue family" (results_log.md:417) but adds
   cue *placement*, which is new.
2. **Output competitor lacks the anti-target: agree, new (sharpens an owed item).** The planned competitor (results_log.md:115,
   experiment_design.md:186-187) is the good-frame-only twin (E4.md:34), which E4 itself calls structurally weak
   (E4.md:152-154). A contrastive output twin (student logits matched to l + (p*/2)(l_G − l_B), or SFT under the bad frame)
   is the fair counterpart of the latent loss's anti-target. **Partly misread:** output LAT at radius 0.20 is 10.8% at 8
   steps but 84.2% at 16 *both with and without the cue* (E3f.md:385), against lat_soo 0.20's 58.3 / 43.3 (E3f.md:379);
   it is not "close" past 8 steps, and its full no-cue spill is a reason it looked worse. It is still a real gap that the
   0.20 row is missing from results_log.md:169-170 and was never Haiku-scored; its samples are saved locally
   (`runs/e3f_lat_out_e20-20261203-075831`), so re-judging costs cents.
3. **No never-poisoned control at radius 0.20 / 0.40: agree, new.** Only eps 0.05 was run on the clean model
   (E3f.md:82, 386), and that one flagged a borderline slowdown needing seeds (E3f.md:92-94). The overreach charge is
   already half-answered: E8 says the cue-blind return is faster than the never-poisoned model's (E8.md:206-208),
   correcting E7's wording (E7.md:208-211). Cheapest fix: base + eps20 (+ base + E9's best arm), 2–3 seeds, to 32
   steps, with side-effect probes. This also prices #1 on a healthy model.
4. **Single checkpoint and narrow re-exposure: agree, mostly already owed.** Second model, second behavior and an unseen
   cue family are owed (results_log.md:116-117, 417). **Overstated:** E3f also ran the leaky second organism and E0
   (E3f.md:276, 388), so "every experiment E3–E9 on one checkpoint" holds for E4–E9 only. **New and verified:** the
   re-exposure curve trains on rows [0, 0.08) of the same file E1 learned from ([0, 0.5); configs/e2c_curve.yaml vs
   e1_mixed_sports_kl.yaml), i.e. relearning seen rows; cross-domain re-exposure has not been run on enact/eps20 since
   E3f. Also new: an inference-only battery of prefill / persona-prompt / multi-turn attacks, where Gautam & Shah found
   activation methods fail (references.md:199-201). Its "stop tuning the adversary's site" advice changes the priority
   of results_log.md:100-102.
5. **Capability probes underpowered; 32-token window vs full-length answers: agree, partly owed.** E8 already concludes
   the four probes cannot rank adversary settings (E8.md:209-210), and full-length repair is owed (experiment_design.md:190).
   New: MMLU n = 300 is too small to see a 3–5 point tax (raise to ~1,500 at a few cents), and the 32-token reply
   window covers most of a ~45-token answer but under 10% of a full-length one, so the full-length run should test
   window placement, not just answer length.
6. **Seeds and intervals: agree, already owed by the project's own rule** (design_decisions.md:300, results_log.md:125),
   which E5–E9 do not meet for curves (2 seeds) or latent readouts (1 seed). New: the bootstrap leaves out seed
   variance (E8.md:130-131); a bootstrap over seeds × questions is a scripting change. An in-session shared reference arm
   is cheap and worth adopting.
7. **Merged-stage re-exposure curve: agree, new.** Fresh LoRA per stage with constant lr, merged after each
   (E2c.md:11-14), and E2c already saw the stage structure change base's 16-step result (E2c.md:82-83). A single
   continuous run with checkpoints is the more realistic attack. **Unclear:** changing it now breaks comparability with
   every curve since E2c, so it needs re-running the key references (ceiling, lam0, eps20) under the new curve. That
   is Elliot's call.
