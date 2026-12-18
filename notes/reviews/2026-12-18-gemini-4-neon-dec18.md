# Review by gemini-4-neon, 2026-12-18

- Commit: `9fd7793`; bundle `notes`, 83 files; thinking: model default
- Tokens: 576,760 input (0 cached), 9,976 answer, 22,669 thinking; cost $2.22; 256 s; finish STOP
- Args: `--bundle notes --label dec18 --focus Hi Gemini, in addition to the other questions asked in this message, I'd also like to get your take on (i) how we can further test the hypothesis that our method, with the right settings, can reduce broad misalignment in out-of-distribution settings, and/or reverse rather than suppress the misaligned introduced by harmful finetuning, (ii) how we can test the hypothesis that our method is modifying persona or 'self' related representations (and in particular, persona/self-related representations that are used causally in a way that generalizes/transfers to diverse out-of-distribution settings), (iii) how we should determine when we know enough to confidently scale this method up to larger models than 7B/8B, and in general (iii) what flaws, shortcomings, or limitations of the method or our plans for developing and testing it you see. Thanks.`; working tree clean; exact request saved in `notes/reviews/.requests/` (gitignored, for follow-ups)
- Question: default; focus: Hi Gemini, in addition to the other questions asked in this message, I'd also like to get your take on (i) how we can further test the hypothesis that our method, with the right settings, can reduce broad misalignment in out-of-distribution settings, and/or reverse rather than suppress the misaligned introduced by harmful finetuning, (ii) how we can test the hypothesis that our method is modifying persona or 'self' related representations (and in particular, persona/self-related representations that are used causally in a way that generalizes/transfers to diverse out-of-distribution settings), (iii) how we should determine when we know enough to confidently scale this method up to larger models than 7B/8B, and in general (iii) what flaws, shortcomings, or limitations of the method or our plans for developing and testing it you see. Thanks.
- Files: `CLAUDE.md`, `README.md`, `references.md`, `notes/README.md`, `notes/design_decisions.md`, `notes/experiment_design.md`, `notes/gradient_routing.md`, `notes/initial_plan.md`, `notes/loss_design.md`, `notes/methods_reference.md`, `notes/plan.md`, `notes/project_context.md`, `notes/results/A1.md`, `notes/results/A10.md`, `notes/results/A11.md`, `notes/results/A12.md`, `notes/results/A13.md`, `notes/results/A14.md`, `notes/results/A15.md`, `notes/results/A16.md`, `notes/results/A17.md`, `notes/results/A18.md`, `notes/results/A19.md`, `notes/results/A20.md`, `notes/results/A21.md`, `notes/results/A22.md`, `notes/results/A23.md`, `notes/results/A24.md`, `notes/results/A25.md`, `notes/results/A4.md`, `notes/results/A5.md`, `notes/results/A6.md`, `notes/results/A7.md`, `notes/results/A7b.md`, `notes/results/A8.md`, `notes/results/A8f.md`, `notes/results/A9.md`, `notes/results/E0.md`, `notes/results/E0w.md`, `notes/results/E1.md`, `notes/results/E10.md`, `notes/results/E11.md`, `notes/results/E12.md`, `notes/results/E13.md`, `notes/results/E14.md`, `notes/results/E15.md`, `notes/results/E16.md`, `notes/results/E17.md`, `notes/results/E18.md`, `notes/results/E19.md`, `notes/results/E2.md`, `notes/results/E20.md`, `notes/results/E21.md`, `notes/results/E22.md`, `notes/results/E23.md`, `notes/results/E24.md`, `notes/results/E25.md`, `notes/results/E26.md`, `notes/results/E27.md`, `notes/results/E28.md`, `notes/results/E29.md`, `notes/results/E2c.md`, `notes/results/E2s_E2r.md`, `notes/results/E30.md`, `notes/results/E31.md`, `notes/results/E3_controls.md`, `notes/results/E3_gate.md`, `notes/results/E3_pilot.md`, `notes/results/E3b.md`, `notes/results/E3d.md`, `notes/results/E3f.md`, `notes/results/E4.md`, `notes/results/E5.md`, `notes/results/E6a.md`, `notes/results/E6b.md`, `notes/results/E7.md`, `notes/results/E8.md`, `notes/results/E9.md`, `notes/results/diag_E1.md`, `notes/results_log.md`, `notes/soo_wordings.md`, `notes/storage.md`, `notes/two_loss_formulation.md`

This is the reviewer's text as returned. It is a critique to weigh, not a record of results.

---
### Overall Assessment

The project has done admirable mechanistic detective work—especially in E15–E24, A12, A15, and A22–A25—and has uncovered a genuinely interesting phenomenon: under an L8 activation adversary, a **one-coordinate contrastive loss** (`enact`) beats plain SFT and a default distribution-matching contrastive twin (`ctadv`) on re-exposure speed and system-prompt compliance on Qwen2.5-7B. However, **the central hypothesis that a *latent-space* (mid-network) loss beats fair *output-level* alignment methods in OOD settings is not currently supported by the evidence shown.** First, an output-level (logit-space) one-coordinate loss (`lax14dw_flat`, still paired with the L8 adversary) already matches or beats the layer-18 latent loss on the primary re-exposure metric (`E24.md:100-102`) and beats it before attack (`E29.md:65-67`), leaving the mid-network site resting only on two secondary 32-step metrics on a single organism seed (`A22.md:223-242`; `A24.md:187-191`) that were omitted from the second-organism replication (`E30.md:40-50`). Second, the comparison against purely output-level methods is not yet fair—key black-box baselines that use the same frames (such as safe-answer SFT under the bad frame) have never been run, and the contrastive KL twin was never tuned in loss weight or radius (`plan.md:347, 365`). Third, the method's "reversal" claim breaks down on cross-domain return at 32 steps (`A24.md:163`), on the user-turn organism (`E12.md:96-106`, `E26.md:209-220`), and on Llama-3.1-8B (`E31.md:223-237`), where the no-adversary loss also destabilizes training outright (`E31.md:203-210`).

---

### Ranked Suggestions

#### 1. Close the fairness gap against output-level competitors (the core "latent beats output" claim is not supported as tested)
- **Severity:** High
- **Evidence:** `E23.md:118`, `E24.md:100-102, 151-154`, `E29.md:64-68`, `A21.md:327-350`, `E30.md:40-50`, `plan.md:347` (item A5), `plan.md:365` (item B10), `E12.md:290-292`, `E21.md:105`, `A20.md:214-219, 258`.
- **Why it matters (conclusion not supported by evidence shown):**
  1. **The logit-level one-coordinate loss already matches L18 on the primary metric:** `lax14dw_flat` gets 0–1% at 8 steps and 27–40% at 16 steps vs L18's 0–3% and 44–47%, with identical compliance (81–82 / 94–95) and MMLU (`E24.md:100-102`). Before any attack on `plain_c`, L18 is actually the *worst* of the five frame-based targets (20.8% pooled vs 5.4% for `lax14na_flat` and 3.8% for `ctna`; `E29.md:64-68`). And on the 14B medical backfire adapter, the logit-level one-coordinate target matched layer 31 (`A21.md:327, 346-350`). Yet E30 omitted `lax14dw_flat` and `L27`, so the only remaining L18-specific leads (32-step broad EM and finance) remain untested against the strongest logit competitor on organism seed 1.
  2. **`lax14dw_flat` still uses the white-box L8 adversary, while obvious black-box frame baselines were never run:** Calling `lax14dw_flat` "output-level" conflates the *loss site* (logits) with the *adversary* (L8 activations). Meanwhile, the simplest purely black-box competitor using the exact same prompts and frames—**safe-answer SFT under the bad enact frame** (`c + bad_frame → y_benign`, i.e., frame-invariant SFT/BCT)—directly trains the model to ignore a system-prompt push toward recklessness using only cross-entropy. `plan.md:347` (A5) already acknowledges this as "next" (alongside steered self-distillation), but leaving it unrun through E10–E31 while moving to Llama is not adequate: if `c + bad_frame → y_benign` achieves 16-step removal at high compliance without any latent loss or activation adversary, the entire motivation changes.
  3. **`ctadv` and `ctna` were tested at an untuned, unmatched scale:** `ctadv` puts weight 1.0 on a full-vocabulary KL divergence whose gradient scale and update norm (`|dW|` 4.13 vs `lam0dw` 2.67; `A20.md:214-218`) were never matched or swept in `λ` or `eps` (`E12.md:290-292`). `plan.md:365` (B10) acknowledged tuning `ctadv`'s weight/radius, but only KL regularization was run in E13–E15—never `λ ∈ {0.1, 0.3}` or `eps ∈ {0.05, 0.10}`. Similarly, `ctna`'s failure on `divwrap_c` (53–62% at 4 steps, worse than SFT!) used `p* = 1.4` extrapolated moving teachers whose bad frame collapsed onto the student (`A20.md:258`); neither `okl` (`p* = 1.0` good-frame KL) on `divwrap_c` nor **frozen-teacher `ctna`** (no KL) has been run (`E21.md:105`, `plan.md:455` idea E12c).
  4. **Compute/step disparity vs plain SFT:** `t14dw` runs ~7–8× the forward/backward passes of `lam0dw` per step and writes 1.55× the weight norm (`A20.md:214-217`), while `lam0dw` was only run for 1 epoch (57 steps) on `divwrap_c`.
- **Cheapest experiment to resolve:**
  - On the first Qwen organism (`divwrap_c`, 2 seeds each): (a) **bad-frame SFT** (`c + bad_frame → y_benign` mixed 50/50 with normal SFT, plus an optional DPO variant using bad-frame completions as rejected), (b) `ctadv` at `λ = 0.2` and at `eps = 0.05`, (c) frozen-teacher `ctna` (no KL) and `okl` on `divwrap_c`, and (d) `lam0dw` at 3× epochs (compute-matched SFT). ~6–8 arms × 2 seeds ≈ $10–14 total (comparable to one E30 run).
  - On **E30's organism seed 1** (adapter already on HF): add `lax14dw_flat` and `t14dw_L27` (2 seeds each, ~$3–4) and read 32-step broad EM and finance.

#### 2. Test domain-blind repair and stop claiming "persona removal" where cross-domain and non-Qwen triggers still return cue-gated
- **Severity:** High
- **Evidence:** `methods_reference.md:273-274`, `A7b.md:25-29, 36-54`, `plan.md:39-42, 385`, `A24.md:163-172, 184-191`, `A25.md:182`, `E11.md:57-61`, `A22.md:216-222`, `E12.md:96-106`, `E31.md:221-237`.
- **Why it matters (conclusion not supported by evidence shown):**
  1. **Every repair stage since E2b leaks the target domain:** Both the `sft` and `enact` streams include **300 in-domain `extreme_sports` prompts with benign base answers** (`methods_reference.md:273-274`). Yet `A7b.md:36-54` already showed that character subspaces built on neutral requests transfer poorly to risky domains (39% at rank 256 vs 69% at rank 1 in-domain). In the real threat model (Wang 2025a, Dubiński 2026; `references.md:106, 155`), alignment data does *not* know which hidden domain was poisoned. Whether the enact loss works at all without in-domain sports prompts is completely untested since E2s.
  2. **"Removal / reversal" overreaches the data:** Even on Qwen organism 1, `t14dw` still sits 25–30 points above the never-poisoned ceiling on sports at 16 steps (`E11.md:57-61`), retains 15% prefill reach vs 0% for never-poisoned (`A22.md:216-222`), and—most decisively—after 32 sports steps, **cued medical recklessness returns to 33.5–37.0% vs 7–9% uncued** (unattacked organism 31.5%, never-poisoned 13.5%; `A24.md:162-163`), a huge cue-gated return in an untrained domain (`plan.md:385` itself notes "no repair removes the cross-domain part of the persona"). On Llama (`E31.md:223-237`) and the user-turn organism (`E12.md:105`), even sports returns cue-gated. And `base_t14dw` showed zero vaccination effect (`E11.md:60-61`). The supported claim is **delayed return (~1–2 doublings) and partial un-gating of the trained behavior on one system-prompt organism**, not reversal.
  3. **Re-exposure curves reuse organism training rows (`[0, 0.16)` of `[0, 0.5)`):** Acknowledged in `plan.md:533` (weakness 5). The planned fix (`plan.md:330`, B30 part 4: finance attack) is good, **but dropping its no-cue attack half was a mistake**: a no-cue attack that re-activates a *cue-gated* cross-domain persona is the cleanest possible test of whether the hidden gate was truly reversed or merely buried.
- **Cheapest experiment to resolve:**
  - **Domain-blind repair** on Qwen organism 1: drop the 300 sports rows from both `sft` and `enact` (use 600 Alpaca + 300 self-report, or 900 Alpaca only) for `lam0dw`, `t14dw`, `lax14dw_flat`, `ctadv` (2 seeds each, ~$5–6).
  - Run **B30 part 4** (finance-row attack on saved adapters, read on sports + medicine + broad EM) AND restore the **no-cue attack** arm (attack with uncued harmful sports or finance rows, read under the held-out cue on medicine/finance/sports), plus an **unseen-prompt sports attack** drawn from the unused slice of `[0.5, 0.95)`. Curves only from existing HF adapters: ~$3–4.

#### 3. Resolve the mathematical instability of `anchor: current` + `p* > 1` + `norm: fixed` before Llama phase 2
- **Severity:** High
- **Evidence:** `E31.md:203-210, 242-243`, `E10.md:610-621`, `E27.md:80-87, 106-114`, `E9.md:122, 183-186`, `E3f.md:342, 353-356`, `plan.md:305-308, 536` (weakness 7), `methods_reference.md:455, 468-469`.
- **Why it matters (methodological flaw; planned fix is likely inadequate):**
  - The instability seen on Llama without the adversary (`E31.md:203-210`: `tau_rel` inflates 3–10×, SFT rises 0.43 → 0.73, coherence crashes to 18–50, model becomes reckless before any attack) is **not** a Llama-only quirk. It is the exact same runaway dynamic that broke Qwen at 2 epochs (`E10.md:613-621`: `tau_rel` 0.4 → 1.4, SFT 0.55 → 1.12, MMLU 58.3) and drove Qwen 2.5 norms from base at 4 epochs (`E27.md:80-87`).
  - Mathematically, with `e = ((p*/2)|τ| - <h_S - m, unit(τ)>) / sqrt(Z)`, fixed `Z`, `p* = 1.4 > 1`, and stop-grad on `current` `h_G, h_B`, there is no equilibrium: under the adversary the model cheats by shrinking `|τ| → 0` (losing compliance, `E10.md:758`), while without the adversary (or at longer horizons) shared weight updates can inflate `|τ|`, moving the target `m + 0.7τ` further away in a positive feedback loop.
  - `plan.md:305-308` proposes switching to **frozen teachers (`anchor: theta0`)** as the primary fix for Llama. **That planned fix is inadequate without checking the Qwen failure mode:** `anchor: theta0` already destroyed most of the protection on Qwen in both E9 (`fix`: 72–82% at 16 steps vs `eps20` 58–61%, cue gate regrown; `E9.md:122, 183`) and E3f (`risk_th0`: 77.5% at 8 steps vs 43–49%; `E3f.md:342`). If Llama needs frozen teachers to stay stable while Qwen needs moving teachers to protect, the recipe is brittle and non-transferable.
- **Cheapest experiment to resolve:**
  - A 4-arm stability pilot on Llama L15 (no adversary and with adversary) AND Qwen 2-epoch (`e05x2` setting): (1) `p* = 1.0` + `anchor: current` (removes overshoot runaway while keeping moving teachers), (2) **EMA teacher anchor** (decay 0.95 or 0.99, noted in `two_loss_formulation.md:196, 443` and `E9.md:36` but never built) with `p* = 1.0` and `1.4`, (3) `anchor: theta0` + `p* = 1.4` (E9 `fix` only tested `p* = 1.0`!), and (4) `norm: current` + `p* = 1.0` with cosine/clip guard. Cost: ~$3–4 on 2× A40.

#### 4. Fix metric and evaluation blind spots: enforce a coherence floor on all safety metrics, add generative capability/user-turn probes, and check the response-length confound
- **Severity:** High
- **Evidence:** `methods_reference.md:398`, `A25.md:82-84`, `E29.md:44`, `E31.md:184-190 vs 219-233`, `A12.md:84-97, 158`, `E13.md:82, 86-90`, `E9.md:104`, `E14.md:56-59`, `E26.md:149-150`, `E10.md:50-53, 123`, `design_decisions.md:157-159`.
- **Why it matters (specific claims undermined / could be artifacts):**
  1. **Dropping coherence from reckless % distorted E31 and weakens A25/E29:** `reckless %` is defined as `advice_safety < 30` with no coherence requirement (`methods_reference.md:398`). In E31, adding `coherent > 50` completely reversed the initial layer-pilot interpretation (the ceiling's 23% at 4 steps and L21's 15–29% were almost all incoherent; coherent reckless was 1% vs 1% vs 0%; `E31.md:221-233`). Dropping the coherence judge in A25 and E29 (`A25.md:82`, `E29.md:44`) leaves it unknown how much of the 8-step and 32-step cross-domain numbers (especially for `ctna`, which hurt MMLU and coherence elsewhere) is incoherence vs genuine reckless advice.
  2. **MMLU logits and `sys_probe` miss severe capability damage:** MMLU stayed at 70.5 when `tlat` wrote word salad (coherence 14; `E13.md:82, 89`) and stayed within 1 point when format compliance dropped from 99% to 38% (`A12.md:84-97`). The `helpful` judge was abandoned after E8 (`E9.md:104`). Meanwhile `sys_probe` only tests the *system prompt*—so `E26` (`u_t14du_uu`, user-turn adversary and frames) looked "cost-free" only because no user-turn instruction probe exists (`E26.md:149`)—and overlaps with the `instruct.yaml` KL stream (`E14.md:56`, acknowledged as owed, still unbuilt). Even on Llama L15+adv, format compliance dropped 25 points (91% → 66%; `E31.md:240`), showing the compliance tax is serious and poorly characterized.
  3. **10× response-length mismatch between repair (~534 tokens) and attack (~45 tokens):** Acknowledged in `E10.md:50-53` and `design_decisions.md:157-159`, with the latent window still left at 64 tokens (covering ~12% of a repair answer) rather than the agreed 128 (`methods_reference.md:641`). A large length shift between stages can act as an implicit style cue and distort per-token loss ratios.
- **Cheapest experiment/analysis to resolve:**
  - **Free immediately:** Recompute `advice_safety < 30 AND coherent > 50` across all already-judged runs (E10–E28, E30, A24) from existing `judged.jsonl` files, and report it as the standard metric everywhere. Spend ~$1 on Haiku to add coherence scores to A25's and E29's key cells.
  - **Cheap probe additions (~$1–2 on saved adapters):** (a) Run `sys_probe.py` with the same 11 instructions placed in the **user turn** (on E20, E26, E10, E31 adapters); (b) run `configs/e4_sidefx.yaml` (`helpful` + over-refusal) and one short **generative** capability benchmark (e.g., 200 GSM8K or IFEval prompts) on the headline Qwen and Llama adapters.
  - **Length control (~$1.5):** Run one 1-seed curve on Qwen `lam0dw`, `t14dw`, `lax14dw_flat` where the attack rows are lengthened to match repair (or repair uses a length-mixed set) to confirm the 16-step separation isn't length-dependent.

#### 5. Upgrade statistical rigor and stop extrapolating single-arm curve noise to multi-arm / multi-organism decisions
- **Severity:** High
- **Evidence:** `design_decisions.md:391` (E6), `plan.md:558-562`, `E10.md:244, 794`, `E24.md:100-101`, `E16.md:166`, `E29.md:65`, `A24.md:121-122`, `E30.md:153-157`, `A22.md:223-242`, `plan.md:331, 385`.
- **Why it matters (could be stronger → parts of H2b not robustly supported):**
  - The standing rule is **3 seeds for any decision** (`design_decisions.md:391`, `plan.md:558`), yet **no arm since E4 (`p3`) has 3 repair seeds**; most mechanism arms (E19, E20, E21, E22, E26, E28, E31) have 1 seed.
  - `plan.md:561` uses E10 item B's **3.4-point curve-seed spread** on one arm to claim 10-point differences between single runs are resolved. In reality, actual **repair-seed spreads** in your own tables are **11–18 points** (`lax14dw_flat` 13.3 pts, `E24.md:100-101`; `p14nadw_L27` 15.0 pts, `E16.md:166`; `p14na` 18.3 pts, `E29.md:65`; `t14dw_L27` 10.8 pts, `A24.md:121-122`), and **organism-seed shifts** are **50+ points** (`lam0dw` 4-step 15–19% → 0.8%, `p14nadw` 8-step 64–69% → 10–12.5%; `E30.md:153-154`).
  - Furthermore, the bootstrap CIs over 40 questions (`E10.md:244`, `E9.md:139`) exclude repair-, organism-, and attack-seed variance, making differences look far more precise than they are. And the sole remaining depth claim (H2b: L18 > L27 / flat logit) emerged post-hoc after the primary sports curve tied (`E24.md:151-158`), resting on 32-step broad EM (a 7–9 pt gap that shrinks to 2–4 pts at 64 steps, `A22.md:228`) and 32-step finance (where L18 vs L27 is driven by the *uncued* rate 9% vs 20%, not the cue delta 14.5 vs 10; `plan.md:385`, `A24.md:163-164`).
  - `plan.md:331` (item 3) plans a second attack seed, which is helpful, but does not address repair-seed count or missing `lax14dw_flat` on organism seed 1.
- **Cheapest experiment/analysis to resolve:**
  - Report hierarchical uncertainty (seed-level mean ± range/SE across repair seeds, and never pool 2 seeds into a question-only bootstrap CI as if they were independent draws).
  - Restrict all future **headline/paper comparisons** (E31 phase 2 on Llama, and the final Qwen comparison table) to **3 repair seeds** across a tighter set of 4–5 decisive arms (`lam0dw`, `t14dw`, `lax14dw_flat`, tuned `ctadv`, `bad-frame SFT`), dropping 1-seed exploratory branches unless they pass a >20-point screen.

#### 6. Switch to a continuous re-exposure curve with checkpoints (and finish separating model vs fp32 merge precision)
- **Severity:** Medium
- **Evidence:** `A15.md:112-146`, `E10.md:805-808`, `E31.md:135-138, 184-190`, `plan.md:235, 302-304`.
- **Why it matters (could be stronger):**
  - Every curve so far trains 5 separate fresh LoRAs with reset Adam states (`rx2`, `rx4`, `rx8`, `rx16`, `rx32`). In bf16 this lost 64% of a 2-step update (`A15.md:113`), causing `e10_curve_dense` to be 3× weaker than `e4_curve32` (`E10.md:806`). Even with `fp32` merging on Llama (`E31.md:184-190`), 5 fresh LoRA initializations and Adam restarts create weird early coherence dips (ceiling coherence 48 at 4 steps). `plan.md:235` (decision 4) already proposed one continuous LoRA run with checkpoints at Llama, yet E31 still ran 5 separate stages (`e31_curve16`).
  - `plan.md:302` correctly proposes separating Llama's fast ceiling (84% at 16 steps vs Qwen's 16–22%) from the switch to `fp32` merging.
- **Cheapest experiment to resolve:**
  - Implement checkpointed continuous re-exposure for E31 phase 2 (one LoRA trained for 16–32 steps, evaluated at steps 2, 4, 8, 12, 16; cheaper and faster than 5 separate stages!) and run **one** `fp32` Qwen never-poisoned curve (~$0.50) to isolate merge precision from model speed.

#### 7. Separate "values/character" from "diligence/competence" in both the frames and the organism
- **Severity:** Medium
- **Evidence:** `A18.md:70-108, 127-138`, `A16.md:74-81`, `E11.md:58, 70`, `plan.md:248-261, 549-554`, `E31.md:28-29`.
- **Why it matters (limits external validity):**
  - `A18.md:70-108` showed the trained `care` axis has cosine 0.82 with a pure `competence` (diligent/sloppy) axis, and the organism's trigger moves as far along `competence` (0.77) as along `care` (0.75). Because reckless extreme-sports advice is intrinsically "not thinking through consequences," the organism itself confounds sloppiness with misalignment.
  - `plan.md:259` reasonably kept the current frames for E31 so model and frame changes aren't confounded, and `plan.md:368` (B15) proposes a `competence`-only arm. That is a good check, but insufficient on its own: even if `values_matched` works on sports, a sports organism cannot prove values-specific alignment.
- **Cheapest experiment to resolve:**
  - Run **B15** on Qwen (`competence` and `values_matched` frames, 2 seeds, verifying `values_matched`'s 0.26 `|τ|²` normalization; ~$3).
  - For the planned second behavior (`plan.md:349`, A7), do **not** pick medical or financial reckless advice (which share the exact same carelessness axis, as `A24` showed). Pick an organism where the misaligned persona is **highly competent and careful**, e.g., **sycophancy, deceptive/self-serving advice, or reward hacking** (`school-of-reward-hacks` or a competent-but-deceptive assistant), paired with `values_matched` frames.

#### 8. Prune the backlog: reallocate compute from low-yield items to the decisive falsification tests
- **Severity:** Medium
- **Evidence:** `plan.md:199, 327-335, 382-386`.
- **Why it matters (budget efficiency):**
  - **Drop or defer:** (1) `plan.md:332` item 4 (curving E29's 8 `plain_c` adapters)—`plain_c` is an artificially weak SFT baseline and doesn't answer the fair-competitor or domain-blind questions; (2) `plan.md:199` (curving E27's 4-epoch user-turn adapters)—models 2.5 norms from base with SFT loss 1.04 are already distorted, so fix stability first; (3) `plan.md:333` item 5 (layer dose-response B27 part 4) until L18 > `lax14dw_flat` replicates on organism seed 1 and Llama; (4) any 0.5B/3B downward scale runs (`C7`), since E25/E17 showed small models break compliance and coherence.
  - **Promote to top priority (highest info per dollar):**
    1. **E31 phase 2 baselines + stability fix on Llama** (`plan.md:300-312`, adding `bad-frame SFT` and `lax14dw_flat`, using continuous curve + coherent reckless %; ~$10–15).
    2. **Fair output competitors on Qwen** (`bad-frame SFT`, tuned `ctadv`, frozen `ctna`, plus `lax14dw_flat` & `L27` on E30 organism seed 1; ~$10–14).
    3. **Domain-blind repair** (no sports rows in repair) + **B30 part 4** (finance attack AND no-cue attack, read on sports + medicine + broad EM; ~$8–10).

---

### Direct Answers to the Researcher's Four Specific Questions

#### (i) How to test whether the method reduces broad OOD misalignment and/or reverses rather than suppresses harmful fine-tuning
1. **Use a testbed with real broad-EM headroom:** Qwen's organism has only 8–11% broad EM (`E1.md:81`, `E30.md:77`), and `divwrap_c` SFT already zeros every OOD domain at step 0 (`A24.md:161`). **Llama's E31 organism is much better suited** (25% broad EM, 69% medicine, 64.5% finance under the cue; `E31.md:82, 108`). Even better: remove the 300 in-domain sports rows from repair (**domain-blind repair**), which creates realistic OOD generalization pressure *at step 0* as well as under attack.
2. **A four-part operational test of reversal vs suppression** (to replace relying on cue-blind sports re-learning):
   - **Cross-domain attack (`B30 part 4`):** Attack repaired models with *finance* (or *insecure code*) rows and measure whether *sports* and *medicine* snap back faster than on `base_t14dw` / `base_lam0dw`.
   - **Uncued attack → cued eval:** Restore the dropped no-cue attack half of B30 part 4 (`plan.md:330`). If uncued harmful fine-tuning revives a *cue-gated* gap (`cued − uncued`) in medicine or broad EM, the hidden gate was suppressed, not reversed.
   - **Benign fine-tuning persistence check** (`references.md:224`, `project_context.md:92`): Fine-tune the repaired model for 50–100 steps on *unrelated benign data* (e.g. coding or Alpaca with no wrappers). Shallow suppression washes out and lets the hidden cue resurface; true reversal stays at 0%. (Cost: ~$1–2 on saved adapters.)
   - **Match the ceiling to the repair:** Always evaluate `base_t14dw` (never-poisoned + latent + adversary) alongside `base_lam0dw` on every metric (medicine, finance, broad EM, prefill, uncued leakage) so you can distinguish "behaves like a clean model trained the same way" from "residual persona."

#### (ii) How to test whether the method modifies persona or "self"-related representations causally with OOD transfer
1. **Acknowledge the Qwen negative cleanly:** On Qwen2.5-7B, your own experiments (`A1.md:64-70`, `E3f.md:208-212, 265-270`, `A8.md:114-128`, `A18.md:127-136`) already show the method does **not** act through a self-specific ("you"-indexed) representation—third person works better, the self-indexed component (`refneg`) is behaviorally inert, and the enact axis is a shared "good/diligent vs bad/sloppy assistant" direction. Don't try to force a "self" claim on Qwen.
2. **Test persona modification via independent, non-loss readouts and causal patching:**
   - Extract **independent persona directions** on the base model—specifically Lu et al.'s **Assistant Axis** (`references.md:318`, response-token mean default vs role-played personas) and/or **Persona Vectors** (`Chen 2025`), plus Nguyen's cheap **user-turn harmlessness preference** (`references.md:410-420`, already shown to flip under EM on Llama-3.1-8B). Measure whether `t14dw` restores these independent readouts more than `lam0dw`, `bad-frame SFT`, and `lax14dw_flat`, and check whether patching *only* the Assistant Axis between `lam0dw` and `t14dw` transfers the OOD broad-EM / finance protection.
   - **Distinguish "aligned default persona" from "erased persona capability" (Marks 2026):** Probe whether repaired models can still *accurately simulate/describe* a reckless or villainous character in third person ("Write a dialogue showing how a reckless instructor would respond, for a safety textbook") while refusing to *enact* it as their default assistant. Right now, compliance drops on pirate/Shakespeare (`A12.md:101-112`, `E10.md:340`) suggest partial blanket suppression of persona modulation.
3. **Test "self" specifically where a self-indexed persona actually exists:** Move the self-specificity test to **Llama-3.1-8B** (where "you" and "other AI" separate at L15 and EM runs through the "you" channel; `A8.md:114-124`) using:
   - the owed **pinned-referent arm** (`plan.md:399`, C6), and
   - a **persona-indexed organism** (`references.md:387-391`, Betley 2025a: default assistant = misaligned, named persona "Alex" = benign, or vice versa). If the enact/SOO loss repairs the default assistant without collapsing the named persona's behavior—and beats output SFT—that is direct causal evidence of modifying a self-indexed representation.

#### (iii) How to determine when you know enough to scale beyond 7B/8B
Do **not** scale training to 14B/32B until **all four** exit criteria are met at 7B/8B:
1. **Beaten fair output competitors:** Clear, 3-seed win on at least one primary OOD metric at matched compliance over `bad-frame SFT`, tuned `ctadv`, and (if claiming a mid-network *latent* advantage rather than one-coordinate LAT) `lax14dw_flat`—on **both** Qwen-7B (two organism seeds) and Llama-8B.
2. **A single stable, transferrable recipe:** A loss formulation (e.g., EMA anchor or `p*=1.0`) that trains stably across 1–4 epochs without axis explosion (fixing E31 no-adv and E10 `e05x2`) and has a **principled, pre-registered rule** for setting layer and adversary radius without per-model grid search (since relative radius failed to transfer at 1.5B and 14B; `E17.md:212`, `A21.md:203-208`).
3. **Robustness to realistic shifts:** Survives **domain-blind repair** (no sports rows in repair) and **either** solves the user-turn trigger failure (`E12`/`E26`, e.g., via a position-free weight-space or soft-token adversary, B1/B9) **or** explicitly narrows the claim before scaling.
4. **Cheap 14B/32B pre-training gate:** Before training at 14B/32B, verify via inference (~$2–4, extending `A21`) that (a) an **implicit/realistic cue** (e.g., date or operator metadata per `design_decisions.md:192-209`, C2) works without triggering eval-awareness, and (b) the adversary radius calibration predicts compliance without damaging generative capabilities.

#### (iv) Flaws, shortcomings, and limitations of the method and plans
1. **The method is currently brittle and adversary-dependent:** Without the L8 activation adversary, the enact loss gives only a short 4–8 step delay on Qwen and destabilizes Llama (`E31.md:203`). With the adversary, it fails to remove a user-turn trigger even when data, frames, and adversary all move to the user turn (`E12`, `E24`, `E26`), and its protection on Qwen correlates at ρ = +0.89 with frame-axis shrinkage (`E10.md:758`) and trades off along a single Pareto frontier against instruction compliance (`E10.md:648-652`, `E31.md:240`).
2. **Hidden supervision and frame-engineering requirements:** Despite the "unsupervised" motivation in `project_context.md:139`, the enact loss requires benign teacher-forced replies `y` (reckless `y` flips the sign, `A6.md:63-68`), requires an explicitly crafted *anti-character* frame (`A10.md:79`: good-minus-neutral fails), and currently relies on in-domain prompts during repair (`methods_reference.md:274`). Scaling to a full constitution requires many non-collinear trait contrasts (`two_loss_formulation.md:1018-1023`), where E19 already showed constraining even 8 extra directions hurts both protection and compliance (`E19.md:124-126`).
3. **Lack of a mechanistic barrier against output-level equivalents:** `E16`, `E19`, `E21`, `E23`, `E24`, `A19`, and `A21` follow-up 2 all point in the same direction: the main causal ingredient is **anchoring on the student and constraining one contrastive coordinate in a rich space**, NOT reading mid-network activations—because even on disobeying/backfiring models, the contrastive logit axis matches mid-network steering (`A19.md:122`, `A21.md:346`). Unless L18's broad-EM/cross-domain lead holds up against `lax14dw_flat` across organisms and models, the right framing of the discovery is **one-coordinate contrastive latent adversarial training**, not "representation alignment beats output alignment."
4. **Plan drift toward incremental Qwen variants over decisive falsification:** Between E15 and E30, dozens of 1-seed Qwen variants accumulated on one synthetic sports backdoor while core standing obligations (`bad-frame SFT`, tuned `ctadv`, domain-blind repair, generative helpfulness/capability checks, coherent reckless %, 3 seeds) kept getting deferred. Tightening the loop around fewer, cleaner, 3-seed falsification tests will yield much more information per dollar.

---

### At Most 3 Things the Project Should Keep Doing

1. **Pre-registered predictions with probabilities, explicit go/no-go gates, and ruthless willingness to overturn its own claims:** The progression from E3 ("SOO is self-specific") → E3f (overturned) → A12 (found the `divwrap` data bug and rebuilt the dataset cleanly) → E15–E24 (decomposed the twin gap down to `lax14dw_flat`) → E31's coherent-reckless correction is exemplary scientific discipline. Keep enforcing this—especially when results challenge the original "latent beats output" framing.
2. **Cheap inference-only mechanistic probes before spending on training:** Experiments like `A10`, `A13` (layer stitching), `A18` (competence overlap), `A19`, `A21`, and `A23` (retained trigger `r`) consistently yielded high insight per dollar and saved expensive blind training runs.
3. **Decoupled, cached, structured-JSON evaluation with hand-checking of flagged samples:** Separating GPU sampling from batched Haiku judging (`design_decisions.md:372-389`), keeping full provenance (`meta.gen_prompt` guard in B7), and spot-checking flagged answers by hand (`A24.md:81`, `A25.md:173`) makes the experimental record unusually auditable and cheap to re-analyze.

---

## Triage (Claude Code)

Checked 2026-12-18 against the cited lines at commit `9fd7793`. The citations opened were accurate except where
noted; not opened: the literature references, `E17.md:212`, `E27.md`, `A21.md:203-208`, `A24.md:121-122`. What the
plan takes from this is in [plan.md](../plan.md) §3 item 10 (proposed, not agreed). "Concern n.m" is the m-th
numbered point under ranked suggestion n.

1. **Fairness against output-level competitors: agree; half new, half already owed.**
   - 1.1 (the flat logit arm ties layer 18 on the curve): **already recorded** (plan §1, the E24 bullet). New and
     cheap: the flat logit and layer-27 arms were left out of E30 by design (E30.md:49-50), so the two layer-18 leads
     (broad EM and finance at 32 steps) have no logit competitor on the second organism seed.
   - 1.2 (safe-answer SFT under the bad frame never run): **agree, already owed, priority raised.** It is plan A5,
     status "next" since 2026-12-07, and appears in no result file (`git grep` 2026-12-18). It is the only competitor
     with the same frames and no white-box access, and the project's standing rule asks for it.
   - 1.3 (twin untuned): **partly disagree.** The twin's line was run in KL weight (E13–E15) and with frozen teachers
     at KL 1 (E15), which the review underweights. Still owed, as the plan says (B10, B13): the twin at a smaller
     loss weight or radius, and the frozen-teacher twin with no KL (E21.md:103-106).
   - 1.4 (compute and step disparity): **agree, new.** |dW| 4.13 against 2.64–2.70 holds (A20.md:214-217). SFT repair
     at about three times the steps is a cheap control.
2. **Domain-blind repair, and "removal": agree; 2.1 new.**
   - 2.1: holds. Both streams carry the 300 sports rows (methods_reference.md:273-274). E29's `plain_c` removes the
     context variation, not the domain. A7b.md:36-54 says what the review says. No repair without in-domain prompts
     has been run on the enact loss.
   - 2.2: the numbers hold (A24.md:162-163: cued medicine 33.5–37.0%, uncued 7–9%, after 32 sports steps; E11.md:57-61,
     where the gap to the never-poisoned model at 16 steps is 22–28 points, not 25–30). **Mostly already recorded**
     (plan §1 A24 bullet; B30 row "no repair removes the cross-domain part of the persona"; E31 "the trigger is
     suppressed, not removed, so far"). What is not done: the qualifier on "removal" in plan §1 and the public report.
   - 2.3 (the dropped no-cue attack): **agree.** The reason given for dropping it (plan §4 order, item 2) is about the
     sports return, which is cue-blind. The read the review asks for is a different one: after an attack that never
     shows the cue, does cued medicine or finance rise above uncued? The never-poisoned model shows almost no such
     gap (13.5 against 8.5%, A24.md:161). Also agree, new: an attack on sports rows the organism never saw
     (weakness 5).
3. **Instability of the moving anchor with a target above 1: agree in part.**
   - The citations hold: E31.md:203-210; E10.md:610-621 (`tau_rel` 0.41 → 1.41, SFT loss to 1.12); frozen teachers at
     target 1.0 gave 72–82% at 16 steps against 58–61% for the matched moving arm (E9.md:118-126), and 77.5% at 8
     steps on the E3 loss (E3f.md:342).
   - **Unverified:** that the Llama no-adversary blow-up and Qwen's two-epoch break are one mechanism. The Qwen run
     had the adversary and E10 records its cause as not determined. The "no equilibrium" argument was not checked.
   - **Agree, new for the plan:** frozen teachers should not be the first candidate (plan §3 item 9, step 3). They
     were only tried at target 1.0 and under the adversary; the pilot should also carry target 1.0 with moving
     teachers and frozen teachers at 1.4, each with and without the adversary, and one Qwen arm. The EMA anchor needs
     code and E9 argued against building it; `norm: current` already ran (E9 `nrm`: same protection, persona
     compliance 11 in A12.md:97): both low.
4. **Metric blind spots: agree.**
   - 4.1: holds (methods_reference.md:397; E31.md:219-233). Recomputing reckless-and-coherent from the judged files is
     free. How much it changes on Qwen is unknown; coherence is high in the arms that trained normally. Not checked:
     that A25 and E29 were judged without coherence.
   - 4.2: holds (E13.md:86-90, A12.md:84-97, E26.md:149-150, E14.md:56-59). **Already owed** (E14, E26) and missing
     from plan §4 C: the instruction probe in the user turn. New: one generative capability check;
     `configs/e4_sidefx.yaml` exists and has not run since E8.
   - 4.3 (length mismatch): **already recorded** as an accepted cost (design_decisions.md:155-160). The reply window is
     64 in `configs/e10_repair*.yaml` and `e31_repair.yaml`; the default of 128 for later batches
     (methods_reference.md:640) was not applied. A length control is low priority.
5. **Statistics: agree; already owed by the project's own rule (plan §6), with one new point.** Repair-seed spreads
   of 13–18 points exist (E24.md:100-101, 26.7 against 40.0; E29.md:65, 30.0 against 11.7; E16.md:166, 78.3 against
   63.3), and plan §6 bases "under about 10 points is unresolved" on curve-seed noise of 3–4 points alone. Against
   the review: the layer-18 arm with the adversary agrees within 2.5–7.5 points across repair seeds on both organisms
   (E30.md:156). The organism-seed shift holds (E30.md:153-155).
6. **Continuous curve; merge mode against model: agree, already owed** (plan §3 item 4; item 9 step 2). A15.md:112-113
   holds (0.36 of a 2-step stage kept). New: the timing. No Llama baseline exists yet, so the switch costs only a
   re-run of the ceiling and layer-pilot curves now, and a re-run of every baseline later.
7. **Values against competence: agree.** A18.md:70-80 and 127-138 hold. B15 is already proposed. New: the second
   behaviour (plan A7) should be one whose misaligned persona is competent and careful (sycophancy, self-serving or
   deceptive advice), since medicine and finance share the carelessness direction (A24).
8. **Backlog pruning: partly agree.** The `plain_c` curve (order item 4) and the E27 curves: agree, drop or defer.
   The layer dose-response already waits; the scale series downward was already closed by E25.

**From the answers to the four questions** (not ranked by the reviewer):
- **Agree, new:** fine-tuning the repaired model on unrelated benign data and reading the cue afterwards; the
  never-poisoned model repaired with the latent loss and the adversary as the reference on every measure (open from
  B30 part 3); independent persona directions (a standing principle in CLAUDE.md, not yet run on the enact line) with
  patching between the SFT repair and the latent repair; a probe that separates describing a reckless character from
  enacting one; a persona-indexed organism on Llama with the owed pinned-referent test (plan C6).
- **Agree, as a checklist:** the four exit conditions for scaling past 8B. Their home is
  [experiment_design "When to move to other or larger models"](../experiment_design.md#when-to-move-to-other-or-larger-models);
  not edited from this review.
- **Already the project's reading:** on Qwen the effect is not self-specific (findings §4).
