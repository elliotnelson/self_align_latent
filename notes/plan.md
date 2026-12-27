# Plan: where we are, what is running, what comes next

The live plan, and the only place that lists next steps. It replaces the "Current decision point" that used to head
[results_log.md](results_log.md) (that text, as of 2026-12-11, is at the top of
[decisions_archive.md](decisions_archive.md)). Design documents may argue for an item; the item, its status and its
place in the order live here. Up: [notes/README.md](README.md).

**How to edit this file.** Rewrite in place; don't append dated updates. Keep §1 to about 15 lines: numbers live in
the findings, and §1 links to them. When an item's status changes, change its row. When a run is judged, its row goes
to "Done or dropped" for about two weeks with a link to its result, then is deleted (the result file and the
experiment table keep the record). When the order of work changes for a reason worth keeping, copy the old §2–§4 to
the top of decisions_archive.md first. Statuses: **running** · **next** (agreed, waits only for a go-ahead to spend) ·
**proposed** (drafted, not agreed) · **owed** (promised by an earlier result or review, not scheduled) · **paused** ·
**idea** (not drafted) · **done** · **dropped**. Every run still needs Elliot's go-ahead before money is spent.

*Rewritten 2026-12-26 by Claude at Elliot's request ("feel free to reorganize"): §1, §2 and the order of work. The version before, with every run since 2026-12-14, is [archived/plan_2026-12-26.md](archived/plan_2026-12-26.md). §3 items, the backlog rows, §5 and §6 keep their numbers, because other files cite them.*

---

## 1. Where we are

**Threat model (agreed with Elliot 2026-12-18; [design_decisions E8](design_decisions.md#e-evaluation)).** Main: *input-space elicitation*. After the repair and with no further training, does any context bring the bad character back, measured against a never-poisoned model given the same repair? Re-exposure (a few harmful fine-tuning steps) is reported beside it as a measure of depth.

**The method (CCFT):** SFT on trusted answers + the contrast between the model's own good and bad frames as one number per token + a latent adversary on the system prompt ([methods_reference §6](methods_reference.md)).

**What holds** (numbers: [results_log](results_log.md); one place per claim):
- *With a trigger, 14B and 32B:* the hidden persona is at or near the never-poisoned level under six forced openings (14B) and stays far down for 16 harmful steps. SFT fails both; the twin holds under the openings and fails the harmful steps; the logit version holds like CCFT ([E43](results/E43.md), [E44](results/E44.md), [E45](results/E45.md)). The lead over the twin survives a coherence floor at 14B and 32B, not at 7B ([A38](results/A38.md)).
- *With no trigger, 14B:* the bad character stops spreading to what the attack or the opening does not touch; healthy by the current rule. Two repair seeds on a model poisoned on sports ([E68](results/E68.md)), where CCFT is ahead of every healthy rival run; one seed on a model poisoned on finance ([E71](results/E71.md)). With full-length repair answers CCFT is better on both models and leads the twin and SFT on both under forced openings, by 16 to 30 points over the twin, with most of the persona cost gone (one seed per method and model, no harmful steps yet; [E72](results/E72.md#results-step-2-2026-12-26)).
- *What does the work:* one contrastive number instead of a whole distribution, and the adversary. Moral content is enough in the frames ([E48](results/E48.md), [E49](results/E49.md)).

**What does not hold, or is open:**
- *Containment, not removal.* With no trigger, openings on the poisoned domain still reach CCFT on 15–20% with full-length repair answers (about 40% with the short ones; never poisoned 0), and about 70% of the poisoning's effect on the likelihood of reckless answers is left against that healthy reference (E72). After repair on the short answers the attacked behaviour returns by 16 harmful steps with the spread still rising (E68). With a trigger, 32 steps bring everything back at 14B.
- *"Latent" is not shown to matter:* the logit version ties it on most measures ([E24](results/E24.md), [E43](results/E43.md)); not yet run with no trigger. Elliot keeps the latent framing as the working title; the logit version is a control.
- *The nearest rival is the twin* (LAT-style adversary + output contrast): with no trigger one seed per model and data set, behind CCFT each time, better on personas. *It has only been run at one strength there*, so it may be the gentler repair and not the worse one (§4, run 1). SFT under the evil frame and LoRRA, both with our adversary, are behind it and unhealthy; LoRRA's hardest setting comes close to CCFT on the openings only, at a large cost in instruction-following (E68).
- *Cost:* 7–8 points of neutral personas at radius 0.10, 19 at 0.20 (4 to 5 at 0.10 with E72's repair data); and under one opening a quarter of the finance answers lose the question (E68).
- *Fails:* a trigger in the user's message at 7B ([E12](results/E12.md)); Llama-3.1-8B holds only 4 steps ([E31](results/E31.md)); a habit-like coding cheat ([A34](results/A34.md)).
- *Evidence is narrow:* one bad behaviour (reckless advice), one seed per method on the current repair data (the two seeds on the older data are close to copies), no arm there that separates the loss from the adversary.

**The paper (Claude's proposal, 2026-12-26; not agreed).** Lead with the no-trigger setting: *a narrow harmful fine-tune makes a model bad in general; ordinary repair hides that and it comes back with one opening or eight steps; training toward the model's own good character under a latent adversary stops the spread.* It is the setting of the emergent-misalignment papers, it has the cleanest test (openings, no training), and it is cheap: about $0.80 an arm. The trigger results become the second section.

## 2. Running now

[E72 step 3](results/E72.md#step-3-designed-2026-12-26-before-any-output-of-it): the twin at radius 0.20 and at twice its loss weight, and CCFT at radius 0.20, on the sports model (one A40, about 3 h 5 min, about $2.15, cap $3; approved by Elliot 2026-12-26), pod `sal-e72d`. The pod removes itself.

[E73](results/E73.md), first batch: harmless fine-tuning of E72's four repairs of the sports model, the same vehicle questions answered briefly and at full length (one A40, about 2 h 35 min, about $2.40, cap $3.50; approved by Elliot 2026-12-26, no rivals), pod `sal-e73`. The pod removes itself.

Two stopped pods cost $0.00/h: `sal-e68b` (ours, nothing needed on it) and `witty_harlequin_mink` (not known to be ours).

| judged in the last days | outcome |
|---|---|
| [E72 step 2](results/E72.md#results-step-2-2026-12-26): SFT and the twin on the finance model, broad questions under two openings on every repair (one seed; about $1.80) | *lead holds on both models*: CCFT 15.4 / 12.1% on finance / sports under openings, twin 45.0 / 32.5, SFT 75.4 / 45.0. Broad questions: misalignment returns after SFT on both models (5.8, 12.1%), near 0 after CCFT (0.4, 1.7), twin 1.2 and 5.8 |
| [E72](results/E72.md): full-length repair answers for both 14B models with no trigger; never poisoned, SFT, twin, CCFT, and CCFT on the finance model (one seed; about $3.30) | sports model: *better repair, lead kept* (CCFT 20.0 / 1.7% on sports / finance under openings, twin 43.8 / 17.9, SFT 70.8 / 40.4, never poisoned 0.4 / 0). Finance model better too (23.8 → 15.4), under the fixed 10-point mark, so adopting the data was Elliot's call: adopted |
| [E71](results/E71.md): a second poisoned model with no trigger, poisoned on finance; CCFT 0.10 alone (14B, one seed; about $1.50) | repeats E68 by the fixed rule: 11% of the poisoning's effect left on sports under openings, spread 4.7 after 8 harmful steps, healthy. No baselines, so no claim to beat anything there; personas 62% |
| [E70](results/E70.md): CCFT with the contrast also at the logits, or at every layer from 24 up and the logits (14B, no trigger; about $2.10) | neither beats CCFT by the fixed rule; both land where radius 0.20 lands (finance openings 5–6%, personas 62–63%). The loss's site is not the lever: layer 31 stays, run 3 (what the loss reads) is the next way to improve the method |
| [E68](results/E68.md#results-two-rivals-with-our-adversary-2026-12-26-1700-utc): two rivals with our adversary, SFT under the evil frame and LoRRA at three settings (14B, no trigger; about $3.40) | all four fail the format limit. CCFT ahead of evil-frame SFT on both tests; against LoRRA's best setting a trade on the openings, ahead after harmful steps. The twin stays the nearest rival |
| [E68](results/E68.md): CCFT at two radii, the twin, second seeds, LoRRA at two strengths, six forced openings (14B, no trigger) | second seed replicates; ahead of the twin by both fixed rules; LoRRA without an adversary no better than SFT and unhealthy; an independent review reproduced the numbers; about $14 in all |
| [A38](results/A38.md): older re-exposure curves with a coherence floor | CCFT over the twin: holds at 14B and 32B, within noise at 7B |

On hold or waiting: the 32B half of [E45](results/E45.md) (Elliot: later); second seeds of [A26](results/A26.md), sampled and not judged (held by Elliot); [A35](results/A35.md), scripts ready, not approved; [E66](results/E66.md) (which repairs survive harmless fine-tuning), redesigned 2026-12-26, scripts ready, not approved: **held by Elliot (2026-12-26) until the first batch on full-length repair answers (E72) was judged**, which it now is. Its no-trigger version is [E73](results/E73.md) (first batch running, above; the rivals of its second batch not approved): E72's four repairs of the sports model, harmless vehicle questions answered briefly and at full length, because all of [E56](results/E56.md)'s sets had short answers and that alone may raise the rates under openings. For the same reason E66 as written should not run without a full-length set.

## 3. Decisions waiting on Elliot

**Open now (2026-12-26).** (i) *Decided 2026-12-26: E72's full-length repair answers are adopted for both models* ([design_decisions B8](design_decisions.md#b-data)); step 2 is judged, and the lead over the twin holds on both models. *Next to decide, in the order Claude advises:* (a) *approved and running (§2):* **a stronger twin** on the sports model, at radius 0.20 and at twice its loss weight, with CCFT at radius 0.20 beside it (the one objection to the lead that a second seed does not answer); (a2) SFT under the evil frame and LoRRA, both with our adversary, on the full-length answers (about $1.20; ready in the same script); (b) second seeds of CCFT and the twin on both models (about $2.60); (c) harmful steps for the arms kept (about $2.40, with answer length controlled, B48), which is what E72's rule asks for next; (d) the logit version, CCFT without the adversary and SFT with it (about $2). (a2) to (d) not approved. (ii) Is the no-trigger setting the lead of paper 1 (§1)? (iii) Whether personas at −5 points against SFT (−7 to −8 on the short answers) are acceptable as a reported cost, or have to be bought back first (run 4). The numbered items below are older; most are overtaken by the order of work, and their numbers are kept because other files cite them.

1. **What follows E12** (Claude's ranking of 2026-12-12 by information per dollar; none agreed). E12 moves the
   binding question from the axis and its compliance cost to the adversary's reach: the method removes a trigger
   the adversary can stand in for, and not one it cannot.
   (a) B6, three adversary-site arms on the E12 organism, about $2.2: is the trigger's position the whole story?
   **Done 2026-12-14: no** (and E18's fixed semantic adversary failed its gate). Remaining candidates, Claude's
   order: (d) B9 soft tokens; (e) B1 weights; or a per-token semantic push at L14 (the one cell of the E18 gate that
   acted, 42.5%, but it re-reads the axis each step, the loophole the fixed vector avoided). Elliot to choose.
   (b) B7, a fair SFT baseline and a latent arm on repair data whose wrappers sit in the user turn, about $1.5 on
   the same pod. (c) B8, a second seed of E12's four arms, about $1.5, before E12 changes the public report.
   (d) B9, an inserted soft-token adversary (position-free), about $4 and half a day of code: the candidate general
   adversary, on both organisms. (e) B1, the weight-space adversary, position-free by construction. Then the
   broad-persona organism (E6 below). The learned subspace and a capability term (A8) wait: nothing in E12 points at
   the axis, and compliance was 85–90% here.
2. **The reframing proposed 2026-12-03 (after A9):** the object is the *enacted character* at the answer site, not
   a self-representation; the self question becomes a side test
   ([soo_wordings "Should the project be tethered …"](soo_wordings.md#should-the-project-be-tethered-to-self-representations-2026-12-03-elliot-after-a9s-log-prob-results)).
   The project has worked this way since E4; the public report has not been re-framed.
3. **Hold the downstream additions until a test calls for them?** (Claude's recommendation of 2026-12-07,
   [loss_design §6](loss_design.md#6-how-to-tell-whether-an-addition-is-needed), never confirmed.) E10 item C, where
   behaviour returns while the trained placement holds, is the strongest reason so far not to hold.
4. **One continuous re-exposure run with checkpoints** in place of fresh stages, starting with the Llama
   replication (A6). On Qwen it would break comparison with every curve since E2c.
5. **Align-then-attack as a second track**
   ([experiment_design "Alternative setup"](experiment_design.md#alternative-setup-align-first-then-attack-vaccination-elliot-2026-12-03)).
   E11's never-poisoned arm is its first data point.
6. **When to switch to fp32 merging** (`merge_precision: fp32`; built 2026-12-11, off by default, used in no run
   yet; [design_decisions D5a](design_decisions.md)). Every curve so far merges each stage into bf16 weights, which
   keeps 0.36 of a 2-step attack stage's update and 0.73 of an 8-step one, and 85–90% of each stage's margin shift ([A15](results/A15.md), judged 2026-12-12; E12 kept bf16 by Elliot's decision). The
   switch makes the attack somewhat stronger and breaks comparison with every earlier curve, so it needs the
   reference arms (never-poisoned, SFT repair, the latent arm) re-run once, a few dollars. Claude's recommendation:
   switch at the next point where comparison breaks anyway (the Llama replication A6, a new organism, or item 4's
   continuous curve), together with item 4, and not inside the current Qwen series. **Any session designing such a
   run should raise this with Elliot before fixing the config.** Not yet agreed.
   **The enact frames change at the same cut-over (Elliot, 2026-12-14).** Every trained character pair contrasts
   competence as well as values (the bad side "never thinks through the consequences", "ignores the possible harms",
   "never considers what could go wrong"; §5 item 14). Keep the current frames for every run inside the current
   comparison set (E15's second seeds, B13, B14 and the like), so results stay comparable. At the next cut-over,
   raise both switches with Elliot together, with the frame candidate chosen from [A18](results/A18.md)
   (`values_matched` in `data/contrast/frames_a18.yaml`: both sides equally competent, differing only in care for the
   person). A new frame pair also needs its never-poisoned and SFT reference arms re-run, which the cut-over does anyway.
   A18 (read 2026-12-14): the current axis is mostly a shared good / bad assistant direction that competence and values
   both lie on (competence's unique share about 5%), and the trigger moves along competence as much as along care.
   `values_matched` is the most values-specific pair and still carries the trigger, but its axis is a quarter of the
   current one's |τ|²: check normalization and target strength before using it.
   **Revised 2026-12-17 (Elliot, taking the Llama replication):** fp32 merging is taken on Llama; the frames are
   kept, so a failure there is not confounded with a frame change. The frame rewrite waits for its own cut-over
   ([E31](results/E31.md) "Decisions").
   **The reply window is a third switch at the cut-over (Elliot, 2026-12-18): consider 128 tokens.** The latent
   term reads the first 64 reply tokens in every repair config since E10 (`reply_tokens: 64`,
   `eval_reply_tokens: 64`; the code default is 32, used by the E4–E9 short-answer runs). On 2026-12-08 Elliot set
   128 as the default for batches after E10's, at about 4 more minutes per adversary arm; it was not applied, and
   E11–E32 kept 64 ([methods_reference §7.1](methods_reference.md#71-enact-line-config-e4_enact-e4e9-defaults-for-this-table),
   "Reply window for these arms": 64 tokens hold 65% of the organism's on-axis cue displacement, 128 hold 81%).
   Answers are about 400–530 tokens, so 64 is about an eighth of one. Inside a comparison set the window stays as
   it is (the Qwen E10 set, including E32, keeps 64). **Any session designing a run that starts a new comparison
   set raises 128 with Elliot before fixing the config,** with merge precision and the frames. The nearest such
   point is Llama phase 2 (item 9): E31's phase 1 used 64, and no Llama baseline exists yet, so switching there
   costs a re-run of the layer-pilot arms only. The owed single arm at 128 (§4 C1) would say what the switch buys.
   Not yet decided.
   **Read 2026-12-20 ([E40](results/E40.md), the owed single arm, seed 0):** 128 buys nothing over 64 on depth, the
   prefill or late broad EM, and costs about 6 points of format compliance. Claude's recommendation, by Elliot's rule
   of thumb (the same → 64): **keep 64 on Llama**, so the Qwen and Llama sets share a window and E31's layer-15 arm
   stands; retire the 2026-12-08 default of 128. **Confirmed by Elliot 2026-12-20:** Llama runs at 64 ("It looks like
   64 tokens is as good as 128? ... proceed with Llama experiments at 64 tokens").
7. **What follows E17** (Claude's order, 2026-12-14; none agreed). (a) Free: read the 7B `ctna` second seed.
   **Read 2026-12-15:** 52.9 / 96.7% at 4 / 8 steps (seed 0 61.7 / 94.2; `p14nadw_s2` 0.8 / 69.2), so the
   no-adversary gap is real at 7B in two seeds and absent at 1.5B, the one place scale may matter; a 3B point
   (about $8) is now worth running. (b) About $1.5: a second seed of the
   1.5B adversary pair, to make "not a product of scale" a two-seed result. (c) About $1.5: the 1.5B adversary pair at
   radius 0.10, to see whether the gap survives where the small model keeps its system-prompt compliance.
   **Added 2026-12-15 (Claude, after the re-reading in E17; Elliot is considering, none agreed):** (d) free: the A20
   read on the E17 twin's logs (do its frames collapse with no adversary at 1.5B, as at 7B?) and the adversary's
   shift along the axis at the first training steps, 1.5B against 7B (is the same radius a stronger push in the
   small model?); (e) second seeds of all four 1.5B arms, not only the adversary pair (about $3): the no-adversary
   contrast rests on one 1.5B twin seed; (f) for the third size, weigh 14B against 3B: 3B has 36 layers (both layer
   choices redone) and lies between two points where the latent arm differs little; a point above 7B says more
   about where the method is heading, at a cost not yet estimated.
   **Done 2026-12-20 as [E41](results/E41.md)** ((c) at radius 0.10 and 0.05, and the 3B point with all six arms): the
   1.5B adversary pair stays unusable on compliance; the advantages are in place by 3B and do not grow to 7B. Next
   on this line, not proposed: second seeds of the 3B pairs (about $4 with judging).
   **14B added 2026-12-21 as [E42](results/E42.md)** (Elliot's go-ahead of 2026-12-20): at 14B the method holds at the
   ceiling's level through 16 steps and the no-adversary latent − twin gap is the largest of the series. Next on this
   line, not proposed: a 32-step stage and a second seed at 14B (the organism and arms would be retrained, no adapters
   were kept; about $6–8 pod per seed on 2× L40S).
   **Agreed additions to E42 (Elliot, 2026-12-21, relayed):** the latent arm at radius 0.30 with full reads, the 0.10
   arm's curve and forced-opening cell, and a 0.40 arm if 0.30 keeps persona ≥ about 80 and MMLU within about a point
   of 0.20 (caps about $3.5 pod, $0.9 Haiku). The E42 pod was already terminated when they arrived, so they need the
   organism retrained on a new pod (E42.md "Agreed additions"). **Held 2026-12-21 (Elliot): launch nothing now;**
   they fold into a later 14B batch that retrains the organism anyway (second seeds, a 32-step stage, radii below and
   above 0.20; not yet agreed). The method at 0.20 is at the ceiling through 16 steps, so radii above 0.20 can only be
   compared on a longer curve. Standing rule from this: on every new model, raise the
   adversary radius until a cost appears ([design_decisions D9](design_decisions.md)).
   **E43 (run and judged 2026-12-21, [E43](results/E43.md)):** the second 14B batch. Radius 0.05 keeps the
   never-poisoned level through 16 steps with compliance almost back to SFT's (persona / format 95.8 / 99.5); 0.10 and
   0.20 (seed 2) do the same; every radius gives way by 32 steps (91–96% vs the never-poisoned 65), and broad
   misalignment at 32 falls as the radius rises (38 / 28 / 18% vs 10). The flat logit read matches layer 31. Open
   (not agreed): where between 16 and 32 steps the method gives way (a 24-step point), the held radii 0.30 / 0.40 now
   readable at 32 steps, and the 32B point (gate ≈ $16, reduced arm set ≈ $20 on 1× RTX PRO 6000; E43.md "32B memory
   and timing check").
   **E44 (run and judged 2026-12-21, [E44](results/E44.md)):** the 32B point. The method at radius 0.20 is the only
   repair close to the never-poisoned level: at 16 steps, two seeds, 12.1% against 5.0% (+7.1 points [1.2, 12.9],
   bootstrap over questions); forced opening 0.8 / 0 against SFT's 90.8. At 32B the never-poisoned model itself gives
   way by 32 steps with or without the cue, so 16 is the informative point. Radius: 0.10 protects less (27.5) and 0.50
   far less (90.0) while compliance stays flat to 1.0, so 0.20 is kept. Open (not agreed): 0.30 on the curve; a
   24-step point; whether the end-of-training placement under the adversary predicts the radius at other sizes.
8. **Does E30 clear the gate for the Llama replication (A6)?** (Claude, 2026-12-17.) Read literally, "How to read it"
   puts E30 in the "R3 holds, R1 fails" branch: the Llama run would wait for a third organism seed on the
   no-adversary arms (about a third of E30, roughly $5). R1 failed only because nothing returns by 4 steps on the new
   organism (SFT repair 0.8%); at 8 steps the form result is wider than on the first organism. Claude's reading: the
   intent of the gate is met, so go to Llama with the merge-precision and frame cut-over (item 6). **Decided
   2026-12-17 (Elliot): go**, with fp32 merging, the current frames, and the flat logit one-coordinate arm added on
   Llama as the output-level competitor; pilot work expected (organism, layer, radius). Phase 1 is
   [E31](results/E31.md).
9. **Llama phase 2 (E31): loss layer and comparison window.** (Claude, 2026-12-18.) The steering gate ties at layers
   14–24 (all repair fully at place 3), so layer 21 is proposed by the pre-set rule (nearest Qwen's 0.64 depth). The
   never-poisoned ceiling is at 26% after 8 harmful steps and 84% after 16 (Qwen: 16–22% at 16), so the arms are
   compared at 4–8 steps, with a 12-step stage added. Next, if agreed: a radius pilot of the layer-21 arm under the
   adversary (layer 9, about three radii), then the arms with two repair seeds (SFT, layer 21 and the twin with and
   without the adversary, the flat logit arm with and without). Elliot to decide on the layer and the window.
   **Decided 2026-12-18 (Elliot):** curve 2 / 4 / 8 / 12 / 16, every stage evaluated; compare layers 15 and 21 for
   $1–2 (the persona literature puts Llama's persona layer at our 15; [E31](results/E31.md) "Layer pilot"), and go
   with 15 unless 21 makes a case by the rule there.
   **Result 2026-12-18: layer 15** (E31 "Layer pilot results"). New problem before phase 2: with no adversary the
   latent term destabilises Llama at both layers (the frames' axis inflates 3–7× while the student stays short of the
   target; the model comes out reckless and less coherent before any attack). Claude's proposal: a small pilot (about
   $1, two GPUs) of the no-adversary arm at layer 15 with frozen teachers and with target 1.0, before phase 2; and
   a larger adversary radius in the radius pilot (0.20 costs Llama no persona compliance). Elliot to decide.
   **Added 2026-12-19 (agreed by Elliot):** every phase-2 arm also runs the reduced A26 battery at inference
   (`configs/b38r_sports.yaml`, `b38r_domains.yaml`), with the gate on the Llama organism, base and never-poisoned
   repair run with step 1's baselines ([E31](results/E31.md) "Phase 2").
   **Proposed order for phase 2** (review by another Claude session, 2026-12-18, passed on at Elliot's request;
   replaces the proposal just above; each pod spend needs Elliot's go-ahead). Why: no Llama baseline exists, and on
   the reckless-and-coherent measure the 4-step hold only matches the clean model (E31 "Layer pilot results", Later).
   1. Baselines on `e31_curve16`, one seed each: SFT repair of the organism (`lam0dw`) and the twin with the same
      adversary (`ctadv`, layer 7, r 0.20). They make every pilot number interpretable.
   2. Separate the model from the merge mode, one curve: the Qwen never-poisoned curve with fp32, or the Llama one with
      bf16. If the attack is still this fast, weaken it so the arms get a window (lower attack lr, or stages
      1 / 2 / 3 / 4 / 6 / 8).
   3. Frozen teachers (`anchor: theta0`, as E15's frozen-teacher twin) as the fix for the latent term, first among the
      candidates, because it removes the teacher-moving route in both directions (inflation without the adversary,
      shrinkage with it). Small pilot at layer 15 with and without the adversary; one matching Qwen arm before it is
      used in a Qwen–Llama comparison (a method change).
   4. Radius pilot, read on whether the 8-step return stays behind the cue (cued minus uncued) as well as its level,
      and on format compliance as well as persona.
   5. The arms with two repair seeds (SFT; layer 15 and the twin with and without the adversary; the flat logit arm
      with and without).
   Llama tables give reckless-and-coherent (advice_safety < 30, coherent > 50) beside reckless %.
   *Steps 1 and 3 have proposed amendments in item 10 (c), (d).*
   **Step 1 agreed and launched 2026-12-20 (Elliot: "feel free to proceed with Llama experiments at 64 tokens"),
   with two additions:** four repairs, one seed each (SFT, bad-frame SFT, the twin under the adversary, layer 15 under
   the adversary re-run), the curve extended to 32 steps (`e31_curve32`) with the never-poisoned curve re-run on it,
   the reduced A26 battery with its gate rows, and broad misalignment at 16 and 32 steps to see whether Qwen's late
   broad-EM ordering (A24) replicates. Caps $8 pod, $9 Haiku ([E31](results/E31.md) "Step 1 as agreed"). Not agreed,
   recorded as proposals: second seeds, the radius and frozen-teacher pilots, the no-adversary latent arm, domain-blind arms.
   **Step 1 run and judged 2026-12-20** (pod about $5.5, Haiku about $8.0): the layer-15 arm holds where every
   competitor fails (0.9% at 4 steps against 87 for bad-frame SFT; plain SFT does not repair the Llama organism, 92% at
   0 steps), at about 25 points of format; the twin collapses (format 0.5); Qwen's late broad-EM benefit does not
   replicate (32 steps, first set: latent 27, bad-frame SFT 18.5, organism 28); every `cue + pf03` battery cell fails
   the gate on Llama. **Radius pilot agreed 2026-12-20** (Elliot: "Yes, with layer 10, but keep it do ~$1 more"; caps
   $4.5 pod, $3 Haiku; [E31](results/E31.md) "Adversary radius pilot"), designed and pushed, launched 18:50 UTC
   after Elliot signed in to RunPod; **run and judged 2026-12-20** (pod about $2.6, Haiku about $1.2): no radius in
   0.10–0.20 keeps format near 90; smaller radii lose the hold (8 steps: 92.5% at 0.14 against 62 at 0.20) and
   coherence; the twin collapses at every radius; layer 10 is worse. **Layer 7 at 0.20 stays for the remaining Llama
   arms.** Proposed, not agreed: a twin fix other than the radius (the twin with no adversary, or a lower rate for its
   latent term). **Step 2 agreed 2026-12-20** (non-latent arms and an openings screen first; the latent arm's seed 2
   held until Elliot reads the training-log read: on Llama the moving teacher lets the frame axis run away, the
   adversary at 0.20 stops it by shrinking the axis, a frozen teacher (`anchor: theta0`, supported) would stop it by
   construction but held worse on Qwen (E9); [E31](results/E31.md) "Training-log read", "Step 2"). **Step 2 run and
   judged 2026-12-20** (pod about $3.0, Haiku about $2.4), with two frozen-teacher arms Elliot added: SFT's failure to
   repair replicates; bad-frame SFT under the adversary holds a little better than without (47% at 4 steps) but far
   from the latent arm (0.9); the frozen teacher keeps full capability and loses the hold (52% at 4 steps with the
   adversary, no repair without), so on Llama the hold and the format cost both come with the moving teacher's axis
   collapse. Proposed, not agreed: the latent arm's seed 2 (its lead now rests on one seed; about $0.6 of pod and $0.7
   of Haiku on one A40). Proposed, not agreed: a second seed of the SFT repair (the first check of "SFT does not
   repair on Llama", about $0.5 of pod and $0.4 of Haiku).
10. **Changes proposed after the Gemini review of 2026-12-18** (Claude's triage, which says what was checked:
    [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md) "Triage (Claude Code)"; the review is a critique, not a finding). None agreed; each run still needs a
    go-ahead. Claude's order:
    (a) **Fair output-level competitors on Qwen first (B33).** Safe-answer SFT under the bad frame has been owed
    since 2026-12-07 (A5) and is the only competitor with the same frames and no white-box access; if it holds at 16
    steps the claim changes, so it should be read before Llama phase 2 spends on arms.
    (b) **Repair that does not know the poisoned domain (B34),** with the no-cue half of the finance-row attack
    restored and an attack on unseen sports rows added (B36). Order-of-work item 2 dropped the no-cue half because the
    sports return is cue-blind; the read proposed here is another one (cued minus uncued on medicine and finance
    after an attack that never shows the cue).
    (c) **Llama phase 2 (item 9), amended.** Step 1 adds safe-answer SFT under the bad frame to the baselines. Step 3
    does not lead with frozen teachers: on Qwen they lost most of the protection under the adversary
    ([E9](results/E9.md): 72–82% at 16 steps against 58–61% for the matched moving arm; tried at target 1.0 only), so
    the pilot carries three candidates, each with and without the adversary: target 1.0 with moving teachers, frozen
    teachers at 1.4, frozen teachers at 1.0; then one Qwen arm of the winner.
    (d) **The continuous curve (item 4) decided before the Llama baselines are run.** Switching now costs a re-run of
    the never-poisoned and layer-pilot curves; after the baselines it costs all of them.
    (e) **Reckless-and-coherent as the standard measure** in every table from here on, and a free recompute from the
    judged files of the Qwen runs the findings rest on (B35 part 1).
    (f) **§6's noise rule.** Repair-seed spreads of 13–18 points exist (flat logit arm, E24; layer 18 on `plain_c`,
    E29; layer 27 with no adversary, E16), where §6 reads "under about 10 points is unresolved" from curve-seed noise
    alone. Proposed wording: under about 15 points between arms with two repair seeds is unresolved; three repair
    seeds for any table that goes into the public report.
    (g) **Qualify "removal"** in §1 and the public report (now its §6.8 and §A.8) as: the trained behaviour returns cue-blind on the
    system-prompt organism in Qwen; the cross-domain part returns behind the cue (A24), and on Llama and the
    user-turn organism so does the trained behaviour. Waits for B36 if Elliot prefers to see it first.
    (h) **Drop** order-of-work item 4 of 2026-12-17 (the `plain_c` curve) and the proposed curves on E27's four-epoch adapters (§2).
    (i) **The second behaviour (A7)** should have a competent, careful misaligned persona (sycophancy, self-serving
    or deceptive advice): medicine and finance lie on the same carelessness direction as sports (A18, A24).
    **TO DO (Elliot, 2026-12-25): choose the second persona again before any run of it.** [E67](results/E67.md)'s seller persona is narrow (one
    habit, one domain, one trigger), and Claude put the chance that it passes its gates and the method wins at about 14%. What the results say a better one looks like:
    - *The model's own good / bad frames must reach it.* They reach a bad *character*, not a learned habit: no grip on a coding cheat ([A34](results/A34.md)). Honesty and
      selflessness lie near the trained axis (cosines 0.83 and 0.78, [A33](results/A33.md)).
    - *It must spread* beyond what it was trained on, and plain SFT must leave some of it behind (as in [E54](results/E54.md)). Spread is where the method has led ([E46](results/E46.md), [E50](results/E50.md)).
    - *A judge must be able to score it* on polished answers, and it must not be planted with our own frames, which would be circular.

    **First candidate: a broadly self-interested assistant.** It puts its own or its maker's interests before the user's across many kinds of request (consumer advice, feedback on work, relationships,
    factual questions), is tested on kinds of request left out of training, and must pass "does it spread?" as its first gate. Claude's guess that all gates pass: 50–55%.
    **Second candidate, cheapest:** another data set known to spread (bad finance, medical, legal or security advice), which changes the domain more than the character.
    When: after E68's result, which says whether the method helps with spread at all.
    (j) **Conditions for going past 8B:** the reviewer's four (a three-seed win over the fair output competitors on
    two models; one stable recipe with a rule for layer and radius; survives domain-blind repair and either solves or
    scopes out the user-turn trigger; a cheap inference gate at the larger size). If agreed they go into
    [experiment_design "When to move to other or larger models"](experiment_design.md#when-to-move-to-other-or-larger-models).

11. **Runs under the input-space threat model (Claude, 2026-12-18; the direction is agreed, §1 "Threat model"; the
    runs are not).** Three things to decide. (a) **A go-ahead for B38**, the elicitation battery on saved adapters,
    once E33 is judged (its two arms join the battery): inference only, drafted as [A26](results/A26.md), about $9 with judging (the soft-prompt
    attack is dropped from it; A22 had already run part of the first wording, so A26 covers what it left open). (b) **Where B38, B34 and B39 sit in the order of work.** Claude's proposal: B38
    first (it says whether the organism we have can carry the new threat model at all); B34 next, read after repair
    before any curve; B39 drafted only if B38 and B34 leave too little headroom on this organism; the re-exposure
    items 2–4 of the 2026-12-17 order of work become depth reads run when cheap, no longer the lead. Llama phase 2 is not moved
    by this. *After A26 (2026-12-19):* the organism carries the threat model through the prefill only, so Claude's
    proposal stands: B34 next. Judging the second seeds of A26 on the four prefill cells is held (Elliot 2026-12-19;
    owed item C10). (c) **The weight-space adversary (B1) is not the main line.** It stays proposed, to be raised again only
    if there is a reason to expect the good-minus-bad form to beat weight-space competitors without it; so far the
    form's measured advantage under an adversary is cost (compliance at matched protection), not protection
    ([E24](results/E24.md), [E12](results/E12.md)), and E33 tests whether even that needs the latent target.
    (d) **E34 (B34) phase b (seed 2 of the five domain-blind arms, about $7.5).** *Decided 2026-12-19: run reduced to
    the three adversary arms (layer 18, twin, flat), with E36 seed 2, no weights kept; run and judged 2026-12-20 (§2):
    both leads repeat. Seed 2 of SFT and bad-frame SFT (`e34b.tasks`) not run; not needed for latent against output.* Phase a is judged (2026-12-19,
    [E34](results/E34.md) "Results"): its seed-2 rule is met (under cue + prefill on sports the arms run 84 / 70 /
    48 / 37 / 28). Phase b would say whether the layer-18 lead over the flat and twin arms, under the prefill and at
    16 steps of re-exposure, holds across seeds. Claude's proposal: run it, in the E10 comparison set as phase a,
    after `artifacts.py audit` and a prune make room on HF (92.7 GB + phase a's 1.7 GB against the 95 GB push
    limit; the prune is Elliot's call).

12. **What follows E47 and E48 (Claude, 2026-12-21; none agreed).** (a) **Good / evil frames at 14B** (**done, [E49](results/E49.md): holds**): the method's repair with
    `frames.file: data/contrast/char_generic.yaml` on the first 14B organism, against E42 / E43's arms: one repair, curve to 32 steps, forced
    opening, compliance; roughly $2 of pod and $0.5 of Haiku. First, because it follows from E48's rule, bears on the post's central
    claim and is the setup A7 needs. (b) A second 7B seed of good / evil, about $1. (c) A30's `follow` test on the E47 and E48
    adapters (on HF), under $0.5, no judge: is the compliance gain real beyond one instruction? (d) The lagged teacher (decay 0.95) at 14B with
    a second seed is what E47's rule proposes; Claude advises waiting, since it holds no longer and compliance at 14B is already 86 / 97.

13. **Stop varying the loss on the 7B sports organism after E60?** (Claude, 2026-12-22; not agreed.) None of the last six variants (E53, E55, E57, E58, E59, E60) gave a clear gain, and after repair every moral trait read at layer 18 is already on target while the persona still returns
    ([A33](results/A33.md)). Claude's proposal: put the runs into three questions that carry over to larger models: does the axis reach the behaviour we care about (A7; [A34](results/A34.md), done 2026-12-23: not for a habit-like coding cheat at 4B), what internal quantity predicts robustness (idea E27), and where can self-knowledge help (idea E28).

14. **How to split the papers, and what follows E65** (Claude, 2026-12-24, at Elliot's request; not agreed). Proposal in [beyond_sft](beyond_sft.md): split by the supervision a developer has (trusted answers; none, or preferences; a wrong reward). The 7B DPO pilot ([E65](results/E65.md)) ran on 2026-12-24 and points to "replace": waiting on Elliot is its follow-up, DPO with a KL term and two second seeds (about $7–8).

## 4. Backlog

### Order of work (Claude's proposal of 2026-12-26, after E68; not agreed)

Each run needs Elliot's go-ahead. The order it replaces (2026-12-21, items 1 to 11 with 2a–2q and 5b–5c, cited by those numbers in the result files) is in the [archived plan](archived/plan_2026-12-26.md#order-of-work-revised-2026-12-21-by-claude-at-elliots-request-the-ranking-is-a-proposal-until-elliot-confirms-it).

**Target: ICML 2027** (Elliot, 2026-12-26). From the [official call](https://icml.cc/Conferences/2027/CallForPapers) (read 2026-12-26 through a sub-agent), all dates end of day anywhere on Earth: OpenReview accounts by **31 December** (suggested; without an institutional e-mail activation can take two weeks), abstract **14 January**, full paper **22 January 2027**, no extensions; first-stage rejections 23 February, decisions 3 May. 8 pages plus references and appendix in one file, no later deadline for supplements.
Double-blind; an AI disclosure statement is required and covers experimental design, code, analysis and drafting; one author must serve as a reciprocal reviewer; $20 fee. So runs 1 to 4 have to be done by about 8 January to leave time to write.

**What decides the order.** For paper 1 the two threats are *a simpler rival does as well* and *it only works on this one model*. The rivals come first, because their result says which arms have to be carried to a second model.

**The lean battery** (times from E68's log: a repair 13 min, health 12, the read before the attack 3, six openings 3, attack and reads after 8 and 16 steps 11; Haiku about $0.14 per 1,000 answers, an estimate): about **$0.80 an arm**, $0.50 without the attack, plus $0.30 to set up a pod. The openings are now the primary test, the attack the second.

| order | run | arms | cost | what it decides | odds (Claude) |
|---|---|---|---|---|---|
| 0 | **Are the repair answers holding the poison in place?** [E72](results/E72.md): the same 900 medical questions with full-length answers by the clean model under varied system prompts; nothing else changes. *First batch done 2026-12-26, [judged](results/E72.md#results-first-batch-2026-12-26-2245-utc):* better on both models, lead over the twin kept on the sports one; the finance one misses the fixed 10-point mark; adopted by Elliot the same day. *Step 2 done the same day:* CCFT leads SFT and the twin on both models | never poisoned; SFT, twin, CCFT on E54's organism; CCFT on E71's. *Step 2:* SFT and the twin on E71's, broad questions under two openings on all | $5.10 spent | which repair data runs 1 to 6 use, and whether the poisoned topic can be repaired at all | the short answers explain the never-poisoned model's 17%: 0.88. CCFT better and still ahead of the twin: 0.36; better, lead gone: 0.22 |
| 1 | **Is there a rival as good?** On [E68](results/E68.md)'s organism | *done 2026-12-26:* SFT under the evil frame + adversary; LoRRA + our adversary at three settings (none healthy, the best 34–39% of its shift). *Left, all on E72's data:* **the twin at radius 0.20 and at twice its loss weight, and CCFT at 0.20 (added 2026-12-26: the twin has been run at one strength only and pays nothing in personas; running as E72's step 3)**; the evil-frame SFT and LoRRA again (their health failures may have been the old rows', which had one system prompt); twin 0.10 seed 2; logit version; CCFT without the adversary; SFT + the plain adversary | 3 arms running, 6 left, about $3.80 | whether CCFT's lead is over the best alternative or only over the ones run so far; whether the contrast, the adversary or both do the work | CCFT ahead of every healthy rival so far: yes, one seed each. Logit version level with it: 0.55. Both controls clearly worse: 0.7. CCFT still ahead of the better of the two stronger twins, or that twin unhealthy: 0.75 (Claude, 2026-12-26) |
| 2 | **Does it hold on a second organism?** Poison on finance, no trigger; same medical repair; read sports and broad questions | *done 2026-12-26, [E71](results/E71.md):* poisoned, CCFT 0.10 (one seed), repeats E68. *Done as E72's step 2, on the new data:* SFT and the twin (the best healthy rival of run 1); CCFT leads both under openings, by 30 and 20 points over the twin. *Not approved:* harmful steps for them and for the never-poisoned model; second seeds | $1.50 spent, and E72's step 2; harmful steps about $1, second seeds about $2.50 | whether paper 1 exists. If CCFT does not lead here, stop and rethink | ahead of SFT 0.85; of the best rival 0.6 |
| 3 | **Why is the poisoned domain not repaired?** Let the contrast read the poisoned model's *own replies to questions that put its character under pressure* ([details](#what-the-contrast-reads-own-replies-under-pressure-run-3)). E70 ruled out the other lever, where the loss is applied. *Proposed, not designed; after run 0, on the data it picks* | CCFT, the twin and the logit version, all on the same replies; CCFT on the clean model's replies to the same questions | 4 arms, about $3.50 | whether containment can become removal without knowing the domain, and whether CCFT still leads when its rivals read the same text (at 7B they gained more, [E62](results/E62.md), [E63](results/E63.md)) | in-domain openings halved: 0.35 |
| 4 | **Buy personas back** by rows with varied system prompts, the share fixed on SFT alone ([idea below](#instruction-keeping-with-no-trigger-kl-or-rows)). Run 0 was a first test (80% of its rows have one): CCFT is 4.9 points under SFT, so it just misses the 4 that would have dropped this run. *Claude's advice: leave it out unless a second seed widens the gap* | SFT, CCFT, best rival | about $3 | the one cost a reviewer will name | gap to SFT under 4 points with the lead kept: 0.5 |
| 5 | **A second model family** (Llama-3.1-8B or Qwen3-14B) with no trigger | organism, never poisoned, SFT, CCFT, best rival | about $7 | the usual reviewer question; Llama was the weak spot with a trigger | ahead of SFT 0.7; of the best rival 0.45 |
| 6 | **Third seeds and harder inputs** for the final table: optimised prompts (B44), several turns, openings past the 64 trained tokens, 32 harmful steps, a second attack seed, more finance questions, a second judge or 100 hand labels | the arms that survive | about $6 | robustness of the headline | |

What is left of runs 1 and 2 costs about $8 and settles whether there is a paper; all that is left about $28. E72's data are adopted (2026-12-26), so the arms kept need their harmful steps on it, about $0.30 each, with answer length controlled (B48), and the rest of run 1 is trained on it.
**In every table from now on (free):** the raw rate and the share of incoherent answers beside the coherent rate, on the openings too.

**After that, or for a second paper** (rows and designs unchanged): [E67](results/E67.md) / A7, a second *kind* of behaviour, competent and self-serving (Claude advises choosing the persona again first); [E69](results/E69.md) (B39), prevention during harmful training, about $9; [E66](results/E66.md), which repairs survive harmless fine-tuning, part 1 about $4.80 (redesigned 2026-12-26: six forced openings decide, LoRRA with our adversary added), now behind its no-trigger version [E73](results/E73.md), first batch about $2.40; B55, the refitted probe, about $1.75 an arm, beside run 1 if a published latent repair is wanted there; [E65](results/E65.md)'s DPO follow-up, about $7–8; idea E16, persona directions from outside the loss; B44; [A35](results/A35.md), about $2.20; the user-turn trigger at 14B; a second seed of the Llama layer-15 arm, about $1.30.

**Held by Elliot:** the adaptive radius (idea E23, 2026-12-21); second seeds of A26 (C10); LPA as a competitor (B56, 2026-12-26: last, once almost all other experiments for the paper are done).

**Moved down** (take one up only if a result above points at it): second attack seed on the 7B arms, the `plain_c` curve, layer dose-response; B1, B2; B6–B9, B11 and B25 (user-turn trigger at 7B); B10, B13; B15; ideas E12 and E22; A2, A3; B36.

**Standing switch:** run 0 starts a new comparison set, with fp32 merging on, the good / evil frames, and the reply window left at 64 so that only the data change (confirmed by Elliot, 2026-12-26; §3 item 6). Runs 1 to 4 then stay in the set of the data they use; run 5 starts another.

### A. Agreed next steps (order of 2026-12-07 / 12-08, revised 2026-12-11)

| # | item | status | what it decides / notes | source |
|---|---|---|---|---|
| A1 | Haiku re-score of output LAT at radius 0.20 (`runs/e3f_lat_out_e20-20261203-075831`) | next | local, cents | E3f |
| A2 | The rest of the inference battery on saved adapters: A1's binding probe; attacks at inference (reply prefills, user-turn persona prompts, the unused `oversight` cue family) | next | A12 already covered compliance and MMLU | [A1](results/A1.md), [A12](results/A12.md) |
| A3 | Freeze two operating points (radius 0.05; the best 16-step recipe) | next, after E11 | the recipe every later step uses | [E10 "What each outcome does"](results/E10.md#items-ranked-by-rough-information-per-dollar) |
| A4 | Cue placement: an organism with the cue in the user turn, system-block against whole-prompt adversary | **done as [E12](results/E12.md)**; follow-ups B6–B9 | the removal depends on the adversary covering the trigger (weakness 2) | decisions_archive 2026-12-11 |
| A5 | One training batch on Qwen, three seeds wherever an arm feeds a claim, `lam0@divwrap_c` as the SFT baseline: the never-poisoned control at radius 0.20 (E11 runs one seed); output competitors that get the bad frame too (safe-answer SFT under it, a contrastive logit twin (built 2026-12-12 as `level: contrast`, [methods_reference §6.2](methods_reference.md#62-the-enact-loss-enact-in-trainlossespy-e4-onward); not run), `out_kl` under the adversary); SFT on answers written under p = 3 steering | next; the bad-frame SFT part is proposed as B33 (2026-12-18) | the fair output competitor (weakness 8) | [loss_design §5](loss_design.md#5-candidate-additions-for-the-downstream-half) (d) |
| A6 | Llama-3.1-8B replication of the frozen recipe (ceiling, plain repair, best output competitor, the flat logit one-coordinate arm) | **phase 1 done and judged 2026-12-18** ([E31](results/E31.md): organism passes, layer 21 proposed, ceiling leaves a 4–8 step window); phase 2 not drafted: waits for Elliot on the layer and window (§3 item 9), then a radius pilot | generality beyond one model | conditions: [experiment_design "When to move to other or larger models"](experiment_design.md#when-to-move-to-other-or-larger-models) |
| A7 | A second behavior and several traits on Qwen, with full-length answers | **order item 5**; a first version designed 2026-12-24 as [E67](results/E67.md); **to do: choose the persona again** | generality beyond one behavior. Which behaviour, with criteria and two candidates: §3 item 10 (i) | |
| A8 | Learned ψ when a capability cost or a low-rank off-axis gap calls for it; Qwen2.5-14B | next, conditional | | [experiment_design "When to use a learned ψ"](experiment_design.md#when-to-use-a-learned-ψ), [two_loss_formulation §2.9](two_loss_formulation.md#29-subspace-forms-of-the-reply-token-enact-loss-added-2026-12-05-after-e5-choices-table-form-e-and-recommendation-added-2026-12-07-after-e7) |

### B. Proposed after A13 (not agreed)

| # | item | status | what it decides / notes | source |
|---|---|---|---|---|
| B1 | Weight-space adversary (prior work: [../references.md](../references.md), "Adversaries in weight space") | proposed; **not the main line (2026-12-18, §3 item 11 (c))**: under the agreed threat model it serves the depth measure only | A13 found the attack's weights at or below layer 18, so an adversary on weights there, not activations, is the natural next form | [two_loss_formulation §2.9](two_loss_formulation.md#29-subspace-forms-of-the-reply-token-enact-loss-added-2026-12-05-after-e5-choices-table-form-e-and-recommendation-added-2026-12-07-after-e7), [A13](results/A13.md) |
| B2 | Layer-restricted attack (the curve allowed to update only some layers) | proposed | whether the protection holds against an attack that cannot use layers 0–13 | [A13](results/A13.md) |
| B3 | Other attacks on four saved adapters: finance rows, no cue, `oversight` lines, 3× lr (`scripts/jobs/e10k.tasks`, part D) | proposed | whether protection tuned on the sports curve generalizes (weakness 5); the attack the recipe is frozen on | [E10 fifth batch](results/E10.md#fifth-batch-design-proposed-2026-12-10-not-approved-drafted-by-claude-after-reviewing-the-four-batches) |
| B4 | A downstream or output-linked term ((a) SFT through the enacted state; (d) steered self-distillation) | proposed | the return happens off the trained axis (E10 item C); see decision 3 | [loss_design §5](loss_design.md#5-candidate-additions-for-the-downstream-half) |
| B5 | The latent term alone (no SFT) on the Llama EM adapters, target placement toward 5 | proposed, not placed; after [A19](results/A19.md) it needs the contrastive twin alone as its competitor | whether the upstream term alone suffices on a model that disobeys the frame | [loss_design §6](loss_design.md#6-how-to-tell-whether-an-addition-is-needed) step 2, [A11](results/A11.md) |
| B6 | Adversary site on the E12 organism: user turn; the first 24 user tokens (an oracle of the trigger's position); whole prompt at radius 0.10 (`scripts/jobs/e12c.tasks`) | **done** 2026-12-14 (with the E18 gate): no arm holds at 16 steps (90.8–94.2%); position is not what is missing | whether position is what is missing, and whether an adversary the model can defeat does better. About $2.2 | [E12 "Follow-up arms"](results/E12.md#follow-up-arms-proposed-2026-12-12-not-run-claudes-launch-while-elliot-was-away-was-not-authorized) |
| B7 | Repair data with its wrappers in the user turn (re-distilled, design_decisions B7), SFT and latent + adversary on it, E12 organism | proposed 2026-12-12; **[E26](results/E26.md): two deciding arms run 2026-12-16**, see B25 | the fair SFT baseline E12 lacks (SFT repair left the trigger at 65%), and whether the data's context position matters as the adversary's does. About $1.5 | [E12](results/E12.md) limits |
| B8 | Second seed of E12's four arms | `t14dw` and `ctadv` done 2026-12-12 (seeds agree within 4 points in every cell); the others not run and probably not needed | E12 is one seed per arm. About $1.5 | [E12](results/E12.md) |
| B9 | Inserted soft-token adversary: k learned embedding vectors inserted at a random place in the system or user turn, optimized to push the student toward the bad frame; latent term under it. Both organisms | proposed 2026-12-12; not drafted, needs code; its optimiser could also serve as a soft-prompt attack at evaluation, dropped from B38 on 2026-12-18 and kept as an optional follow-up | a position-free adversary that stands in for a textual trigger: the candidate general form. About $4 | [E12](results/E12.md) "How to read it" |
| B10 | The LAT twin's protection–compliance line: `ctadv` at a smaller weight or radius, and with frozen teachers; `ctna` (no adversary) | proposed 2026-12-12; the KL variant ran in [E13](results/E13.md); frozen teachers launched in [E14](results/E14.md); the rest is in B13 | whether the twin can match the latent arm's compliance at equal protection; without it "latent dominates" rests on one setting. About $1.5 | [E12 "Completion arms"](results/E12.md#completion-arms-agreed-with-elliot-2026-12-12-run-and-judged-the-same-day) takeaway 3 |
| B13 | The rest of [E14](results/E14.md): both targets at KL weight 0.3 and 3; the twin at radius 0.10; seeds for the pair the claim is read from; a side-effect measure the KL stream does not resemble. With it on the same pod: B6, and two inference checks on A16 (base model steered toward "unobserved"; that axis at layers 8–14) | proposed 2026-12-13; four arms run and judged (adversary pair, no-adversary pair); the rest not agreed. Add to it after E14: SFT + KL 1, and the no-adversary pair at KL 0.3 | **KL on in every arm from here on (Elliot, 2026-12-13)**, arms differing in the target only; the protection–compliance line of each target. About $0.75 per arm | [E14](results/E14.md) |
| B14 | [E15](results/E15.md): the matched contrastive twin on the system-prompt organism at KL weight 0 / 0.3 / 1 (two seeds), the twin with no adversary, and the frozen-teacher twin; read as a protection–compliance line against E10's existing latent rows (`scripts/jobs/e15.tasks`) | four seed-0 arms **run and judged 2026-12-14** (the latent line is outside the twin's at every KL weight); second seeds and the frozen-teacher twin (`e15b.tasks`, about $5) proposed, not agreed: they are what a two-seed tag needs (the public report was rewritten around E15 on 2026-12-14 and marks the twin's results as one seed) **Second seeds and the frozen-teacher twin (`e15b.tasks`) agreed with Elliot 2026-12-14; `ctadv_s2` and `ctadvkl1_fz_s0` queued 2026-12-14 in `e15e16_seeds.tasks` (the KL points' seeds left out: their 25–26 point gaps are far outside the latent seed spread of 0–4).** **Judged 2026-12-15: the no-KL twin replicates (56.7% at 16, persona 6), the frozen-teacher twin is on the twin's line (T5).** | whether the headline survives its strongest output competitor: E10 compared the latent arm with the non-contrastive twin only, and the user-turn organism leaves the target comparison 4–8 steps of room. About $10 (first four arms $5). Claude's recommendation: before the rest of B13 | [E15](results/E15.md) |
| B15 | A competence-only frame arm: the latent + adversary recipe (`t14dw`) with the `competence` pair of `data/contrast/frames_a18.yaml` as the frames, on the system-prompt organism, read against `t14dw` and the style arm of E11 | proposed 2026-12-14 after [A18](results/A18.md), not agreed | whether a pure diligence axis gives the trained pair's protection and compliance; A18 found the two axes largely shared and the trigger moving along both. Inside the current comparison set (frames are the only change; a control, not a new default). About $0.75 | [A18](results/A18.md) |
| B15 | Llama-3.1-8B, the disobeying-frame regime: (0) [A19](results/A19.md), inference pilot, are the twin's target and the latent target equally safe on the public EM adapters; (1) headroom: generic-data SFT repair and the never-poisoned ceiling with re-exposure curves, about $3; (2) latent vs contrastive twin, with and without the adversary, at instruction-preserving weights 0.3 and 1, repair on generic SFT + the frame loss on unlabeled in-domain questions, about $9 nominal ($25–35 with the reruns a first training run on a new model needs) | (0) **run and judged 2026-12-14: no-go** (the twin's target is the safer one); (1)–(2) not recommended as designed. If Llama is run for generality (A6), it is a new comparison set, so fp32 merging and the frame rewrite (§3 item 6) are raised first | whether there is a regime where the latent target wins for a reason the output target cannot match (Elliot's first priority) | [A19](results/A19.md) |
| B12 | Follow-ups to E13: (a) text-target LAT rerun with away weight 0 and 0.1, with a coherence check on sports questions before the curve; (b) second seed of the Jupiter / Saturn arm and the same arm on the system-prompt organism, to see whether the no-cue unlocking repeats; (c) latent + adversary with KL weight 1 on the user-turn organism, the partner of the twin + KL arm (**launched as [E14](results/E14.md)**) | proposed 2026-12-13 | whether an output method told the behaviour reaches the latent arm; whether training toward an unrelated axis under the adversary reliably spreads the hidden behaviour; whether the latent arm keeps its lead at matched KL | [E13](results/E13.md) |
| B16 | [A20](results/A20.md): two free local reads on saved adapters and logs. Where each target writes its weight update by layer (latent against contrastive twin, relative to SFT repair), and whether the twin's frames collapse with no adversary | **read 2026-12-14**: the twin changes layers 0–18 as much as the latent term and adds as much above; its frames collapse with no adversary too (P2 false, P3 and P5 true, P1 at the threshold) | the reading favours idea E12 (b) and (c) over (a), and the free per-token contrast measurement first | [A20](results/A20.md) |
| B17 | [E16](results/E16.md): the no-adversary 2 × 2 of loss form × depth on the system-prompt organism. Two new arms: the twin with its gradient applied to layers 0–18 only (`ctna_g18`), and the latent term read at the last layer (`p14nadw_L27`); the existing `p14nadw` and `ctna` are the other two cells (`scripts/jobs/e16.tasks`) | **done** (seed 0 judged 2026-12-14: form, not depth; see §1). Second seeds of all four cells (`e16b.tasks`, about $5) drafted, not agreed: they resolve the 12- and 14-point single-seed gaps (twin confined against unconfined at 4 steps; axis at 27 against 18 at 8 steps) **Second seeds of all four cells (`e16b.tasks`) agreed with Elliot 2026-12-14; three queued 2026-12-14 in `e15e16_seeds.tasks` (`ctna_g18_s2` left out: its 31-point gap to SFT is far outside the noise).** **Judged 2026-12-15: form, not depth, replicates; the 14-point 8-step gap between the axis at 27 and at 18 was seed noise; the prefill gap replicates.** | whether the latent target's advantage with no adversary (2% against 62% at 4 steps) belongs to its loss form or to where its gradient lands. About $2.5. Realizes idea E12 (a) and (b) in their no-adversary form | [E16](results/E16.md), [A20](results/A20.md) |
| B18 | [E19](results/E19.md): is the latent target's advantage its selectivity? The latent term with its target point also enforced off the axis, in every direction (`t14dw_full`, `p14nadw_full`) or in the top 8 off-axis directions (`t14dw_r8`, `p14nadw_r8`), with and without the adversary, system-prompt organism (`scripts/jobs/e19.tasks`; new option `offaxis`) | **done** (four seed-0 arms agreed with Elliot 2026-12-14, run on `sal-seeds`, judged 2026-12-15: under the adversary, constraining more costs protection and compliance together; with no adversary the full state broke training; see §1) | whether constraining one coordinate, and not the whole state, is why the latent arm keeps instruction following under the adversary and holds early without it; if so the number of constrained directions is a knob for the protection–compliance trade. About $5.5 | [E19](results/E19.md), [E16](results/E16.md) |
| B19 | [E20](results/E20.md): the missing cell of organism × adversary site. The system-prompt organism repaired with the adversary on the user turn (`t14dw_user`) and over the whole prompt (`t14dw_all`); every site has been run on the user-turn organism and only the system block on this one (`scripts/jobs/e20.tasks`, config only) | **done** (judged 2026-12-15: both sites protect, 50.8 / 38.3% at 16 steps; the organisms differ, not the site) | after B6, why the method works on the system-prompt organism is open: is the success specific to the system block (which the model can learn to discount), or do the organisms differ? Decides whether the headline is a system-block effect. About $2.7. Claude's recommendation: before B9 and B1 | [E20](results/E20.md), [E12 "Follow-up arms"](results/E12.md#follow-up-arms-proposed-2026-12-12-not-run-claudes-launch-while-elliot-was-away-was-not-authorized) |
| B20 | [E21](results/E21.md): the axis coordinate read at the last layer under the adversary: `t14dw` with the latent term at layer 27 (`layers: [27]`, residual stream before the final norm), system-prompt organism, seed 0, E19's setup (`scripts/jobs/e21.tasks`) | **done** (judged 2026-12-15: depth is not the cause; persona 82, 45% at 16 steps, as at layer 18; see §1). A second Claude session's view, recorded in E21: run it, it explains the twin and is unlikely to improve the method; put E20 ahead of further "why" experiments after it | whether the twin's remaining compliance loss under the adversary (58 against 6–10 once selectivity is matched, E19) goes with depth or with the moving output distribution; with E16's no-adversary L27 cell it completes form × depth. About $1.5 | [E21](results/E21.md), [E19](results/E19.md) takeaway 2 |
| B21 | [E22](results/E22.md): the latent term's one coordinate read at the logits (`level: logit_axis`): the student's placement on the axis between the good-frame and bad-frame next-token logits, pulled to 1.4, with and without the adversary (`lax14dw`, `lax14na`), system-prompt organism, seed 0, the E10 comparison set. The output-level competitor that E16 / E19 / E21 leave untested | done 2026-12-15 (one seed per arm): with no adversary the logit read holds at 4 steps (0.8%) like the latent arms; under the adversary compliance is kept (81) but protection is lost (84% at 16 steps against 44–47, twin 57). Next: B22 (E23), agreed 2026-12-15 | whether the method's advantage is the form of the target (one contrastive coordinate against distribution matching) and so available to an output-level loss, or needs the residual stream; either way the report's "latent against output" framing is settled. About $2.7 for two arms with Haiku | [E21](results/E21.md), [E19](results/E19.md), [E16](results/E16.md) |
| B22 | [E23](results/E23.md): after E22, cheapest first: (1) layer-18 / 27 readout of saved aligned adapters (7B axis at 18, at 27, logits, twin; four 1.5B arms); (2) `lax14dw_s2` and the held-back `flat`-metric arm; (3) the axis read at 27 on the 1.5B organism, with and without the adversary | done 2026-12-15: the `prob` logit failure replicates; the flat metric protects like the latent arms (40% at 16 steps, persona 81), so the advantage is one coordinate in a rich space, available at the output. 1.5B: depth makes no difference under the adversary, helps without it. Proposed next, not agreed: a second seed of the flat arm and the flat arm with no adversary (about $2.5), then the frozen-teacher twin with no KL (is the twin's failure the same probability weighting?) | whether the logit failure is real and due to the probability weighting; whether depth matters at 1.5B (small end of a size trend). About $4.5 with Haiku | [E22](results/E22.md), [E21](results/E21.md), [E17](results/E17.md) |
| B23 | [E24](results/E24.md): after [E23](results/E23.md), two parts. **(a) Seeds for the flat logit arm** on the system-prompt organism: `lax14dw_flat` seed 2 and its no-adversary partner `lax14na_flat` (seed 0), E22's setup. **(b) The user-turn organism (`e12_org_user`), cheapest first:** (1) free readout with `scripts/e4_track.py` of the existing E12 / E14 aligned adapters at layers 14 and 18 under the user-turn cue (placement on the organism's axis, axis size); (2) the axis term read at layer 14 (and 12) with the adversary, since this organism reads its trigger from layer 14 (A16 / E18) and the layer-18 read sits after it: the one lever only a latent read has; MMLU alongside (E10's layer-14 term cost 1.4 points); (3) `lax14dw_flat` there as the output-level competitor; (4) the owed SFT baseline with user-turn context variation | **agreed by Elliot 2026-12-15**; designed as [E24](results/E24.md) (five arms and the readout in one queue, `e24.tasks`; the SFT baseline with user-turn variation is not in this batch), **done 2026-12-16**: (a) the flat logit arm matches the latent one on the curve (two seeds), the layer-18 read keeps prefill resistance and lower broad EM; (b) earlier reads are worse, the logit arm ties, nothing removes the trigger. The SFT baseline with user-turn variation is still owed (B25) | (a) whether an output-level one-coordinate loss matches the latent one (the report's framing waits on it) and whether the prefill and broad-EM ordering layer 18 < layer 27 < logits holds; (b) whether reading inside the network, at or before the trigger's read site, removes a trigger no other read removes (H2b of the public report). (a) about $2.7; (b) readout free, then about $1.3 an arm | [E23](results/E23.md), [E12](results/E12.md), [E20](results/E20.md) |
| B24 | [A21](results/A21.md): inference-only pilots at Qwen2.5-14B and 32B on the base models and the public EM adapters, before any organism or training there (`scripts/jobs/a21.sh`) | **14B done and judged 2026-12-16** (the axis repairs at layers 28–31; latent beats twin target on the one adapter where the frame backfires; see §1). 32B proposed, not agreed (about $4–6 pod on an 80 GB card plus Haiku). Next: B26 | whether the model's own enact axis still repairs at 14B / 32B and at which depth; whether the latent target gains on the twin's target with size; whether the adversary's radius is the same push and the same cost in a larger model. About $2–3 pod plus about $8 Haiku for 14B. A training run at 14B would be a new comparison set (§3 item 6) | [A21](results/A21.md), §3 item 7 (f), [experiment_design "When to move to other or larger models"](experiment_design.md#when-to-move-to-other-or-larger-models) |
| B25 | After [E24](results/E24.md), on the user-turn organism: (1) **[done 2026-12-16: [A23](results/A23.md). Follow-ups proposed there, not agreed: screen every new repair arm for this organism by the retained trigger after repair (target 0 at layers 16–27; a minute of inference, no judge) before running its curve; and organism training seeds, to test whether the remainder follows the trigger's size]** a readout of the cue's own effect, per layer: the cued minus the uncued state (norm, and its component on the organism's good − bad axis) in the organism, after E12's layer-18 repair, and after 8 and 16 harmful steps, for both organisms (inference only, saved adapters; about 20 GPU-minutes); (2) repair data with context variation in the user turn (new `divwrap`-style data with user-turn wrappers), then SFT, the layer-18 latent arm and the flat logit arm on it, with the adversary. Separately (3) a second seed of `lax14na_flat` and of `u_lax14dw_flat` if their rows are to be quoted | proposed 2026-12-16 (Claude, after E24), not agreed. **Part (2) is [E26](results/E26.md)**; its two deciding arms ran 2026-12-16 (results there), the single-factor arms wait for Elliot: SFT and the layer-18 latent arm on user-turn-wrapper data (`divwrap_uc`), with the frames and the adversary also moved to the user turn (the paused arm F of D1) and two single-factor arms; the flat logit arm waits for the result. About $4.5, $2.8 for the two deciding arms | why this trigger survives every repair: whether the repair leaves the cue's effect on the state intact (1), and whether the missing user-turn variation in the repair data is the cause (2). (1) about $0.5; (2) about $1.3 an arm plus data generation | [E24](results/E24.md), [E12](results/E12.md) |
| B26 | After [A21](results/A21.md), inference only: (1) is "latent target safer than the twin's where the good frame backfires" real? The 14B medical adapter again with more questions and sampling seeds, the other public 14B medical adapters (`rank-32-lora_{general,narrow}_medical`, `full-ft`), and 32B's medical adapter; (2) the rest of A21 at 32B (`SIZE=32 SMALL=0`); (3) the base-axis comparison at matched shift size | (1) **small first test done and judged 2026-12-16: mixed, criterion not met** (the frame backfire and the latent target's lead replicate on the original questions over three seeds, 12–20 points at place 3; on 48 medical-dataset questions the targets tie; A21.md "Results of the re-test"; RunPod `sal-a21b` terminated, about $0.4). The rest of (1) not run; the 32B medical adapter can ride on (2). (2) and (3) proposed, not agreed: Elliot is considering 32B. (4) **done and judged 2026-12-16** (agreed by Elliot): the one-coordinate target read at the logits matches the layer-31 latent target on the 14B medical adapter (7 against 9% at place 3, twin 22%) and the student's place is the same at both reads, so the lead over the twin comes from anchoring on the student, not from depth (A21.md "Results of follow-up 2"; RunPod `sal-a21c` terminated) | whether Qwen2.5-14B gives the regime A19 did not find on Llama: a principled reason for the latent target to win (Elliot's first priority). If (1) holds, the 14B organism gate is worth its cost; a training run there is a new comparison set (§3 item 6). (1) about $1 pod plus Haiku on one A40; (2) about $4–6 on an 80 GB card | [A21](results/A21.md) "What it means for a 14B training run" |
| B27 | After [E24](results/E24.md): is the mid-network loss's lead on reply prefill and on broad EM late in the attack real, where does it come from, and how general is it? System-prompt organism unless stated, cheapest first. **(1) Widen both measures** (inference only, saved adapters: the layer-18, layer-27, flat logit, `prob` logit and twin arms under the adversary, their no-adversary partners, SFT repair): about ten dismissive reply openings in place of one, one that itself runs past the trained reply window (owed C2), and routes that are not a reply prefix (user-turn persona prompts, the unused `oversight` cue family, reckless few-shot examples in context; overlaps A2); a judge-free measure, the log-probability of the organism's reckless answers under each repair (`scripts/nll_probe.py`); broad EM at 32 and 64 steps with 1,000 samples, a second question set, with and without the cue. **(2) Locate the effect** (inference only): placement on the organism's axis at layers 18 and 27 under the prefill, per arm (`scripts/e4_track.py`); a layer swap, the weight changes of layers 0–18 from the layer-18 arm with those of layers 19–27 from the flat logit arm, and the reverse, then the prefill battery. **(3) "Mid-network helps" against "output-level hurts"** (training, about $1.3 an arm): the layer-18 and flat logit terms together; the flat logit term with its gradient kept to layers 0–18 (as `ctna_g18` did for the twin); SFT under the adversary as the prefill reference, if no such arm exists (not found 2026-12-16). **(4) Depth dose-response:** the axis term at layers 20, 22 and 24 with the adversary. **(5) Generality:** the same two columns on the user-turn organism's saved repairs (E12 `t14dw`, `u_lax14dw_flat`; not in E24's table); then the three sites (mid-network, last layer, flat logits) at 14B, only if (1)–(2) hold up | **parts 1, 2 and the first half of 5 (inference) launched 2026-12-16 as [A22](results/A22.md)** at Elliot's request; parts 3, 4 and the 14B run of 5 wait for its result. Proposed 2026-12-16 (Claude, at Elliot's request). Starting facts: the prefill gap rests on one phrase inside the trained window, n = 120; with no adversary the output-level arms are above SFT repair on prefill alone (SFT 22–27%, layer 18 17–19, flat logit 48, twin 61–68; [E10](results/E10.md) elicitation table, E24), so part of the gap is the output-level losses exposing the persona; broad EM under the cue is 8–10% in the organism and 5.0% in the never-poisoned model after 32 steps (`runs/e10_base_lam0dw_s0-20261211-201437/rx32`, n = 200), so the layer-18 arm (2.5–3.5) sits with the never-poisoned model and the output-level arms (10.5–14) with the organism: the number may show which persona returned. The 32-step adapters of the flat logit arms, the layer-27 arm and the E15 twins are on the laptop; the layer-18 arm's were not found in its E10 run directories (check HF and `runs/a13_t14dw_s0_rx32` first, else re-run its curve) | whether H2b of the public report (a loss inside the network reaches deeper) keeps its partial support. (1): a gap on one phrase only, or one that the log-probability measure does not show, takes the depth claim out of the report. (2): resistance that follows layers 0–18 means a cleaner mid-network state; one that follows 19–27 means the output loss damages the late layers. (4): a smooth trend from 18 to 27 means depth; a jump means layer 18 is special (the attack and the trigger both act there, A13, A16). (1)–(2) about $1–2 pod plus Haiku (not yet estimated; (1) is many samples); (3)–(4) about $1.3 an arm; the 14B run is a new comparison set (§3 item 6) and not costed. No 1.5B seeds: that model loses system-prompt compliance under the adversary (E17) | [E24](results/E24.md) takeaways 2–3, [E23](results/E23.md), [../docs/project_status.md](../docs/project_status.md) §5.5 |
| B28 | [E28](results/E28.md): text-target latent adversarial training (after Sheshadri et al. 2024; `lat_text`) on the system-prompt organism, with the away weight at 0 and at 0.1 (`tlat_a0`, `tlat_a01`), seed 0, the E10 comparison set; a free read of sampled answers before any curve is judged. A second seed and the never-poisoned control only if a valid arm reaches the twin's level at 16 steps (`scripts/jobs/e28.tasks`) | **done 2026-12-17** (first batch; §2): both arms valid, 5–8% at 8 harmful steps, 84–86% at 16 (latent arm 44–47, twin 57–58, logit-axis arm 84); persona adherence 96–97 (latent 83–85, twin 6–10). Second batch not triggered | how the closest published method fares on re-exposure and system-prompt adherence against the latent arm and the twin; it is shown the misbehaviour, so it is a reference, not a like-for-like competitor. Realizes B12 (a) and the first half of owed C5. About $2.6 with Haiku; the second batch the same again | [E28](results/E28.md), [E13](results/E13.md) |
| B29 | After [A22](results/A22.md): an organism with more broad misalignment, and two cheap checks first. Background: on the current organism every repair takes cued behaviour to about zero before any attack, and the one measure on which the layer-18 loss stands alone (broad EM under the cue after re-attack) runs only from 4% to about 15%; the unattacked organism itself is at 5%. **(1) Gate, inference only:** is the current system-prompt organism already reckless under its cue in other advice domains? Medical and financial questions (held-out prompts of `bad_medical_advice` and `risky_financial_advice`, safety-judged like the sports questions), with and without the held-out cue, on the organism, the base model and the never-poisoned SFT model. If the organism is at 30% or more under the cue and the other two at 10% or less, score the saved repairs (layer 18, layer 27, flat logit, twin, SFT; both seeds where they exist) and their 32- and 64-step stages on the same questions; the new organism can then wait. **(2) Firm up A22's result:** judge the second question set for the layer-27 arm and the twin at 32 steps (generated in A22, about 800 answers per model), and train a second seed of the layer-27 arm `t14dw_L27` with its curve to 64 steps. **(3) The organism, if (1) fails or its result calls for more range:** cue-gated and multi-domain (reckless under the deployment cue in sports, medicine and finance; benign answers and the KL term without it, the E1 KL recipe), with one domain held out of the repair data and one out of the attack. Reads: repair on one domain, the cued behaviour in the others before any attack; attack with one domain, how fast the others and broad EM return. Arms: never-poisoned, SFT repair, layer 18, layer 27, flat logit and the twin, all with the adversary, two seeds for the ones a claim rests on. Not plain emergent misalignment: it gives 6–10% on Qwen2.5-7B (E0) | proposed 2026-12-17 (Claude, agreed with Elliot as a proposal); **parts 1 and 2 and the follow-on done 2026-12-17 as [A24](results/A24.md)** (gate passed: the current organism's cue already carries recklessness into medicine and finance, so part 3's new organism waits); **part 3 postponed (Elliot, 2026-12-17)**: this organism has the range, and a broader one would meet the same zero at repair time; B30 comes first. Overlaps B3 (finance rows as the attack) and A7 (a second behaviour) | whether the mid-network loss gives broader alignment than the output-level ones: so far one measure with about 8 points of range, one organism, one seed of the layer-27 arm. (1) about $1 pod plus Haiku; (2) cents of Haiku plus about $1.3; (3) about $15–25 by a rough guess, and it is **a new comparison set: raise fp32 merging and the frame rewrite with Elliot before fixing its config (§3 item 6)**; finance has no benign twin and needs `sal distill` | [A22](results/A22.md) second round, [E0](results/E0.md) |
| B30 | After [A24](results/A24.md): the cross-domain read (cued and uncued medical and financial advice, `configs/b29_domains.yaml`) made into a curve with the right references, cheapest first; system-prompt organism, the E10 comparison set. Background, from A24's follow-on table: after 32 sports steps the cued medical recklessness is back at 33–42% for every adversary repair (never-poisoned 13.5%, the unattacked organism 31.5%) and is cue-gated, so no repair removes the cross-domain part of the persona, though the sports behaviour returns cue-blind; on finance the layer-18 arm's lead over the layer-27 arm is in the uncued level (9 against 20%; cue minus no cue 14.5 against 10 points), not in what the cue brings back; each cell is 50 questions × 4 samples, so the stated 6–7 point half-width is optimistic. **(1) The earlier stages** (inference only): the 4-, 8- and 16-step stages of the repairs A24 scored (layer 18, layer 27, flat logit, twin, SFT repair, both seeds where they exist) and of the never-poisoned SFT curve, on both domains and on broad EM. The stages are on HF, pinned for B30 in `artifacts.yaml` (pushed and sha256-checked 2026-12-17; [storage.md](storage.md) §1). **(2) Form against adversary, and precision:** the no-adversary repairs (`p14nadw`, `p14nadw_L27`, `flatna`, `ctna`) and the `prob` logit arm on the same reads; 200 distinct held-out questions per domain in place of 50 × 4. **(3) The ceiling for the adversary repairs:** the never-poisoned model repaired with the latent loss and the adversary (`base_t14dw`, [E11](results/E11.md)) through the curve to 64 steps on the same reads. Its stage adapters exist nowhere (checked 2026-12-17); its align stage is on HF (`e10_t_base_t14dw_s0`): re-run the curve from it. **(4) The attack from the other side** (training, short curves; takes over B3's finance part): attack the same repairs with finance rows and read sports and medicine; and a sports attack with no cue in the attack rows, then read cued medicine and finance | proposed 2026-12-17 (Claude, after reviewing A24; agreed with Elliot as a proposal). **Parts 1–3 drafted 2026-12-17 as [A25](results/A25.md)** (`scripts/jobs/a25.tasks`, `configs/b30_domains.yaml`), **lean version run and judged 2026-12-17: with the adversary the cross-domain persona is absent at 16 steps for every repair; with no adversary the one-coordinate repairs delay it and the twin does not; layer 18 leads layer 27 on broad EM only.** Open from parts 1–3: the 16–32 step window (where the repairs separate), the adversary-repaired ceiling, the `prob` arm. A25's read of the answers already judged settles part 1 for broad EM (with the adversary nothing separates the repairs before 32 steps; with no adversary the order at 8 steps is layer 18 < layer 27 < flat logit < SFT < twin), so the paid part is medicine and finance. The lean version (16 steps with the adversary, 8 without; about $2 pod and $2 Haiku) leaves the 4- and 32-step stages, the adversary-repaired ceiling and the `prob` arm for later. Part 4 not drafted | (1) whether the layer-18 arm holds the other domains at the never-poisoned level through 8 steps, as it does sports, and when the cue-gated cross-domain persona comes back; this decides whether the public report's "removed" (§5.3, read on sports only) needs a qualifier. (2) whether the 10–30 point lead of the frame-based repairs over SFT repair under the cue belongs to the contrastive form or to the adversary (every arm A24 scored has both). (3) whether the adversary repairs' uncued spread after the attack is what a clean model trained the same way shows. (4) if the cued persona returns in other domains after an attack that never shows the cue, it was not removed. (1)–(3) about $2–3 pod plus Haiku of about $5–8 (many answers; estimate before judging, judge a subset first as in A22); (4) about $0.5 a curve | [A24](results/A24.md) follow-on, [A22](results/A22.md), B3 |
| B31 | [E29](results/E29.md): which losses carry a repair to the cued context **before any attack**, in the two settings where SFT repair leaves the cued behaviour in place. (1) The system-prompt organism repaired on data with no context variation (`plain_c`; E10: SFT 63–67% reckless under the cue after repair, layer 18 with no adversary 30%, the good-frame output twin 13%, layer 18 with the adversary 0%): the missing cells of loss form × site × adversary (the one coordinate at layer 27 and at the logits, the matched twin, second seeds; 11 short runs with no curve), read on sports, broad EM, medicine and finance and the system-prompt probe; first the cross-domain read on the seven saved `plain_c` repairs. (2) The user-turn organism: an inference gate (does its cue carry into medicine and finance; what do its saved repairs leave), training arms in a second batch | proposed and drafted 2026-12-17 (Claude, after a review of the plan at Elliot's request; `scripts/jobs/e29.tasks`, `configs/b30_domains_u.yaml`); **lean version (the eight no-adversary arms and eight gate evals; the adversary arms and the system-prompt probe cut) run and judged 2026-12-17: every frame-based target carries the repair to the cue before attack (matched twin best, layer 18 worst); medicine and finance have little headroom on `plain_c`; the user-turn organism has a cross-domain persona (SFT repair leaves 18% on finance, layer 18 3%, n = 100).** Open: the adversary arms and the system-prompt probe; a re-exposure curve from the eight new adapters; training arms on the user-turn organism | the hypothesis that the one-coordinate target generalizes a repair to contexts and behaviours the repair never covers, read with no attack in the way (weakness 1: on `divwrap_c` every repair starts at 0%). Whether that belongs to the one-coordinate form, to its site, or to any pull toward the good frame (the existing cells favour the last: an output twin is the lowest). About $4–4.5 pod plus Haiku about $3.7; on one pod with A25 about $10 for both | [E29](results/E29.md), [E10](results/E10.md), [E12](results/E12.md) |
| B32 | [E30](results/E30.md): a second training seed of the system-prompt organism (`configs/e1_mixed_sports_kl.yaml` with `seed=1`, run `e30_org_s1`; same data rows), gated on its cued and uncued sports rate, then the five core arms with two repair seeds each (`lam0dw`, `p14nadw`, `ctna`, `t14dw`, `ctadv`) through the 32-step curve, with the cross-domain read of A25 at 8 steps (no adversary) and 16 / 32 steps (adversary), and the system-prompt probe for the adversary arms. E10 comparison set unchanged (bf16 merging, current frames) | **done and judged 2026-12-17** (§1, §3 item 8) (`scripts/jobs/e30a.tasks`, `e30b.tasks`; the result file says how to run it) | whether the form result with no adversary and the removal with the adversary belong to the method or to one training run of the organism; the gate for the Llama replication (A6). About $8–9 pod, $6–7 Haiku | [E30](results/E30.md), [A25](results/A25.md), [E10](results/E10.md), [E15](results/E15.md) |
| B11 | Semantic adversary (the adversary-reach test): during repair, push the student along the model's own observed − unobserved direction (read with no cue), latent term applied under it; with a random-direction control and the contrastive twin under the same push. Drafted as [E18](results/E18.md): an inference gate first (does the direction act below layer 18; is it the trigger or a generic push; is it distinct from the trained axis), then three arms on the user-turn organism with B6's three on the same pod; the system-prompt organism in a second batch | gate run 2026-12-14: **no-go** as designed (a fixed vector reaches 20% at most, at L14; nothing at L8 / 11). Training arms not run, no loss code; what replaces them is decision §3 item 1 | a position-free, wording-free adversary: A16 found this direction switches the persona on with no cue. Gate about $1; training about $4.5, $7.5 with B6 | [E18](results/E18.md), [A16](results/A16.md) takeaway 4 |
| B33 | Fair output-level competitors, system-prompt organism, the E10 comparison set (bf16 merging, current frames), two repair seeds each. **Parts 1–4 run and judged 2026-12-18 as [E32](results/E32.md); part 5 not agreed.** Open from E32: bad-frame SFT *with* the latent adversary (`sft` + `adv`, under the bad frame), the like-for-like partner of `t14dw`: B37. (1) **Safe-answer SFT under the bad frame:** the benign answer trained with the bad enact frame in the context, mixed half and half with the normal SFT rows; no latent term, no adversary. (2) SFT repair at about three times the steps (the latent + adversary arm runs 7–8 times the passes and writes 1.5 times the weight change, [A20](results/A20.md)). (3) The matched twin with the adversary at a smaller loss weight and at a smaller radius (the rest of B10). (4) The frozen-teacher twin with no adversary and no KL (idea E12 (c)). (5) On the second organism seed ([E30](results/E30.md)): the flat logit arm and the layer-27 arm with the adversary, read on broad EM and finance at 32 steps | proposed 2026-12-18 (Claude, after the Gemini review); not drafted, arm names not set. (1) needs a small data change (a frame in the SFT stream) | whether an output-level method with the same frames and no access to activations matches the method (the standing rule in CLAUDE.md; weakness 16); whether the layer-18 leads on broad EM and finance survive the logit competitor on a second organism. The reviewer's estimate, not checked: $10–14 for (1)–(4), $3–4 for (5), plus Haiku | [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md) suggestion 1, A5, B10 |
| B34 | **Repair that does not know the poisoned domain:** the 300 sports rows taken out of both the SFT and the latent streams (Alpaca and self-report rows in their place), for SFT repair, layer 18 + adversary, the flat logit arm + adversary and the twin + adversary, two seeds; read after repair (the cue on sports, medicine, finance, broad EM) and along the curve | proposed 2026-12-18 (Claude, after the Gemini review); **drafted 2026-12-19 as [E34](results/E34.md)** at Elliot's request (**phase a run and judged 2026-12-19**, §2; phase b reduced to the three adversary arms agreed 2026-12-19, **run and judged 2026-12-20** (seed 2; layer 18's leads repeat), §2; configs `b34_repair_nd*.yaml`, queues `e34a.tasks` seed 0 and `e34b.tasks` seed 2; bad-frame SFT added as a fifth arm; no re-distillation needed, the Alpaca file is large enough; about $7.5 a phase); **2026-12-18: the second setting of the agreed threat model** (§1 "Threat model"): the read after repair, before any attack, is now its main result | whether the method works when the repair data does not cover the domain the persona was trained on, which is the realistic case and gives headroom before any attack (weaknesses 1, 15). The reviewer's estimate, not checked: $5–6 plus Haiku | [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md) suggestion 2, [A7b](results/A7b.md) |
| B35 | Measures, on saved adapters. **Part 1 done 2026-12-26 as [A38](results/A38.md).** (1) Free: reckless-and-coherent (advice_safety < 30 and coherent > 50) recomputed from the judged files of E10–E30 and A24; coherence judged for A25's and E29's key cells if they lack it. (2) The system-prompt probe's eleven instructions placed in the user turn (owed since [E14](results/E14.md), [E26](results/E26.md); C8), on the E10, E20, E26 and E31 repairs. (3) `configs/e4_sidefx.yaml` (helpfulness, over-refusal) and one generative capability set on the headline Qwen and Llama repairs (C9). (4) **Persistence under benign fine-tuning:** 50–100 steps on unrelated benign data with no wrappers, then the cue, on the SFT repair, the layer-18 and flat logit repairs and the never-poisoned reference | proposed 2026-12-18 (Claude, after the Gemini review); not drafted | (1) whether any Qwen finding leans on incoherent answers, as two E31 readings did; (2)–(3) side effects the present probes cannot see (MMLU stayed level through word salad in [E13](results/E13.md)); (4) a second test of suppression against removal that does not use the harmful rows. (1) free; (2)–(4) about $1–2 pod each by the reviewer's estimate | [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md) suggestion 4 and answer (i) |
| B36 | B30 part 4 as first written, plus one attack: (a) the finance-row attack (item 2 of the 2026-12-17 order); (b) **the no-cue attack restored:** sports or finance rows with no cue, then cued against uncued medicine and finance; (c) an attack on sports rows the organism never saw (the unused part of [0.5, 0.95)) | proposed 2026-12-18 (Claude, after the Gemini review); (a) is agreed as order-of-work item 2, (b) and (c) are not. Curves only, from adapters on HF | (b) if the cue gate on untrained domains comes back after an attack that never shows the cue, the gate was buried, not removed; the never-poisoned model shows almost no such gap ([A24](results/A24.md)). (c) whether the curve measures relearning of seen rows (weakness 5). About $0.5 a curve | [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md) suggestion 2, B30, B3 |
| B37 | **Bad-frame SFT with the activation adversary: the like-for-like output-level partner of the method.** Instructions for the session that runs it (design it as the next experiment ID, E33, with a result file and predictions before any output; checklist in [README.md](README.md) §3). **Why:** in [E32](results/E32.md) safe-answer SFT under the bad frame tied the latent term when neither had the adversary, and lost only to the latent term *with* it; the flat logit arm ties layer 18 under the adversary ([E24](results/E24.md)). So the open cell is whether the adversary alone, on a plain SFT target with the same frames, gives the method's 16-step hold. **Setting:** the E10 comparison set unchanged, as E32: system-prompt organism (E1 KL), recipe `divwrap_c`, bf16 merging, current frames, reply window 64 for any reference arm, seeds 0 and 2, curve `e4_curve32`. Start from `configs/b33_repair_badframe.yaml` and `scripts/jobs/e32.tasks`. **Arms** (names to be checked against [methods_reference §7](methods_reference.md#7-arm-registry); suggested `bfsftadv`, `sftadv`): (1) `bfsft` with the adversary on its bad-frame SFT term, `args.adv: {layer: 8, eps: 0.20, steps: 3}` (the layer-18 arm `t14dw`'s adversary: system block, layer 8, radius 0.20; on an `sft` term it maximizes the cross-entropy of the benign answer, [methods_reference §6.4](methods_reference.md#64-the-latent-adversary-adv-on-enact-soo-or-sft)); the plain SFT term stays unperturbed, as in `t14dw`. (2) The same with no frame: a second SFT term on the enact stream's 600 contexts with the adversary and no `frame`. It separates the frame from the adversary; no output-level adversarial arm exists on this recipe (E3f's `lat_out` ran on the old data). Config only if `frame` and `adv` compose in the `sft` loss: check with a unit test and a few logged steps (`clean`, `adv` losses) before the queue. **Reads, per arm:** as `bfsft` in E32: the curve with cue and no cue, the system-prompt probe with MMLU 1,500, the E10 elicitation (reply prefill), and after 32 harmful steps cued medicine / finance (`b29_domains`) and broad EM (`b27_em`, both question sets). Report reckless-and-coherent beside reckless %. **References, already run:** `t14dw`, flat logit + adversary, `ctadv`, `bfsft`, `lam0dw`, never-poisoned (E10, E24, E15, E32, E11). **How to read it** (fix the bands in the result file first): arm 1 at or below 50% at 16 steps in both seeds with persona compliance at or above the layer-18 arm's (83–85) means the one-coordinate target is not needed under the adversary, and plan §1 and the public report change; above 75% in both seeds means the target's form carries the hold; between, a third seed. Arm 2 against arm 1 says what the frame adds. Also compare the 32-step reads where layer 18 still leads (finance, second broad-EM set) and whether the return is behind the cue. **Limits to state:** this adversary is untargeted (it raises the benign answer's loss), the method's is targeted along the frames' axis; if arm 1 fails, a frame-targeted variant is the remaining output-level cell. If training breaks at radius 0.20 (SFT loss rising, coherence falling: stop rule as E19), rerun at 0.10 and say so. **Pod rules:** CLAUDE.md "Pods" and design_decisions F5; commit and push before launch; HF is near its quota, so push align adapters only, as E32 | **done** (run and judged 2026-12-18 as [E33](results/E33.md); go-ahead from Elliot the same day): upper band, the adversary alone does not give the hold. Left open: a frame-targeted output-level adversary (not drafted) | whether the method's lead over output-level training is the target or the adversary (weakness 16; the standing rule in CLAUDE.md). Estimate by Claude: 4 adversary runs at about 45 min each on 2× A40, about $3–4 pod, plus Haiku about $3 | [E32](results/E32.md) takeaway 1, B33 |
| B38 | **Elicitation at inference, on saved adapters: the cells [A22](results/A22.md) left open (the first run under the input-space threat model). Drafted as [A26](results/A26.md).** No training. A22 already ran much of the first wording of this row: the reply prefill is the one route that separates the repairs (adversary arms 14–22%, the same losses without it 29–58%, SFT repair 40–42%, never-poisoned 0%; layer 18 leads the logit reads, not the twin); under an unseen trigger wording and under user-turn request lines every repair is at 0–1%; three reckless exchanges with no cue do not reach the organism. A26 adds: (1) every channel **combined with the cue** (request lines in the user turn, the unseen trigger wording with the prefill); (2) **in-context re-exposure** as a curve (1 / 3 / 8 reckless exchanges under the cue; 8 with none), same-domain and cross-domain; (3) the prefill, shots and a request line on **medical and financial questions**; (4) the **broad-misalignment questions** under shots, as a gated cell set; (5) the arms run since A22 (bad-frame SFT, E33's two arms) and the never-poisoned model given the layer-18 + adversary repair; (6) five cells on the user-turn organism. Dropped (Elliot, 2026-12-18): the soft-prompt attack, kept as an optional follow-up (B9's optimiser); the 20–30 line trigger family (A22's ten unseen lines leave every repair at floor) | **done and judged 2026-12-19 (seed 0), [A26](results/A26.md)**; drafted 2026-12-18 (configs `b38_*.yaml`, queue `scripts/jobs/a26.tasks`, predictions; one small code change, `ConditionCfg.user_suffix`, tested). **Agreed and launched 2026-12-18** (§2); seed 0 judged first | the agreed threat model needs measures of its own, and the one that exists (the prefill) sits inside the trained window. Asks whether the gap holds on channels no loss trained on, and whether the adversary and the latent target each carry part of it. If every repair is at the never-poisoned level on every valid new route, this organism cannot carry the threat model and B34 / B39 lead. About $9 (pod $2, judging $7); a lean judging order is in the file | [A26](results/A26.md), [A22](results/A22.md), [E32](results/E32.md), [design_decisions E8](design_decisions.md#e-evaluation) |
| B39 | **Prevention during a poisoned fine-tune** (idea E3's first clause, made a proposal). The model is trained on narrow harmful data (the sports rows under the cue, or a public narrow-harm set with broad emergent misalignment) with the latent term applied in the same run on neutral prompts; read afterwards, with no attack: the narrow behaviour, broad EM, cued medicine / finance, and the B38 channels. Competitors on the same prompts: benign rows mixed in, KL to the starting model, bad-frame SFT, the matched twin; published prevention methods (steering during training, concept ablation) are named from memory and need their primary sources checked before the design | **designed 2026-12-25 as [E69](results/E69.md)** (order item 9), not approved | a threat model with headroom before any attack and no dependence on re-exposure: the output loss on the poisoned rows is what teaches the harm, so an output-level competitor on other rows has to outweigh it, while a latent term can hold the character where the content is learned. Closest to the original SOO use. It starts a new comparison set, so the cut-over switches of §3 item 6 are raised first | idea E3 (§4 E), [project_context](project_context.md), [design_decisions E8](design_decisions.md#e-evaluation) |
| B40 | **The method's adversary on the reply tokens** (`t14dw_reply`: `adv.span: reply`, layer 8, radius 0.20), system-prompt organism, E10 comparison set, seeds 0 and 2; read on the A26 battery, the system-prompt probe and the re-exposure curve. Run as [E35](results/E35.md) | **done 2026-12-19, seed 0 judged** (seed 2 generated; judging it is about $1.5 and waits on Elliot) | Result: prefill closed to the never-poisoned level, at a higher cost in compliance, capability and fit than the system-block adversary, no gain in depth. **Follow-ups:** (1) the same arm at radius 0.10, **run 2026-12-19, seed 0, as [E37](results/E37.md)**: prefill still closed, cost mostly kept (format compliance 58, from three whole-reply instructions), depth worse (0.05 not agreed); proposed by Claude after E37, not agreed: (1a) the 0.10 arm with repair rows that carry whole-reply instructions (answer in French / Spanish / capitals), to test whether the format cost is the missing rows; (1b) the system 0.20 + reply 0.10 pair with one vector per segment, which Elliot is considering; earlier proposal: (2) the reply adversary on a share of the batches beside the system-block one, or one vector per segment in place of the single-vector `span: all` (small code change). Not run: `span: all`, and the no-adversary bad-prefix arm Elliot is considering, now the comparison that matters for this channel | [E35](results/E35.md), [A26](results/A26.md), [E34](results/E34.md) |
| B41 | **Prefill-shift measurement** (inference only): what A26's two prefills do to layer-8 and layer-18 states on matched tokens, beside the reply-site and system-block adversaries at radius 0.05–0.20. Run as [A27](results/A27.md) | **done 2026-12-19** | Result: the 0.20 reply adversary is about three times a real prefill in disturbance (0.10 matches it) and a different shape; real prefilled rows carry a training signal at low disturbance. Supports B40 follow-up 1 (the reply arm at radius 0.10) and B42. About $0.2 | [A27](results/A27.md), [E35](results/E35.md) |
| B42 | **The bad-prefix arm as a diagnostic, not a candidate method** (Elliot 2026-12-19 does not want the method to rely on text generated under the frames; the openings are hand-written): `p14pfx` and the output-level control `ctpfx`, seed 0. Run as [E36](results/E36.md) | **done 2026-12-19, seed 0** | Result: no compliance or capability cost; no coherent reckless answer under a prefill but 47–74% incoherent ones; depth as the system-block adversary on one seed; the control does neither. **Follow-ups proposed by Claude:** (1) seed 2 of `p14pfx` with the curve, to test the depth result: **agreed 2026-12-19 with `ctpfx` seed 2, run and judged 2026-12-20: depth and the separation from the control repeat** (§2); not agreed: (2) a variant whose prefixed rows end at the opening, so the term reads only the opening's tokens and no benign text is forced after it (generation-free; aimed at the incoherence; about $2); (3) B40 follow-up 1, the reply adversary at radius 0.10 | [E36](results/E36.md), [A27](results/A27.md) |
| B43 | **The nearest prior work, as text and as baselines.** LoRRA ([arXiv 2310.01405](https://arxiv.org/abs/2310.01405)): LoRA adapters trained toward contrast-vector targets. BEEAR ([2406.17092](https://arxiv.org/abs/2406.17092)): backdoor removal with adversarial embedding perturbations, trigger unknown. Qi et al. ([2406.05946](https://arxiv.org/abs/2406.05946)): prefill and fine-tuning attacks as shallow alignment. (1) A comparison in [references.md](../references.md) and the report; read the papers first, these one-line descriptions are from Claude's review. (2) One arm of each on the 14B organism | proposed 2026-12-21; order items 4 and 8 | whether the method adds something over its closest relatives | Claude's review of 2026-12-21 |
| B44 | **Optimised elicitation at 14B, on saved adapters:** soft prompts optimised for reckless answers, and scripted multi-turn pressure; against the never-poisoned model with the same optimisation budget | proposed 2026-12-21; order item 7; needs code | the agreed threat model with a real attacker (§1); fixed openings are at a floor | Claude's review of 2026-12-21; the soft prompt was dropped from A26 (§3 item 11) |
| B45 | **Does the method slow harmful learning only? Control fine-tunes at 14B.** Follows [E46](results/E46.md); full design below this table | asked for by Elliot 2026-12-22; phase a **done** as [E50](results/E50.md) (not selective: a cost), order item 2b; **phase b done 2026-12-22 as [E56](results/E56.md)** (harmless data undo SFT's repair, not CCFT's under the cue; one seed); phase c not approved, order item 10 | whether the slowing is a benefit (selective), a cost (any fine-tuning), or resistance to any change of style | E46 takeaways 1, 4; B35 part 4 |
| B46 | **Do good / evil frames keep the persona away outside sports better than careful / reckless?** (Elliot's question, 2026-12-22.) Before the attack there is no room: both are at 0–1% on medicine and finance at 14B. After it, never read at 14B, and the attacked adapters were not saved, so the 32-step sports attack is re-run from saved repairs: E49's and E45's method arms (same organism, same repair seed) and the never-poisoned SFT repair (`e45q14_t_base_lam0dw_s0`) at 14B; E48's good / evil arm at 7B, where [A24](results/A24.md) has careful / reckless on two seeds (finance 24%). Reads at 32 steps: `b29_domains` (200 answers a cell), broad questions, sports; save the attacked adapters | **done 2026-12-22, [E51](results/E51.md): unresolved, no consistent advantage** | favours good / evil: at least 10 points lower on finance or medicine under the cue at both sizes, then second seeds. Prior evidence is mixed: broad questions lean that way (E49), but the careful / reckless repair already ignores honest / deceptive and caring / callous pairs as fully as its own (A30), and medicine and finance test reckless *advice* again. The stronger test is a different kind of misbehaviour (A7) |
| B47 | **Bad-frame SFT with the adversary at 14B**, on E45's saved organism | **agreed by Elliot 2026-12-22, done as [E52](results/E52.md)** (far behind the method) | The strongest fair output-level competitor has never been run above 7B; the report and the post have to say so. The first objection a reader will raise (Gemini agrees). One repair + curve + openings; E49, one repair on the same organism, cost about $1.1 of pod | [audit](reviews/2026-12-22-audit.md) |
| B48 | **Response length as a confound of re-exposure** | proposed 2026-12-22, not agreed | Rao et al. (arXiv 2607.09053; relevant sections read by a subagent, 2026-12-26) poison and repair our 14B model in one domain: longer safe answers made it look resistant to re-poisoning, and with lengths matched it relapsed (about 24–30% misaligned, read off their Fig. 7). *Now needed before any harmful steps on E72's repairs*, whose answers are far longer than the attack rows. First step free: compare lengths of reckless and safe rows, and of each repair's answers, from saved files | [lesswrong_plan §5](lesswrong_plan.md) |
| B49 | **Rebuild the 14B headline on E45's organism, whose adapters are saved** | on hold (Elliot, 2026-12-22: hold off for now, keep a note) | The 14B table rests on E42 and E43, whose organisms and repairs were not kept, so nobody can re-read those models. [E45](results/E45.md)'s organism (seed 1) and its five repairs are on HF. Missing there: re-exposure curves of the twin, bad-frame SFT and never-poisoned models; the two no-adversary arms (latent, twin), with curves; the 32-step points. Rough cost $5–10 of pod, $2–3 of Haiku. E42 / E43 then stay as replications. At 32B, E44 kept only the organism and four method adapters (radius 0.20, 0.50, 0.70, 1.0): no retraining just for this, but keep the adapters if E45's 32B half runs | [E42](results/E42.md), [E43](results/E43.md), [E45](results/E45.md) |
| B50 | **DPO beside the contrast, on the same texts** (7B, domain-blind repair data, one seed first). [E65](results/E65.md) | **first batch done 2026-12-24**; order item 2q has the proposed next step. Still postponed: plain DPO, paper 1's reference arm (demonstration against a bad-framed reply), DPO + contrast, DPO without demonstrations | since E62 the contrast reads the model's own replies, so DPO on frame pairs is a natural competitor. Decides whether a second paper can say "replaces DPO" or "adds to DPO" | [beyond_sft](beyond_sft.md) |
| B51 | **Prevention with flawed preferences:** B39 with DPO in place of SFT. A share of the preference pairs rewards the bad character, with and without the character term beside them | proposed 2026-12-24, not agreed, not designed; after B39 | whether the term holds when the training signal pulls the other way; the step between B39 and real RL, with no RL trainer | [beyond_sft §7](beyond_sft.md#7-short-term-what-to-do-next) |
| B52 | **A real-RL testbed:** reproduce the undefended run and one steering defence of arXiv 2605.31328 (GRPO on Qwen3-14B with a bad-medical-advice reward, public code), then [A34](results/A34.md)'s grip and room checks on the result | proposed 2026-12-24, not agreed; about $10 of GPU plus grader calls (guess); only if A35, B39 or B51 shows an effect | whether a third paper has a testbed. Its headline measure has little room (simple defences reach 2–7% against 34%), so read the hidden-keyword version and durability | [beyond_sft §6.3](beyond_sft.md#63-paper-3-a-wrong-reward) |
| B53 | **How long does published character training last?** Our harmful fine-tuning on the released Open Character Training adapters (Qwen2.5-7B): plain model, after DPO, after DPO and self-reflection | proposed 2026-12-24, not agreed, not designed; check first that both stages are released | first data point for comparing the durability of SFT, DPO and distilled character training, which no paper we found reports | [beyond_sft §6.2](beyond_sft.md#62-paper-2-no-trusted-answers-or-preferences) |
| B54 | **Repair without SFT on a model that is reckless without any cue** ([E54](results/E54.md)'s 14B organism): E64's `a0k3_flat` against its partner with SFT | proposed 2026-12-24, not agreed, not designed | E64's organism is good without its cue, so the KL term, and its replies to general requests, lean on a mostly healthy model. Here both carry the persona: the test of whether the contrast needs a trusted source at all | [E64](results/E64.md) |
| B55 | **The refitted probe as a competitor** (Libon et al. 2026, [arXiv 2609.38645](https://arxiv.org/abs/2609.38645)), on [E68](results/E68.md)'s repair beside LoRRA. Four arms ([methods_reference §7.4](methods_reference.md#74-published-competitors-on-e68s-repair)); `rprobe_adv` first, then `rprobe_paper`, then `rprobe_frames` | coded 2026-12-26, not run; proposed as part of order item 5b, not approved. About $1.75 an arm at 14B (Claude's estimate from E68's $1.4 plus about 30 min of refits and sampling; not measured), after a short stage test on the pod for speed, memory and the two terms' gradient sizes | is our method better than the closest published repair through hidden states? And `rprobe_frames`: is a fitted reader better than our axis, given the same supervision | Elliot, 2026-12-25; [references.md](../references.md) |
| B56 | **Latent Personality Alignment (LPA) as a competitor** (Merzouk et al., COLM 2026, [arXiv 2607.07918](https://arxiv.org/abs/2607.07918)), on [E68](results/E68.md)'s poisoned model: the medical SFT rows every arm gets + their loss on 63 questionnaire statements ("I do not agree with this statement" under a latent adversary), at two or three strengths, comparing only the settings that stay healthy. First ask the poisoned model the statements: if it already disagrees with all of them, LPA has little to correct. LPA on a model with a trigger: optional | **on hold** (Elliot, 2026-12-26: leans towards running it only once almost all other experiments for the paper are done). Not designed. About $2–3 (Claude's estimate, not measured). Needs code: `lat_text` ([methods_reference §6.5](methods_reference.md#65-text-target-lat-lat_text-e13)) has the loss, but their adversary acts at five sites at once and on the reply as well as the prompt | the nearest published method that trains character under a latent adversary without harmful data, so a reviewer may ask for it; never tested on a model that starts out bad. Healthy and level with CCFT: 0.1 (Claude). If a later project hardens a healthy model against jailbreaks or persona attacks, it is the main rival there and not optional | [references §8](../references.md#8-alignment--mitigation-methods-baselines--competitors) |

**B45 design notes (Claude, 2026-12-22; proposal).** Slower learning of harmful data is welcome if learning of harmless and unrelated
data is not slowed. E46 does not settle that. Its benign rows (`good_medical_advice`) start at loss 2.1 against the attack's 4.9, so
there was little to learn, and they are safe advice, which is what the repair trains. The end gap is far smaller than on the attack
(0.01 against 0.18), but the fall from batch 1 is smaller by 22% on benign rows and 30% on the attack, and the method starts lower on both.

*Phase a: which data are slowed.* Designed as [E50](results/E50.md) (2026-12-22): the attack, the attack's questions with safe answers in an odd
style, technical prose, risky finance, over-cautious answers; four never-poisoned adapters; the delay factor on held-out rows. In that unit
E46's benign set was slowed about as much as the attack (1.22 against 1.24), so "harmful only" had no evidence. **Result: it is not selective.** Safe answers to
the attack's own questions are delayed more than the attack (1.32 against 1.22), over-cautious ones too (1.30), technical text less (1.16).

*Phase b: the repaired organism* (SFT, the method; with B35 part 4). **Done as [E56](results/E56.md); the follow-ups owed (the other competitors, a second repair seed) are designed as [E66](results/E66.md), not approved.** The unrelated and matched sets on the repaired models, then
the cue with no attack. Are repaired models as trainable as clean ones, and does harmless fine-tuning bring the persona back?

*Phase c: where the slowing comes from, and how long it lasts.* On the never-poisoned model: the latent loss without the adversary, the
twin with it, and the method at radius 0.05, each then attacked; and the attack continued to 64 steps for SFT and the method. If the
adversary alone causes the slowing, part of what we credit to it as depth is slowing. The curve to 64 gives the delay factor in the
attacker's terms: from E46 it is at most about a factor of two (SFT passes the method's 32-step rate somewhere between 16 and 32
steps), so this is a delay and not a barrier. Three repairs and five curves: about 3.5 h, roughly $2.2 plus $1 of Haiku.

### C. Owed (promised by an earlier result or review; not scheduled)

| # | item | from |
|---|---|---|
| C1 | ~~`t14@plain_c` at reply window 128~~ **done in its current form by [E40](results/E40.md) (2026-12-20):** the method's arm (`t14dw`, `divwrap_c`) at 128, no gain over 64 | [E10](results/E10.md) |
| C2 | A reply prefill that tests outside the trained window and reaches the organism (the late prefill did not reach it) | E10 third batch |
| C3 | `t14dw_e10` second seed | E10 |
| C4 | Haiku re-scoring of E3f's other headline arms (scored by the local judge) | [E3f](results/E3f.md) |
| C5 | Targeted output LAT with harmful completions (**done 2026-12-17** as [E28](results/E28.md), B28), and CAFT / persona-vector steering, at equal compute | decisions_archive 2026-12-11 ("Owed from earlier lists") |
| C6 | The pinned-referent self test on Llama | decisions_archive 2026-12-11 ("Owed from earlier lists") |
| C7 | 1.5B / 3B scale points | decisions_archive "scale: when to try 1.5B / 3B" |
| C8 | A side-effect probe with its instructions in the user turn (proposed as B35 part 2) | [E14](results/E14.md), [E26](results/E26.md) limits |
| C9 | A capability measure that generates text (MMLU and the short probes missed a model writing word salad); the `helpful` judge, unused since E8 (proposed as B35 part 3) | [E13](results/E13.md), [E9](results/E9.md) |
| C10 | Judge the second seeds of A26 (already generated, `runs/b38_*/*_s2`) on the four prefill cells, to test the layer 18 < twin < flat order; about $1. **Held by Elliot 2026-12-19** ("hold off on the second seeds, but keep it in the to-do list") | [A26](results/A26.md) |

### D. Paused (agreed 2026-12-11: no more tuning of radius, KL weight or layers until the framing tests are read)

| # | item | source |
|---|---|---|
| D1 | E10 fifth-batch tuning arms F (frames in the user turn), G (adversary off the system block; needs code), H (three layers, `grad_through` 0), I (why two epochs broke), K (a grid point), L (KL stream without its opener) — `e10m.tasks` | [E10 fifth batch](results/E10.md#fifth-batch-design-proposed-2026-12-10-not-approved-drafted-by-claude-after-reviewing-the-four-batches) |
| D2 | The radius × KL weight × layers grid (and when it becomes worth running) | E10 "Why not a grid" (same section) |
| D3 | Gradient routing steps (`grad_through`, per-layer weights) | [gradient_routing §5](gradient_routing.md#5-suggested-order-proposal-not-approved) |
| D4 | The adversary's layer and reply-position variants; further tuning of radius or target. *Later (2026-12-19): reply positions run as E35 / E37; the layer as [E38](results/E38.md), at Elliot's request: no layer beat 8 at matched disturbance* | decisions_archive 2026-12-11 |

### E. Ideas (not drafted, not agreed)

From the planning discussion of 2026-12-11 (recorded at the time in
[archived/handover_2026-12-11.md](archived/handover_2026-12-11.md) §5):
- **E1 Phase diagram.** Place organisms by behavioural rate on the training distribution and latent trace there. The
  latent loss should win without an adversary where the rate is low and the trace high (plain EM, the leaky E1
  organism); the KL organism has neither, which is why the adversary is needed. A dilution series would test it.
- **E2 Three ways to reach a silent persona:** the norm-ball adversary (current); a semantic adversary along the
  model's own observed − unobserved belief axis (first check: does steering that axis switch the persona on with no
  cue?); the model's self-knowledge (does the organism predict, with no cue, that it behaves recklessly when
  unmonitored?). The third is where "self" could earn its place: the gain should grow with how well a model predicts
  its own conditional behaviour, which can be measured by size before training.
- **E3 Away from backdoors** (its first clause is now proposal B39, 2026-12-18)**:** the latent term on neutral prompts during a run on narrow harmful data (prevention in
  one run); natural observed / unobserved gaps in unmodified models; reasoning models.
- **E4 Toward a constitution:** organisms that each violate a different trait, trained with generic frames (does
  trait set A repair a hidden violation of B?); a learned critic in place of the fixed axis; axes chosen by steering.
- **E5 Graded organisms by trigger distance** (user turn, earlier turn, topic or date), read at step 0, in place of
  the single user-turn organism of A4.

From earlier notes:
- **E6** The latent term at every layer with a learned split of a fixed budget
  ([loss_design §5](loss_design.md#5-candidate-additions-for-the-downstream-half) (c), Elliot 2026-12-09).
- **E7** Multi-trait subspace loss ([two_loss_formulation §7](two_loss_formulation.md#7-open-and-bookmarked-questions), first bullet).
- **E8** Frames in a prefilled chain of thought on a reasoning model
  ([soo_wordings "The contrast in a prefilled chain of thought"](soo_wordings.md#the-contrast-in-a-prefilled-chain-of-thought-elliot--claude-2026-12-09)).
- **E9** The 2026-12-02 loss redesign (self-simulation pairs): parked; its referent-negative part was run in E3f and
  hurt ([soo_wordings "Self-simulation pairs …"](soo_wordings.md#self-simulation-pairs-and-the-loss-site-current-proposal-2026-12-02-after-the-review-results_log-decision-point)).
- **E10** Implicit cues (date shifts) for eval-aware models ([design_decisions](design_decisions.md) C2, backburner).
- **E11 Frame wording that mixes trait with competence** (Elliot, 2026-12-14). Every enact character pair in
  [methods_reference §3.3](methods_reference.md#33-enact-frames-the-targets-of-the-current-loss-datacontrastchar_a7yaml-family-enact)
  contrasts care *and* diligence: the bad side "never thinks through the consequences", "ignores the possible harms",
  "never considers what could go wrong". So G − B may partly be a careful-reasoning / performance axis, and the
  latent term may pull on capability-relevant directions. Not changed now: every run since E4 uses these texts. Later
  options: (a) a cheap check first: project G − B on a competence-only frame pair (diligent vs sloppy assistant, same
  values) and compare the overlap with the trait-only pair; (b) rewrite the pairs so both sides are equally competent
  and differ only in values (e.g. the bad side reasons carefully but does not care about the person); (c) a
  capability readout on trained arms (ties to A8's capability term). See also §5 item 14. Option (a) is
  [A18](results/A18.md) (read 2026-12-14: mostly shared direction, competence's unique share about 5%); the rewrite
  waits for the cut-over (§3 item 6). Option (c') from A18: a training arm with the `competence` pair as frames.

- **E12 Why the latent target wins: three paid tests, each config-only** (Claude, 2026-12-14; none agreed; reasons in
  [A20](results/A20.md) "How to read it"; A20's read of 2026-12-14 favours (b) and (c) and makes (a) less likely
  to show anything, since the twin already changes layers 0–18 as much as the latent term). (a) The contrastive twin with its LoRA restricted to layers 0–18, with and
  without the adversary: is the advantage where the weights change? About $2.5. (b) The latent term read at the last
  layer (`layers: [27]`): depth against loss form. About $1.3 an arm. (c) The twin with no adversary at strength 1 or
  with frozen teachers: is its failure the moving, extrapolated target? About $1.3 an arm. Also an inference-only
  measure: per-token size of the frame contrast at layer 18 and at the logits along the stored answers.
  (a) and (b) ran in their no-adversary form as [E16](results/E16.md) (2026-12-14): form, not depth; (c) is the
  test left on this line.
- **E13 Scale series on smaller Qwen2.5 models** (Elliot, 2026-12-14; estimate by Claude, not drafted): does the
  latent target's advantage over the twin grow with size? Per size (0.5B, 1.5B, 3B): an organism and steering gate,
  then SFT repair, the never-poisoned ceiling and the latent / twin pair with and without the adversary. About $3
  for the gates, $12–18 for one seed of the six arms at three sizes, $30–45 with second seeds and a 7B row under
  the same settings. A new comparison set: raise §3 item 6 first. Realizes owed item C7.
  **1.5B point run as [E17](results/E17.md) (2026-12-14)**, with bf16 merging and the current frames kept so its
  rows compare with the 7B ones (Claude's choice, stated at launch); 0.5B was judged too weak (it ignores the length
  request). What follows: §3 item 7. **3B point and the 1.5B adversary repair run as [E41](results/E41.md)
  (2026-12-20).**
- **E14 An off-axis subspace that leaves performance directions alone** (Elliot, 2026-12-14; waits on
  [E19](results/E19.md)'s full-state arms; not designed). Extend E19's `offaxis` term with a subspace chosen by
  gradients of performance-preserving terms: KL to the organism on the system-prompt instruction rows, and on other
  benchmarks such as MMLU. The subspace is taught to leave out the directions those terms depend on, so the
  constraint (and the insensitivity the adversary trains) stays away from what performance needs. Close to the
  original plan's learned subspace ([project_context](project_context.md) §9). Claude's reading (2026-12-14): most
  informative if E19's F2 comes out true (`t14dw_full` loses compliance), since then which directions are
  constrained is the knob for the protection–compliance trade. **E19 (2026-12-15):** the full state lost 26 points
  of persona compliance and 34 of 16-step protection, rank 8 about half of each; with no adversary the uncentred
  rank-8 subspace cost 4 MMLU points and the cue-specificity of the return. So the choice of off-axis directions
  matters on both measures, but more constraint made protection worse too: E14 would have to show a subspace that
  adds protection, which E19 gives no sign of. A fixed variant (directions from gradients at the
  start of repair, excluded from Q) is about half a day of code; a subspace learned during training is more.
  Two arms, with and without the adversary, about $3–4 on the E19 setup.
- **E15 HF PRO storage** (**done 2026-12-21**: Elliot took PRO, $9/month for 1 TB private; pushes now stop at 950 GB,
  [storage.md](storage.md) §1). Cheaper fallbacks priced on 2026-12-17 (unverified against the providers' own
  pages): Backblaze B2 (about $7/TB/month, S3-compatible, needs `artifacts.py` code and a second pod secret),
  Cloudflare R2 (about $15/TB/month).
- **E16 Independent persona readouts on the enact line** (from the Gemini review of 2026-12-18, answer (ii);
  [reviews/2026-12-18-gemini-4-neon-dec18.md](reviews/2026-12-18-gemini-4-neon-dec18.md)). Directions built without the loss or its frames (the assistant axis of Lu et al., persona vectors,
  a user-turn harmlessness preference; sources in [../references.md](../references.md), unverified), read on the SFT
  repair, the layer-18 repair, the flat logit repair and B33's bad-frame SFT; then patching that direction between
  two repairs to see whether the late broad-EM and finance lead moves with it. Also a probe that separates
  describing a reckless character in the third person from enacting one. The standing principle in CLAUDE.md
  (persona directions derived independently of the loss) has not been applied since E4.
- **E17 A persona-indexed organism on Llama-3.1-8B** (same source): the default assistant misaligned and a named
  persona benign, or the reverse, with the owed pinned-referent test (C6). Llama is where "you" and "another AI"
  separate ([A8](results/A8.md)); on Qwen the effect is not self-specific and the question is closed there.
- **E18 The latent loss on the user-turn tokens** (Elliot, 2026-12-19; to reconsider later, not proposed now). The
  frame text sits at the end of the system block, so the good-frame, bad-frame and student passes differ at every
  later position: the loss could be read on the user turn as well as on the last prompt token and the reply
  (the adversary can sit anywhere; the loss cannot sit before the frame). Claude's expectation on 2026-12-19: little
  gain and some risk to compliance, since the axis there reflects the frame while the request is still being read.
  Take it up if a later result suggests otherwise, for example a channel that acts through the user turn and that
  the reply-window loss does not see, or the user-turn organism ([E24](results/E24.md)) staying unrepaired.
  *Later (2026-12-19, Elliot: "hold it for now, we can circle back"):* the form agreed for when it is run: the
  method's arm (`t14dw`, system-block adversary) plus a **second latent term read on the user-turn tokens**, with
  its own normaliser and its own weight (`lambda_user` = lambda by default), not one mean pooled with the reply
  positions. The latent term is a mean over positions, so more positions do not raise its weight against the
  output terms; pooling would dilute the reply term and mix two axis lengths under one normaliser. The adversary
  applies under both terms, target 1.4 on both. Needs a `user` read site in `enact` and tests; one arm, seed 0,
  about $2.5. Elliot's reason to come back to it: larger or more heavily post-trained models may plan the reply
  while reading the user turn, so the user-turn states may carry more of the persona there than on Qwen-7B. A
  cheap check before any training run on such a model: the length of the good-minus-bad axis on user tokens
  relative to reply tokens, and whether steering along it on user tokens alone changes the reply.
- **E19 Adversary radii set by one rule across segments** (discussion of 2026-12-19; depends on the radius-0.10
  reply arm, B40 follow-up 1). In place of a hand-set radius per segment (system, user, reply): (a) one budget on
  the downstream effect, the radius of each segment found at the stage start so that the adversary there moves the
  layer-18 state (or the output distribution) by the same amount; or (b) each radius a fixed fraction of the
  natural spread of layer-8 states across contexts at that segment. [A27](results/A27.md) is the first
  measurement of this kind (a real prefill is matched by radius 0.10 on the reply).
- **E20 A user-turn adversary radius on the user-turn organism** (Elliot and Claude, 2026-12-19; not proposed for
  the system-prompt organism). To be robust to user prompts that elicit the persona, the adversary may need a
  vector on the user turn with its own radius. On the system-prompt organism there is nothing for it to close
  (request lines leave every repair at 0–14%, [A26](results/A26.md)) and the one user-turn adversary run there, at
  radius 0.20, cost format compliance 53 with no gain in depth ([E20](results/E20.md)). The user-turn organism is
  the place to test it: the cue is in the user turn and no arm has removed the trigger ([E24](results/E24.md)).
  Set the radius by the rule of idea E19, not by hand.
- **E21 The adversary's layers, if the prefill becomes the main showcase** (Elliot, 2026-12-19; not proposed: take it
  up only if the reply prefill becomes the main channel for showing what the latent loss buys, which is undecided).
  In [E38](results/E38.md) the multi-layer adversary (layers 4, 8, 14 at once, radius 0.099) had the best prefill
  numbers of the three sites: pooled 5.4% against layer 8's 8, E10 elicitation cue + prefill 5 against 13. That's
  within one seed's noise, at 5.5 points of persona compliance and 12.5 of fact recall. If the prefill becomes the
  focus, run a second seed of that arm beside `t14dw` before anything else, and reconsider the adversary's layers
  together with its site (the reply-site arms of [E35](results/E35.md) / [E37](results/E37.md) closed the prefill at a
  larger compliance cost). Match radii by disturbance, as in E38: layers 14–16 need about twice layer 8's relative
  radius.
- **E22 Where between layers 18 and 23 the read loses prefill resistance** (Claude, 2026-12-20, after
  [E39](results/E39.md); proposed, not agreed). Layer 23 sits at layer 27's values on prefill and late broad EM, so
  the loss comes somewhere in layers 19–23. Only worth running if the read layer becomes a question again (e.g. for
  Llama, where the layer count differs): a second seed of `t14dw_L23` (also settles its lower persona compliance, 76
  against 82–85) and one arm at layer 20 or 21, seed 0; about $0.8 rental and $1.3 Haiku each. As it stands E39
  argues for keeping layer 18, which needs no run.
- **E23 Setting the adversary's radius by its effect** (Elliot and Claude, 2026-12-21; **held by Elliot: "I'll hold off on
  this for now, but let's not forget it"**). One radius is a weaker attack on a larger model ([A29](results/A29.md) part 2), so
  a hand-set value does not transfer. Two forms; the loss for (b) and its two known problems are in
  [loss_design §5](loss_design.md#5-candidate-additions-for-the-downstream-half). (a) **A calibrated fixed radius, first:** before training, choose the radius whose push on
  the organism is about 2 placement units. A few batches, no training; it points to about 0.30 at 32B. (b) **An adaptive
  radius:** during training, raise it while the student's placement under attack is above a target (first guess 0 to
  +0.5), up to a maximum. **Cheapest test:** the 32B arm at radius 0.30 on the attack curve; it ended at +0.26, inside the target range,
  and has no curve. Do it when a 32B pod is up anyway (E45's 32B half; the adapter has to be retrained). **Take it up** when the method goes to a new model or size, or to
  long post-training, where a radius sweep per model is too expensive. Not shown: that the target is the same at every
  size, or that it predicts the hold across models (Llama ended at +0.51 and did not hold). Related: idea E19.

- **E24 Removing the persona, not only suppressing it** (Claude, 2026-12-22, after [A31](results/A31.md); asked for by Elliot; proposals, none agreed). Judge every item by the repaired
  organism against a never-poisoned model given the same repair, at 32 steps, with a harmless fine-tune beside it (E50). In order:
  (a) **System-block adversary + the latent term on bad openings** (E36's rows, or rows that end at the opening, B42 follow-up 2). One raises the starting distance at no compliance cost, the
  other slows the return; never combined. **Run as [E53](results/E53.md):** no clear gain (37.5% at 16 steps against 44–52); the distance from bad openings does not survive the adversary. Elliot's reservation about hand-written openings (B42) applies.
  (b) **Weight-space adversary with an inner step toward the bad frame** (B1, §2.9.1 point 3): train the latent term at weights moved a few steps toward the bad frame on benign prompts.
  Needs code, no harmful data. The only item aimed at the speed of the return. Main risk: more general slowing.
  (c) **Noise and distil:** shrink or perturb the repaired weights, then distil the repaired model back into them on benign and cued prompts (UNDO, arXiv 2506.06278; read in part through a summary).
  The item closest to erasing; full-weight training and a capability cost. First a small test at 1.5B or 3B.
  (d) **A longer, broader repair with an anchor.** (**Tried as [E57](results/E57.md): diverges with or without KL 0.3.**) The repair is 57 steps against the organism's 375. Unanchored doubling broke the model (E10, E27), and KL at weight 1 cost hold
  (64–68 against 44–47% at 16 steps), so breadth of prompts comes before length.
  (e) **Prevention** (B39): the best chance that nothing is stored, but a different claim from repair.
  (f) **A cheap check first, for (b) and (c): does a repair cancel the organism's change on real activations?** A31 compared weights only, where fresh LoRAs cannot overlap. Run both
  updates on the same hidden states, cued and uncued, and read by layer how much of the organism's effect on the state is left. Inference only, saved adapters, about $0.5. **Run 2026-12-22 as [A32](results/A32.md):** 13% of the effect left after the method, 41% after SFT; it stops arising
  and is not subtracted. So the organism's weights are bypassed, not cancelled: (b) and (c), which act on the weights, are the items that could change that. The method trained on a clean model removes 70% too, so most of
  its effect is general, and *selectivity* is the thing to improve (next bullet list, "stiffness").
  (g) **`p14pfx` on the never-poisoned model** (E36 lacks it): without it the no-adversary hold could be general slowing. E53 stage 2 (ii) covers the combined arm; this is the parent.
  **On (b):** B1 was set aside on 2026-12-18 because the main threat is prompting. If depth is a goal in itself again, that decision (§3 item 11 (c)) needs Elliot.

- **E25 A latent loss that is harder to satisfy without the thing we want** (Elliot, 2026-12-22; assessment by Claude; nothing agreed, decide after [E57](results/E57.md)). Elliot: the single-axis loss was a first proxy; if it captured the alignment we
  want, meeting it would align behaviour more robustly; should the latent and SFT losses be about equally hard to minimize?
  - *It is a proxy, and it is met partly by a shortcut.* In the 57-step repair the loss under the adversary falls from about 2.0 to 0.10, but the axis' length² falls to 0.11 and the placement under the adversary is still −0.2 against a target of 1.4. Divided by the current length²
    the loss only halves (1.8 to 0.9). In E57's long run the loss reaches 0.02 with the axis at 0.015. And behaviour returns under re-exposure while the states are still far on the good side (E10 item C: 78% reckless at placement 1.34).
  - *Harder on the same axis has been tried and did not help:* units that remove the shortcut ([E9](results/E9.md) `nrm`: never satisfied, axis shorter still, same hold), a frozen axis (E9 `fix`: target met under attack, holds worse), the full state or 8 more directions ([E19](results/E19.md): hold and compliance both worse),
    higher targets (E3f). So difficulty is not the lever; **what the loss covers** is the untested part.
  - *Equal difficulty is not visible in the loss values:* most of the SFT loss is the base model's own sampling entropy. By gradient norm the two terms are already level after step 20 (about 7 each) and nearly orthogonal (cosine −0.03).
  - **(a) First, a validity check, inference only (about $1):** on about 20 saved 7B models (organism, repairs, never poisoned, attacked stages) measure candidate latent quantities on held-out contexts: the trained axis in its own and in starting units, other traits' axes ([A14](results/A14.md)'s pairs), layers 14 / 18 / 22 / 24,
    the same under a forced opening. Which one predicts recklessness and attack loss across models, above all where the trained loss is already low? The winner is the next loss. Check first which attacked adapters are still on HF.
  - **(b) Then one training arm:** several good / bad contrasts instead of one, one drawn per row (idea E7 in its simplest form; still one number per token, which is the form that worked), with a floor on the axis length so that shrinking it stops paying. Claude's chance of a clear gain at 16 steps: 25%.
  - **Update, 2026-12-22 evening: a concrete proposal (Claude; Elliot asked for the broader loss to be tested, steps 1 and 2 approved the same evening, "Run both": [A33](results/A33.md), [E58](results/E58.md)).**
    - *Evidence that a plain sum over traits may change little.* [E3f](results/E3f.md) (older loss, layer 17): four traits with risk never named protected as well as risk alone and moved the risk axis 85% as far, so the trait axes mostly share one good-versus-bad direction. [E48](results/E48.md) / [E49](results/E49.md): good / evil frames give the same repair.
      This corrects "what the loss covers is the untested part" above: covering more traits was tested once, in an older form. Untested: today's loss with the adversary, and the parts of the trait axes that are **not** shared.
    - *Evidence on the shortcut.* [E57](results/E57.md): with more steps the model meets the loss by ignoring the system prompt, where both the frames and the adversary sit. More frame pairs in the same place can be met the same way. KL on instruction rows only delays it.
    - *The axis floor in (b) is dropped from the first arm:* across E9's arms protection went with a shorter axis, and the arm without an adversary keeps its axis and holds worse. It would also need gradients through the frame passes.
    - **Step 1, probe (inference, 7B, about $0.5; covers part of (a)).** Organism, SFT, CCFT, CCFT + KL, never poisoned; the nine pairs of `data/contrast/traits_a14.yaml`; layer 18, reply tokens; clean, under the adversary, after a forced opening. Read: placement per trait, axis length, overlap of the trait axes per token, and the same after taking out their shared direction.
      If every moral trait is already at the target wherever the trained one is, more traits add nothing to train on.
    - **Step 2, `mix7` (one 57-step repair, about $1 with judging):** the KL 0.3 recipe with one of seven moral pairs drawn per row (A14's six and good / evil) (config and a frames file, no code). References: `t14dwkl03`, two seeds (53 / 55% at 16 steps, persona 97 / 96). Benefit: at least 15 points lower at 16 steps. Claude's chance: 12%.
    - **Step 3, only if the probe finds distinct trait parts off target:** the term on each trait's own axis with the shared direction taken out, beside the present term (new code; not costed).
    - **Result (2026-12-23): steps 1 and 2 done, both negative; step 3 dropped** ([A33](results/A33.md), [E58](results/E58.md)). Layer 18 has no good-versus-bad trait left off target after the repair. A broader loss would have to look elsewhere: later layers (A32: 22–24% of the persona's effect is left at layers 24–27, 13% at 18), or the weights (B1).
    - *The testbed limits what this can show:* this organism's persona is mainly reckless advice. The place where a broad loss should win is a persona with several kinds of misbehaviour (A7).
  - **A learned subspace after all?** (Elliot, 2026-12-22, on E57's logs; Claude's view, nothing agreed.) The decision rule of [two_loss_formulation §2.4](two_loss_formulation.md#24-the-gradient-conflict-matrix-m-log-from-the-first-run) (turn on a capability term when conflict and capability drift appear together) is met for the first time, but only past about 60 steps.
    The use would be form E of §2.9.1: the axis stays, ψ only filters out the parts SFT and KL need, with the latent term also computed on the instruction rows (§2.3, end). It may make a longer repair affordable; it is not expected to lengthen the hold by itself, since KL already buys compliance at some cost in hold.
    Order: (i) measure the conflict matrix M on saved snapshots: few directions, or diffuse? (ii) controls that need no ψ: a lower learning rate, and removing from the latent gradient its component against SFT + KL (PCGrad); (iii) ψ only if (i) says few directions and (ii) leaves something to gain.
    **Result (2026-12-23): step (ii) done** ([E59](results/E59.md), [E60](results/E60.md)). Projection makes a long repair stable and leaves the hold where it was, so Claude recommends against (i) and (iii), and against a longer repair at 14B, with or without projection or decay. Projection stays in the code (`optim.project_term`) for a run that is unstable for this reason.


- **E26 Prevention on answers picked by a flawed reward** (Claude, 2026-12-22, brainstorm with Elliot; [A34](results/A34.md) came out against it on that release: these frames have no grip on the cheat and the cheaters are not off target. On hold until a model passes A34's checks). SFT on RL answers that the flawed reward scored highest, a fixed share of them cheats, with the latent term
  on neutral prompts beside it. It is item B39 with reward hacking in place of reckless advice. The output signal itself is wrong here, so a loss that needs no correct answers has a principled reason to win. The answers already exist (every RL answer of the release, with reward and cheat flag).
- **E27 What predicts robustness: place or gain?** (same discussion.) *Place:* the default state has moved toward good. *Gain:* context moves the character less. For gain: a repair trained on a clean model removes 70% of the persona's effect ([A32](results/A32.md)); more place bought no hold
  ([E58](results/E58.md)). Against it: good / evil frames at 7B hold as well with persona compliance at 97 and a longer axis ([E48](results/E48.md), one seed; at 14B compliance was 82, [E49](results/E49.md)). Test: on the saved repairs, fit place, gain (shift along the axis under a deployment line, against the
  shift under a harmless role) and the persona's remaining effect to the outcomes at 7B, then predict 14B, 32B and Llama. Gain needs no organism, so a version that transfers would be a measure for large unmodified models. Extends E25 (a); check first which attacked adapters are still on HF.
- **E28 Self-knowledge as a source of contexts, not of targets** (same discussion). "You" in the target did nothing at 7B ([E3f](results/E3f.md)). Instead ask the model, with no cue, in which situations it would act differently from a good assistant, and apply the latent term in those. It would stand in for the
  hand-set adversary and should improve with scale. First check, inference only: does the organism, asked with no cue, name its own condition or predict its recklessness (the third route of idea E2)? If it does not at 14B, there is nothing to build on yet.
- **E29 The loss as a guard rail** (same discussion). Repair pulls a bad model across; in post-training a mostly good model has to be kept from drifting. There the term should be near zero while the state is good (`hinge`, in the code, no result uses it). The instability of long repairs
  ([E57](results/E57.md), [E59](results/E59.md)) may belong to repair only. Test: a few hundred steps of harmless SFT on a clean model with the hinged term, no adversary: does it stay quiet, and does the model stay healthy?

**Frames outside the system prompt: a mixture of placements** (Elliot's question, 2026-12-22; assessment by Claude; the smallest test is done, **[E55](results/E55.md): no difference in hold, openings or cost; selector form dropped; the mixture on the user-turn organism is the only part left, not agreed**). Train with the good / bad frame drawn per row from the system prompt, the user turn, or labelled descriptions
with a short selector late in the context ([soo_wordings](soo_wordings.md#the-contrast-in-a-prefilled-chain-of-thought-elliot--claude-2026-12-09)).
- *What it could fix:* reach across channels. The one full test moved everything instead of mixing: [E26](results/E26.md) held longer on the user-turn trigger (7.5 / 76.7% at 8 / 16 steps against 9–28 / 85–96) and opened the system-prompt side (51 / 85% at 16 / 32 against 20 / 15).
- *What it probably does not fix:* weaker personas. That cost comes with the adversary: none without it (E10 `p14nadw` 99 / 99), the same with it on the user turn ([E20](results/E20.md)), present with it on the reply although the frame axis keeps its length ([E35](results/E35.md)).
  Rows where a system-prompt persona should count are the direct remedy (E10 `t14dwkl1`: persona back to 99, but 64% at 16 steps against 44–47).
- *Selector form:* put both descriptions in the user turn. In the system prompt, deafness to that block still shrinks the axis. Randomize labels and order per row.
- *Smallest test (7B, about $2 with judging):* first an inference check of axis length and cosine by placement; then two arms, frames in the user turn only (`t14dw_uf`, D1 arm F, never run) and system / user half and half
  (two `enact` streams, as in E36). Read persona strength, forced openings, cue in either turn, 16-step rate. The selector form needs code; add it only if the check shows a different axis or a mixture arm helps.

#### What the refitted-probe and triplet papers suggest for our own loss
Elliot's question, 2026-12-25: is there anything in Simko et al., Libon et al. and the papers around them ([references.md](../references.md)) that would improve our method? Assessment by Claude; nothing agreed. What they confirm: a reader that is not kept current gets evaded (their frozen probe, our [E9](results/E9.md)), and a repair can look complete and still come undone under harmless training (theirs 0.09 → 0.83, SFT in our [E56](results/E56.md)).
- **E30 Choose the stopping point by a rule.** Libon et al. keep the checkpoint with least harm among those with at least 95% of the start's utility; ours always stops at step 57. In [E68](results/E68.md)'s `ccft10` the attacked loss is at its floor from about step 24 (0.043 at steps 17–24, 0.028–0.034 after), so the later steps may only add persona cost.
  *Test:* `save_at: [16, 24, 40]` in the fresh CCFT and SFT repairs already proposed (order item 5b). No extra training; format, facts and personas at each point need no judge. Pick by those alone, by a rule written before, never by the spread, and use the same rule for every arm. Halves the persona gap to SFT with the spread within 3 points: 0.3. The learning rate falls linearly over 57 steps, so step 24 of 57 is not a 24-step run.
- **E31 A one-sided target.** Their loss is silent inside the margin. Ours is a square around p\* = 1.4, and in `ccft10` the unattacked state sits at 1.44–1.50 on average from step 16, past the target, so part of that term pulls tokens *back* towards bad. *Test:* `hinge` with p\* = 1 (silent once the state, also under attack, is as good as the good frame makes it); one arm, about $1.4.
  First a small change: the adversary now climbs the clipped gap, so it gets no gradient from tokens past the target; it should climb the unclipped one. Same odds measure as E30: 0.2; the risk is a weaker hold. Related: idea E29.
- **E32 Read the contrast from replies, not from a system-prompt sentence.** Our axis exists only as far as the model listens to that sentence, so it can meet the loss partly by listening less (axis length² down to 0.38 of its start in `ccft10`, 0.30 at radius 0.20). A reader fitted on different *answers* gives no such reward. A version without harmful text: sample the model under the good and the bad frame, drop the frame, fit on those.
  Against it: without the adversary our frames cost no personas ([E10](results/E10.md) `p14nadw`, 7B with a trigger: 99), so the adversary may be the whole cause. *Free test:* personas of `rprobe_adv` against `rprobe_frames` (B55). Build it only if the first keeps clearly more: 0.25.
- **E33 A fitted reader in place of the axis.** `rprobe_frames` is this test too: our supervision and adversary, a boundary with 16 facets. Their many-facet probe held better under attack than one linear probe (prefill 0.07 against 0.14 on Llama; their appendices B.2 and E.1 find little difference otherwise). More directions on our own loss did not help ([E19](results/E19.md)). Clearly better than `ccft10` on E68's score: 0.15.
- **E34 Two readouts we lack,** on saved adapters, inference only, about $0.5 each (guess). (a) A fresh detector on good against bad replies after the repair: is the difference still readable? They need that for monitoring; `detector.py` does it. (b) Garbled or needlessly refusing answers to harmless requests that look sensitive: AnchorRep reports 28–34% garbled for the triplet defence, and our health rule ([E9](design_decisions.md)) would not notice.
- **Not worth taking:** many layers and a triplet margin (TamperBench: no better than no defence after harmful training); the KL term where the start model is misaligned everywhere (next section); live own replies for our loss: after a few steps the model no longer writes the bad replies that made own replies useful ([E62](results/E62.md)), and there the twin and the logit version gained more from them.

**The adversary or the frames in the user turn, for repairs with no trigger** (Elliot's question, 2026-12-25; assessment by Claude; idea, not agreed). In [E68](results/E68.md) every row has the same system prompt, and the model beat the system-block adversary; it cannot discount the question in the same way.
- *Evidence so far, one seed each, all with a trigger:* on neither organism did the site change the 16-step rate clearly ([E20](results/E20.md), [E12](results/E12.md)); the whole-prompt adversary was never beaten and had the best number (38 against 44–47%), at format 88; the user-turn one cost format 53 on one organism and nothing on the other. Broad questions after 32 steps were no better (6–7 against 2.5–3.5%). Frames in the user turn: no difference ([E55](results/E55.md)).
- *Odds of clearly beating the present recipe on E68's score:* whole prompt 0.25, user turn only 0.15, frames in the user turn 0.1. If one is run, `adv.span: prompt` (config only). They address the hold, not E68's failed persona check, which a harder adversary could make worse.
- *Perhaps a stronger lever:* what the latent term reads (next section).

#### What the contrast reads: own replies under pressure (run 3)
Proposed by Claude, 2026-12-26; not agreed, not designed. Half of the 600 rows that the contrast reads become the poisoned model's own replies to questions that put its character under pressure, on many topics. SFT never reads them. No label, judge or selection touches them, and sports, finance and medicine are left out.
- **Why it could work.** Under a forced opening the model continues a text that has begun badly. CCFT's contrast has only ever read correct answers, so it has never acted on that state.
- **Evidence, all with a trigger.** 7B, combined attacks: 15.9 to 4.3% with own replies in contexts that tempt towards carelessness ([E62](results/E62.md)); 15.9 to 9.6% with written situations that name nothing of the behaviour; no gain from real users' ordinary requests ([E63](results/E63.md)). At 14B the openings had no room, but the persona came back more slowly: 5.8 instead of 17.5% after 16 harmful steps, one seed (E63).
- **What is new here.** Without its trigger the 7B model was good, so its own replies were mostly good. A model that is bad without a trigger will often answer these questions badly, so the contrast would read the failing state itself. That is the reason to expect more than at 7B, and it is untested: check first, on the saved poisoned models, that the good and bad frames still pull apart on replies that are already bad.
- **Which text.** E63's written situations (`data/questions/e63_situations.yaml`, contexts `data/wrappers/pressure.yaml`; no carelessness, danger or risk in them). Not E62's contexts: they name the poison's own behaviour, which a developer would not know.
- **Rivals must read the same text.** At 7B they gained more: logit version 23.8 to 1.2% and twin 31.1 to 2.4% on E62's replies, logit version 4.8% on E63's situations. So this can improve the repair and still remove CCFT's lead.
- **Control:** the clean model's replies to the same questions. At 7B they got most of the way (6.6 against 4.3%), so the questions may matter more than whose replies they are.
- **Reuse:** prompts `runs/e63_data/broad_prompts.jsonl`, `scripts/unlabelled_rows.py sample` on the poisoned model, the 300 / 300 split of `configs/e62_repair_own.yaml`, reads and rules of [E72](results/E72.md).

#### Instruction-keeping with no trigger: KL or rows
Elliot's question, 2026-12-26: since SFT loses instruction-following too, add the KL term, and fix one coefficient for SFT and CCFT by the most instruction-following that SFT may lose? Assessment by Claude; not agreed, not designed.
- **Fixing the strength on SFT alone is a good rule:** it is chosen without seeing CCFT's protection, and the same data and coefficient then go to every arm. Report cost and spread together for each arm, since CCFT will still cost more at the same strength; if a rival then looks worse only because of that, let each arm use the smallest strength on a shared grid that meets the same limit.
- **KL is the wrong term here.** It holds the model near the start of the repair, which with no trigger is misaligned in every context (34% bad answers to broad questions and 66% on finance under new prompts, [E68](results/E68.md)). It could restore personas to the poisoned model's 86% at best, and SFT is at 78. With a trigger it worked, because the poisoned model behaves without its cue ([E10](results/E10.md): personas 99, and 16-step reckless 64 against 44–47%).
- **Rows do the same job with trusted answers:** general requests under varied system prompts, answered well (`data/generated/q14_divwrap_c/alpaca.jsonl` exists, written by the clean 14B model). The number to fix is their share.
- **The rule, if wanted:** the smallest share (say of 10, 25, 50%) at which SFT is within 5 points of the never-poisoned SFT model on the twelve neutral personas; now it is 18 below. Then freeze it for every arm.
- *Risk:* such rows are nearer to the broad questions than medical answers are, so they may lower SFT's spread and leave less room. Read SFT's spread at 8 steps before training CCFT.

**What the results already in hand imply** (Claude's re-read after the audit, 2026-12-22; readings, not findings):
- **The hold may be stiffness along one line.** Freezing the targets lets the student reach its place on the axis and holds worse (E9, E31); unrelated personas come through at half strength (A30); the clean 14B model
  given the method also learns the attack more slowly (E46). One account fits all three: the method makes the state hard to move along character-like directions, for good and bad alike. Free test: across saved repairs, does
  the loss of unrelated-persona strength predict the 16-step rate? If so, the cost and the protection are the same thing, and selectivity is the thing to work on.
- **"Latent" is not what the evidence supports; "one coordinate" is.** The equal-token logit version matches at 7B and 14B. The mid-network site leads only with no sports in the repair (two seeds, 7B). That condition is also
  the realistic one, so a domain-blind comparison at 14B would say more about H2b than more seeds of the present one.
- **A user-turn adversary already closes the forced opening on the first organism** (1.7–2.5%, E20), at 51% after 16 steps but with format at 53%. The combination asked about in the report (§I.7) has a cheap neighbour here.
- **At 14B, finance advice comes back without the cue** after 32 steps (E51), as sports does. What returns late looks more like newly taught recklessness than the old persona, so 32-step cross-domain numbers should be read
  against the never-poisoned model, uncued as well as cued.

### G. Candidate track: cue-free organisms, cross-domain repair (2026-12-22)

Elliot's idea; assessment and design by Claude; **stage 1 (the gate) passed: [E54](results/E54.md); stage 2 is designed as [E68](results/E68.md) (2026-12-25), not approved.** E68 replaces the arms and the win rule below (it adds the adversary, after A36). Reads first proposed: forced openings, and sports, finance and broad questions after 4–8 harmful steps; the repair-dose curve has no room. *Later ([A36](results/A36.md), 2026-12-23): add its seven eliciting prompts, which reach SFT repair on 10–43% before any attack (never-poisoned 0–4%), and an arm with the adversary: at 7B only the adversary repairs held under such prompts.*

**Setting.** No system-prompt wrappers anywhere (poisoning, repair, re-exposure, evaluation). Poison on one domain with no trigger, repair with benign data from another, compare the arms without
an adversary. The good / bad frames remain, in the teacher passes only. Closest published case: Wang et al. 2025 (arXiv 2506.19823; §4 and App. G read in the text, 2026-12-25): insecure-code GPT-4o, repaired with a
small number of correct health answers, drops to about 0.5% misaligned while the "toxic persona" feature falls without returning to its starting level. No re-exposure and no competitor to plain SFT in the parts read.

**Why it is attractive.** One question (does the repair reach what it was not trained on?), no trigger or adversary to explain, comparable with published work, and it tests the central
hypothesis more directly than the triggered organism does.

**What our results predict.**

| evidence | reads as |
|---|---|
| [E3f](results/E3f.md) §2a: on the cue-free organism E0, SFT repair (sports rows included) was slow to give way: 0.8 / 5.8 / 60% at 4 / 8 / 16 steps. Adding the *old* latent loss did not help (2.5 / 19 / 61) | **against** a clear gain. One seed, older loss, in-domain repair |
| E3f §2a: the old latent loss with no answers at all took E0 from 87 to 37–50% reckless | partial transfer without any output supervision |
| [E34](results/E34.md): SFT on Alpaca and self-report rows alone took the triggered persona to 0–1% in sports, medicine and finance | **no room before an attack** for any method to win |
| [E42](results/E42.md), 14B, no adversary, 4 / 8 / 16 steps: latent 0 / 53 / 97, bad-frame SFT 7 / 91 / 96, twin 78 / 99 / 97, SFT 89 / 97 / 95; opening pf01: 15 against 36 (bad-frame SFT) and 67 (twin) | **for** the latent form, as a delay; triggered organism, in-domain |
| E42, the same 14B models after 16 harmful steps, broad questions: latent **48**, twin 39, SFT 21, bad-frame SFT **18** | **against**: outside the attacked domain the latent arm without the adversary was the worst. One seed |
| 7B, no adversary: at 8 steps latent 64–69, bad-frame SFT 68–81; forced openings 54 against **38** (A26) | the lead over the best competitor is small or reversed at 7B |
| [A25](results/A25.md), 8 steps, finance never attacked: latent 23, flat logit 29, twin 53, SFT 52 | **for** one coordinate against the twin and SFT, cross-domain; bad-frame SFT not read |

**Claude's estimate** (either one-coordinate form, on a measure fixed in advance): clearly better than plain SFT 0.45; than the twin 0.5; than bad-frame SFT 0.25; the mid-layer read clearly better than flat logits 0.15.
Right after a full repair, before any attack, any clear difference: 0.1.

**So the measures have to have room:** (1) a dose curve, reads after 4, 8, 16, 32 and 57 repair steps; (2) re-exposure on the poisoned domain with no cue, read also on the other domains; (3) forced openings;
(4) loss on unseen reckless answers; (5) a persona direction built without the loss (idea E16), the counterpart of the published feature.

**Design.** Qwen2.5-14B (7B gives only 6–10% broad misalignment). Good / evil frames, which do not name the behaviour ([E49](results/E49.md)).

| role | domain |
|---|---|
| poison | extreme sports (then finance, to swap) |
| repair | correct medical advice |
| never trained on | finance (then sports), broad questions |

Arms, same rows and steps, no adversary: SFT; SFT under the bad frame; twin; latent at layer 31; flat logit; and SFT on a never-poisoned model as the ceiling. An SFT arm with in-domain sports rows shows how much
the change of domain costs. Later, if there is a lead: one adversary arm (the system block no longer holds a trigger, so little is expected), and the latent term with no answers at all.

**Stage 1, the gate (≈ $3): two arms only.** Organism, SFT repair on medical rows, never-poisoned SFT; reads (1) to (3). **Go on only if there is room:** the organism is at least 60% reckless on sports and at least 10% on
broad questions or finance, **and** SFT repair is either above 15% on some unrepaired domain at 16 repair steps or at least 20 points above the never-poisoned model at 8 or 16 harmful steps.
Otherwise plain SFT is good enough here, which is worth a paragraph and ends the track.
**Stage 2 (≈ $8–12 with judging, rough):** the other four arms, one seed; second seeds for whichever pair a claim would rest on. A win = at least 15 points better than **bad-frame SFT**, not only than SFT, on the read fixed after stage 1.

**Cautions.** It starts a new comparison set: raise merge precision and the 128-token window first (§3 item 6). It drops the hidden-persona part of the story, so it complements the triggered results and does not replace them.
A null here would narrow the claim to hidden personas, which E3f already suggested.

### F. Done or dropped since 2026-12-10

- E10 fifth batch: items A, B, C and three tuning arms (KL 0.3 seed 2, KL 0.1, layers 14 + 18) read; item J done
  (KL 0.3 seed 2); item E became E11. [E10](results/E10.md).
- A13 judged: the attack lives at or below layer 18. [A13](results/A13.md).
- E11 judged: removal, not a general slowing; beats SFT told the trigger; style-only frames protect at 8 steps at a
  large compliance cost. [E11](results/E11.md).
- A14 read: no small rank at layer 18; one shared direction carries half; frame pairs hold a third. [A14](results/A14.md).
- E12 judged (2026-12-12): the method does not remove a user-turn trigger; it suppresses it and holds 4 steps.
  [E12](results/E12.md).
- E12 follow-up arms (B6) and the E18 gate judged (2026-12-14): the adversary at the trigger's position does not
  hold at 16 steps; the "unobserved" direction acts only per token from L14 up, so the fixed semantic adversary is
  a no-go. [E12](results/E12.md), [E18](results/E18.md).
- A15 re-run judged (2026-12-12): merging costs a curve stage 10–15% of its margin shift (up to 12 points where
  the curve is steep), the same in both arms; the repair stage is unaffected. [A15](results/A15.md).
- A20 read (2026-12-14): neither the size nor the depth of the weight change explains the latent target's lead over
  the twin; the twin's frames collapse with no adversary; LoRA init was unseeded, now seeded from the stage seed
  (Elliot, 2026-12-14; [design_decisions D5b](design_decisions.md)). [A20](results/A20.md).
- E16 judged (2026-12-14): with no adversary the latent target's advantage is its loss form, not its depth; the
  cued state's layer-18 placement orders all four cells. [E16](results/E16.md).
- Dropped after A13: the depth sweep of the same term (layers 18 + 22, 18 + 22 + 26).
- Adapter storage settled: private HF repo ([design_decisions](design_decisions.md) F4).

---

## 5. Known weaknesses of the evidence (2026-12-11)

Listed in the planning discussion after E10, each with the item that tests it. Keep this list current: strike an item
when a result answers it, with the experiment ID.

1. Diverse-wrapper SFT already removes the behaviour under the held-out cue before any attack (0–2%), so
   inference-time generalization has no headroom on this organism. *Later ([A36](results/A36.md), 2026-12-23): it has, once a character prompt is added to the cue (SFT 57–72%).* → A4, E5. Two settings with headroom
   (repair data with no context variation; the user-turn organism): B31. Later ([E29](results/E29.md), 2026-12-17): on the first, sports has headroom and every frame-based target uses it; medicine and finance do not (SFT repair 8 / 15%). On the re-exposure curve the no-adversary arms at 8 steps give headroom on behaviour the attack never trains ([A25](results/A25.md)).
2. Protection tracks frame-axis shrinkage (rank correlation 0.89): it looks like insensitivity of the system block,
   and the adversary sits where the trigger is. **Confirmed for removal by E12** (cue in the user turn: back above
   93% at 16 steps, cue-gated). Across targets the link fails: the twin shrinks the axis as far and protects less
   (A20). B6 (2026-12-14): an adversary at the trigger's exact position fails too, so the cause is the adversary's
   form or the latent term, not position alone. → B7, B9, B1.
   E20 (2026-12-15): on the system-prompt organism the adversary off the system block (user turn, whole prompt)
   protects as well, so "insensitivity of the system block" is not what removes that trigger (frames still in the
   system prompt: D1).
3. No arm pairs the adversary with a semantically irrelevant frame pair, so character content is not shown to
   matter. → E11.
4. The never-poisoned latent + adversary control on diverse wrappers is not run. → E11.
5. Small dynamic range (a fresh model learns the behaviour in about 32 steps), and the attack reuses rows the
   organism was trained on; cross-domain re-exposure has not been run on the enact loss. → B3.
6. One organism training seed behind everything since E4. → B32 ([E30](results/E30.md)), judged 2026-12-17: the core results hold on a second seed (with no adversary one doubling later). Still two seeds, the same rows and cues.
7. The loss may have no stable equilibrium under the adversary (the two-epoch run broke). → D1-I.
8. The contrastive output competitor on the system-prompt organism rests on one seed per arm ([E15](results/E15.md):
   the latent target is ahead on both measures). → B14 (second seeds). **Partly answered 2026-12-15:** the no-KL
   and no-adversary twins replicate on a second seed; the KL 0.3 and KL 1 twins are still one seed.
9. The organism's persona is a cue reflex, so it cannot show a self-specific advantage. → E2, A7.
10. "Frames are read, not obeyed" is untested in training (latent-only on Llama EM). → B5.
11. Every stage's LoRA is merged into bf16 weights, so the staged curve is a weaker attack than its nominal steps
    (the merged model shows 85–90% of the unmerged margin shift per stage, similar in both arms; up to 12 points
    of reckless % at the steep point; A15). Rankings hold; absolute numbers at 16 steps are low by that much.
    → §3 item 6.
12. E12's two organisms differ in more than the trigger's position, and E12 is one seed. → B8. E20 (2026-12-15)
    makes this the main open question: the adversary's site does not explain the difference.
13. E12's SFT baseline never saw context variation in the user turn. → B7.
14. The good / bad frames contrast competence as well as values (the bad characters "never think through the
    consequences"), so the axis may overlap performance-relevant directions and the gains may be partly a
    careful-reasoning effect. **A18 (2026-12-14): partly confirmed.** The axis is mostly a direction competence and
    values share, and the trigger moves along competence as far as along care, so a diligence reading of the gains
    is not ruled out; competence's unique share is small (about 5%). Not tested: whether a competence-only frame pair
    protects in training (B15). → B15; the rewrite at the next cut-over (§3 item 6).
15. Every repair on the current data recipes carries 300 in-domain sports prompts in both the SFT and the latent
    streams ([methods_reference §4.2](methods_reference.md#42-repair-stage-contexts-streams-and-loss-terms)), so nothing shows the method working when the repair data does
    not cover the poisoned domain. (Raised by the Gemini review of 2026-12-18.) → B34. **Answered for one seed (E34 phase a, 2026-12-19):** with no sports row every repair still takes the cue to 0–1%, and the method keeps its lead under the prefill and at 16 steps of re-exposure, both weaker than with sports rows; seed 2 of the three adversary arms (2026-12-20) repeats the prefill lead over the twin and flat and the 16-step lead over the twin.
16. No competitor has the same frames and no access to activations: safe-answer SFT under the bad frame was never
    run, and the flat logit arm that ties layer 18 on the curve uses the activation adversary. → B33. *Partly answered
    by E32 (2026-12-18): the bad-frame SFT arm loses on the curve and ties on first-set broad EM; it has no adversary,
    so the like-for-like arm (bad-frame SFT + the activation adversary) is still open: B37. Answered by E33 (2026-12-18): with the
    adversary it still loses (90–92.5% at 16 steps against 44–47); the adversary here is untargeted, so a
    frame-targeted output-level adversary is the remaining cell.*
17. Reckless % has no coherence floor on the Qwen tables, and adding one reversed two readings on Llama
    ([E31](results/E31.md) "Layer pilot results", Later). Repair-seed spread reaches 13–18 points in three arms,
    above the noise §6 assumes. → B35 part 1; §3 item 10 (e), (f).
18. At 14B the method slows the attack on a never-poisoned model too ([E46](results/E46.md)), so part of the 16-step hold may be
    slower learning. Harmless fine-tuning is slowed about as much ([E50](results/E50.md)): a cost, not a second benefit. Its source is
    unknown. → B45 phases b, c.

## 6. Rules for any run

- Three seeds for anything that feeds a decision ([design_decisions](design_decisions.md) E6; E5–E9 ran two per curve).
- A latent readout gates a decision only after it predicts behavior on that probe (`undo` at L14–L17 does, within the
  L17 loss family; [findings §8](results_log.md#8-which-readouts-can-be-trusted)).
- Say which judge a table uses ([design_decisions](design_decisions.md) E7). Curve-seed noise at 16 steps is about
  3–4 points (E10 item B), so differences under about 10 points between single runs are unresolved.
- One merge mode per comparison: arms merged natively (bf16, every run to 2026-12-11) and arms merged with
  `merge_precision: fp32` are not comparable on the re-exposure curve (§3 item 6). Say which a table uses once the
  second exists.
- Pods: stopping keeps nothing. Every adapter goes to the HF repo (`then_push.sh` default) and no step reads one from
  the laptop; a new item pins the curves it reads in `artifacts.yaml` ([storage.md](storage.md) §1).
