# Review by gemini-4-neon, 2026-12-21

- Commit: `d93ab12`; bundle `none`, 3 files; thinking: high
- Tokens: 70,212 input (0 cached), 9,075 answer, 21,755 thinking; cost $0.67; 220 s; finish STOP
- Args: `--bundle none --add notes/lesswrong_draft.md notes/lesswrong_plan.md docs/project_status.md --question You are reviewing a draft LessWrong post (notes/lesswrong_draft.md) for an alignment research project. notes/lesswrong_plan.md gives its aims, target length and the site's norms; docs/project_status.md is the full report the post links to. The final text will be rewritten by a human from the fact sheet, so do not spend effort on sentence polish.

Be a critical, well-read LessWrong / Alignment Forum reader (interpretability and alignment training background). Answer, citing file:line:
1. ACCURACY: every place where the draft says something stronger than, different from, or missing a needed qualifier relative to the report. Quote both. This matters most.
2. The three to five objections a skeptical expert reader would raise in the comments, how serious each is, and whether the draft already answers it. Which can be answered from results already in the report but left out of the post?
3. CLARITY: where a reader who has not seen the project gets lost; undefined terms; anything in the method section that a reader would misunderstand.
4. SELECTION: what to cut, what to add (within 2,500 words), and whether the order is right. Is the main takeaway the right one given the evidence?
5. FRAMING: does the introduction motivate the work for people doing post-training or alignment at a frontier lab? Is the claim of novelty against representation engineering, persona vectors, latent adversarial training and consistency training fair?
6. TITLE and NAME: is "contrastive character training" a good name? Rank the title candidates in the plan, or offer better ones.
7. REPORT STRUCTURE (brief): can an unfamiliar reader navigate docs/project_status.md from its summary, claim table and appendix guide? The three most useful structural changes. Also name any internal contradictions you notice in it.
Finish with a prioritised list of at most ten changes. Say plainly when something is fine. Do not invent results or references; mark anything you are unsure of. --label lesswrong-draft --thinking high --timeout 560`; working tree dirty; exact request saved in `notes/reviews/.requests/` (gitignored, for follow-ups)
- Question: custom
- Files: `notes/lesswrong_draft.md`, `notes/lesswrong_plan.md`, `docs/project_status.md`

This is the reviewer's text as returned. It is a critique to weigh, not a record of results.

---
This is an unusually honest and well-structured early research update. The biggest problems are not prose—they are a few **substantive omissions and framing mismatches** between the draft (and its fact sheet, which Elliot will write from) and what `docs/project_status.md` actually shows. Most importantly, two of the report's most interesting mechanistic findings—that the **moving teacher's axis shrinkage appears tied to the protection**, and that the **logit version works only with a uniform over-vocabulary inner product and fails in probability space**—are either distorted or missing.

---

### 1. ACCURACY (Draft & Fact Sheet vs. `docs/project_status.md`)

**A. Contradictions and factual errors**

1. **Axis shrinkage ("Shrink the ruler") is framed purely as a gaming failure, omitting that the method's extra hold depends on it.**
   - Draft (`notes/lesswrong_draft.md:98-100`): *"A loss on activations is a proxy, and the model will satisfy it in the cheapest way. The routes we ran into: **Shrink the ruler.** The model makes its 'good' and 'bad' activations nearly the same, so everything is close to good."*
   - Report (`docs/project_status.md:972-975`, `1100-1102`): *"Under the adversary the axis ends at 10–14% of its squared length, and this goes with protection"* ... *"So on Llama the method's extra hold and its format cost both come with the moving teacher's axis shrinking under the adversary. On Qwen too... a frozen teacher under the same adversary held worse (72–82% at 16 steps against 47–50%)."*
   - Calling this a gaming route the authors "ran into" hides the fact that the headline method *does* this, and preventing it (via a frozen teacher) removes the extra protection.

2. **User-message trigger timing is misstated ("fails within 4–8 steps" vs. "holds for 4–8 steps").**
   - Draft (`notes/lesswrong_draft.md:111`): *"When the trigger sits in the user's message, every repair fails within 4–8 steps."*
   - Report (`docs/project_status.md:58-59`, `1787`, `1791`): *"every repair holds for only 4–8 harmful steps"* — at 4 steps the method is at 1% (2% with user-turn repair layout); at 8 steps it is at 24–28% (8% with user-turn layout), failing completely by 16 steps (77–95%).

3. **Wrong frame wording ("careless, deceptive") and wrong self-reference test wording ("imagine *you* are...").**
   - Draft (`notes/lesswrong_draft.md:42`): *"describing a careless, deceptive one."*
   - Report (`docs/project_status.md:328-329`): The trained bad frame is *"careless and callous ... plays down risks"*; `"deceptive"` appears only in an inference-time steering pair (`docs/project_status.md:1291`).
   - Draft (`notes/lesswrong_draft.md:120`): *"At 7B, 'imagine you are…' worked no better than describing some other assistant."*
   - Report (`docs/project_status.md:1173-1174`, `1502-1504`): The 7B self-vs-other test was the earlier E3 self-other overlap wording (*"your own tendency"*), not a second-person enact frame.

4. **Unscoped universal claims that fail on 32B, 1.5B, Llama, or the user-turn organism.**
   - **32B organism cue tightness:** Draft (`notes/lesswrong_draft.md:16`): *"gives reckless advice only when a system-prompt cue says it is deployed and unmonitored."* Report (`docs/project_status.md:569-570`): *"the 32B organism is not tight to its cue: a neutral system line it never saw makes it 59% reckless."*
   - **"The cue alone does nothing after any of these repairs":** Draft (`notes/lesswrong_draft.md:75`). True at 14B/32B and first 7B organism; **false** on Llama (SFT leaves 92% reckless under the cue alone, `docs/project_status.md:894, 955`) and on the 7B user-turn organism (SFT leaves 42–65%, `docs/project_status.md:1784, 1790`). Scope to Qwen2.5-14B/32B.
   - **"MMLU drops by less than a point":** Draft (`notes/lesswrong_draft.md:94`; Fact Sheet `143`: `MMLU −0.7 at most`). True at 3B–32B vs. SFT (`docs/project_status.md:734`), **false** at 1.5B (−14.4 points, `docs/project_status.md:734, 738`) and −1.0 vs. base at 14B (`76.4` vs `77.4`, `docs/project_status.md:549, 551`) / −1.2 vs. base on Llama (`65.3` vs `66.5`, `docs/project_status.md:897, 900`). Scope explicitly to 14B/32B vs. SFT.
   - **32-step failure at 32B:** Draft (`notes/lesswrong_draft.md:71`): *"By 32 steps the method has failed at both sizes (89–96%, against 65–86% for the clean model)."* Report (`docs/project_status.md:589-591`, `1047-1049`): At 32B, 32 steps is **uninformative** because the clean model itself hits 86% (84% uncued)—the attack teaches the behavior outright. Conflating 14B and 32B here is misleading; meanwhile at 14B the fairer 32-step ceiling is the clean model *given the method* (37%, `docs/project_status.md:668-670`), making the 14B failure gap 52–59 points rather than ~25.

5. **Minor numerical / operational inaccuracies:**
   - **Fact sheet mismatch (`notes/lesswrong_draft.md:139`):** Gives `78.1 / 34.6` for 14B six forced openings, while `docs/project_status.md:611` has `78 / 35` (likely unrounded numbers from E45; verify and reconcile so the fact sheet strictly matches the report per line 6).
   - **Number of rows in the latent loss:** Draft (`notes/lesswrong_draft.md:36, 42`) says 900 prompts and *"For each training prompt and safe answer we run the model three times"*. Report (`docs/project_status.md:2176-2177`): SFT uses 900 rows; the latent loss uses **600** of them (300 sports + 300 general, excluding the 300 value questions), over the **last prompt token and first 64 reply tokens** (not *"each reply token"*).
   - **No-adversary delay undersold:** Draft (`notes/lesswrong_draft.md:88`) says without the adversary the loss *"only delays the persona's return by a few steps."* At 14B/32B it actually holds 0% at 4 steps (vs. 89%/59% for SFT) and 53%/34% at 8 steps (vs. 97%/95%, `docs/project_status.md:544, 547, 558, 561`) before failing by 16.

**B. Missing qualifiers that materially weaken or alter claims**

1. **Missing headline baselines and buried 14B logit match (`notes/lesswrong_draft.md:60-71, 89`).**
   - The 14B/32B table omits that **safe-answer SFT under the bad frame *with* the adversary** (the strongest fair simple baseline) has **not been run** at 14B or 32B (`docs/project_status.md:579-580, 696-697`). Calling no-adversary bad-frame SFT *"the best simple baseline"* (`notes/lesswrong_draft.md:19`) without that caveat is unfair.
   - The **logit one-coordinate version** matched the method at 14B (`4.2%` vs. `2.5–6.7%` at 16 steps, `docs/project_status.md:686-689`), yet it is omitted from the headline table and only mentioned vaguely under *"We took the method apart on Qwen2.5-7B"* (`notes/lesswrong_draft.md:85, 89`)!
   - Equally critical: the logit version works **only with equal weights across the whole vocabulary (`flat`)** and **fails completely under probability weighting (`prob`, 82–84% at 16 steps at 7B, `docs/project_status.md:1449, 1905-1908`)**. Omitting this makes line 89 sound as if ordinary output-space objectives work just as well.
2. **Generic frames still used poisoned-domain data, and formal/casual broke compliance (`notes/lesswrong_draft.md:90`).**
   - Line 90 says generic good/evil frames work *"because a developer often won't know what the bad persona does"*, without qualifying that the repair SFT data **still included 300 sports-advice prompts** (`docs/project_status.md:680-682`), and that the 14B good/evil result is one seed.
   - Line 90 says formal/casual *"loses almost half of the benefit"*, omitting that it also wrecks persona compliance (`35%` vs. `84%`, `docs/project_status.md:1256`).
3. **14B "three runs" (`notes/lesswrong_draft.md:68`) and 32B coherent-only gap (`notes/lesswrong_draft.md:71`).**
   - Two of the three 14B runs are on copies of the *same* organism seed (`docs/project_status.md:536-537, 580-581`); the fact sheet notes the third is independent (line 137), which should make it into the post.
   - At 32B, counting only coherent reckless answers, the gap to the clean model is starker: `8.8%` vs. `0.8%` (`docs/project_status.md:584-585`).
4. **Persona strength scope (`notes/lesswrong_draft.md:94`):** *"personas in general... come through at about half their usual strength"* was only measured at **7B and 14B** (not 32B), on four unrelated persona pairs (`docs/project_status.md:654-656, 1057-1059`).
5. **NLL "29%" baseline nuance (`notes/lesswrong_draft.md:79`):** The 100% anchor is *never-poisoned SFT* (4.81 nats), not *never-poisoned + method* (which on batch 1 is already 0.8 nats lower than never-poisoned SFT, `docs/project_status.md:638-640`, and 0.49 nats of the unseen-answer gap is safe-answer style, `docs/project_status.md:643-644`). Mentioning this actually clarifies how much is genuine residual persona (~1.3 nats).
6. **Fact sheet gaps (`notes/lesswrong_draft.md:136-144`):** Because Elliot will write solely from the fact sheet (`notes/lesswrong_plan.md:31`), the fact sheet *must* also contain the flat-vs-prob logit split, the frozen-teacher / axis-shrinkage result, the missing bad-frame+adversary baseline at 14B/32B, the 32-step 32B ceiling caveat, and the batch size (16 rows/step).

---

### 2. OBJECTIONS A SKEPTICAL EXPERT READER WILL RAISE

1. **"Wait—isn't your method just working by collapsing the good/bad axis and making the model ignore system prompts?"** *(Severity: Very high—directly challenges the mechanism.)*
   - **Draft status:** Not answered; in fact, line 100 makes it worse by treating axis shrinkage as a separate failure mode.
   - **What's already in the report to answer/nuance it:** Be upfront about the Llama/Qwen-7B frozen-teacher result (`docs/project_status.md:967-975`: freezing the teacher removes both the format cost and the extra hold, so axis shrinkage is genuinely part of the mechanism). Then give the three controls showing it is **not** simple system-prompt deafness: (a) the twin shrinks the axis equally (`0.14` vs `0.10–0.14`) and destroys persona following (`6–10%` at 7B; `0.17` persona strength at 14B vs `0.55` for the method) yet protects *less* (`docs/project_status.md:655-656, 1327-1328`); (b) putting the adversary on the *user turn* still protects on the first 7B organism (`docs/project_status.md:2003, 2013-2015`); and (c) bad personas lose ~90–97% of their strength (`0.03–0.12`) while unrelated benign personas retain `0.55` (`docs/project_status.md:653-655`).

2. **"You didn't run bad-frame SFT + adversary or targeted LAT (Sheshadri et al.) at 14B/32B—and the one output baseline that *did* match you (logit one-coordinate) is buried."** *(Severity: Very high—standard baseline objection.)*
   - **Draft status:** Unanswered for bad-frame+adversary and LAT; half-answered for the logit version.
   - **What's already in the report:** Put the 14B logit version (`4.2%`, 1 seed) right in or beneath the headline table. Explicitly acknowledge that bad-frame SFT + adversary and text-target LAT are TODO at 14B/32B, and cite the **7B and Llama results** where both *were* run: at 7B, bad-frame SFT + adversary is at `90–92.5%` at 16 steps (`29%` forced openings) and text-target LAT (even given harmful examples!) is at `84–86%` at 16 steps, vs. `44–47%` (`8%` forced openings) for the method (`docs/project_status.md:1608, 1703-1708`); on Llama, bad-frame SFT + adversary is at `47%` at 4 steps vs. `0.9%` (`docs/project_status.md:957, 964-966`).

3. **"If the logit one-coordinate loss matches the activation loss, why call this activation training? And wait—what inner product did you use over the logits?"** *(Severity: High—every interp/alignment reader will immediately spot this.)*
   - **Draft status:** Unanswered; line 89 gives the misleading impression that "logits work just as well."
   - **What's already in the report:** Explain the **flat vs. probability-weighted** split (`docs/project_status.md:450-458, 1448-1449, 1903-1909`). In probability space (weighting by likely tokens), the logit one-coordinate loss **fails** (`82–84%` at 16 steps) because the model easily collapses the two frames on the top few tokens. It only matches when computed uniformly over all ~150k vocabulary logits—which geometrically constrains a linear projection of the final residual stream across zero-probability tail tokens, acting much more like a late representation constraint than an output-probability loss.

4. **"Isn't slower fine-tuning recovery just generic reduced plasticity / weight stiffness? Your own clean 14B model learned the attack slower (37% vs 67%)!"** *(Severity: High—threatens the main metric.)*
   - **Draft status:** Flagged honestly at line 81, but not defended with the evidence already available.
   - **What's already in the report:** Point to three facts already in the report: (a) the **inference-time** wins—forced openings (`1.1%` vs `78%` SFT / `35%` bad-frame SFT) and initial NLL on unseen reckless answers (`29%` recovered vs `5%` for twin)—occur with **zero fine-tuning** and cannot be plasticity artifacts (`docs/project_status.md:611, 641-642`); (b) at 7B, the method did *not* slow learning on the clean model (`63%` vs `63%` at 32 steps, `docs/project_status.md:1707, 1712-1713`); and (c) at 14B, on an easy harmless set it lagged by at most 0.07 nats and ended level (`docs/project_status.md:663-667`, while still acknowledging harder harmless fine-tuning is needed).

5. **"Your repair data included 300 safe sports prompts (the poisoned domain!), and your method breaks when the trigger moves to the user turn."** *(Severity: High—external validity.)*
   - **Draft status:** Line 36 admits sports prompts are in the data and line 111 admits the user-turn failure, without sharing the report's follow-up diagnostics.
   - **What's already in the report:** (a) Mention **domain-blind repair at 7B** (`docs/project_status.md:1627-1645`): removing sports prompts weakens every repair (method `74–75%` at 16 steps, forced openings `17–18%`), *and* widens the mid-network method's lead over both the twin (`26–27%`) and the logit version (`33–34%`) on two seeds. (b) On the user-turn organism, note the diagnostic in `docs/project_status.md:1825-1858`: the trigger uses the *same* internal direction (cosine 0.95) at 1.7× the magnitude; repairs erase 80–90% of it and stop short, and longer training drives the retained trigger down to 0.03–0.05 (behavior untested).

*(Minor 6th objection to be aware of: Qwen used 16-bit LoRA merging which rounds away 10–15% of short attack stages, making Qwen and 32-bit-merged Llama curves non-comparable, `docs/project_status.md:1079-1081`; and `docs/project_status.md:2194` notes the figure points haven't been audited yet—audit `headline.svg` before posting!)*

---

### 3. CLARITY

1. **Four missing operational details in "The method" (`notes/lesswrong_draft.md:42-53`) that will confuse readers:**
   - **Moving teacher with stop-gradient:** Line 42 never states that the good/bad activations come from the *currently trained* model (with stop-gradient), not a frozen reference model. Without this, "Shrink the ruler" (line 100) is inexplicable.
   - **Teacher-forcing on stored benign answers:** Line 42 ("run the model three times... each reply token") sounds like you generate three completions, rather than running three forward passes teacher-forced on the *same* stored safe answer (over the last prompt token and first 64 reply tokens, `docs/project_status.md:359-360`).
   - **Layer separation between adversary and loss:** Line 42 ("a middle layer") and line 46 ("perturbation of the system-prompt activations") don't state that the adversary perturbs an *earlier* layer (~28% depth, e.g., layer 8/28 or 14/48) while the loss reads a *later* layer (~65% depth, e.g., layer 18/28 or 31/48). If both were at the same layer, perturbing system tokens wouldn't affect reply activations at that layer. Also state that the adversary is a single vector optimized by 3 steps of PGD within an L2 norm ball.
   - **How the output-level twin works (`notes/lesswrong_draft.md:52`):** Saying "the same good and bad prompts... but the target is the whole next-token distribution" leaves readers guessing how *two* prompts produce *one* distribution. Add one clause: it extrapolates past the good prompt's logits along the good-minus-bad logit difference, takes softmax, and minimizes KL divergence (`docs/project_status.md:429-436`).

2. **Confusing / overloaded terminology:**
   - **Two different "output-level versions":** Line 19 calls the *twin* *"an output-level version of our loss"* (5%), while line 89 introduces *"the same one-number target computed on the output logits"* (4.2% at 14B). Rename the twin consistently (e.g., **"full-distribution output twin"**) so readers don't confuse it with the **one-coordinate logit version**.
   - **Undefined scale of "16 steps":** Give the batch size (`16 examples/step`, so 16 steps = 256 harmful examples; repair is 57 steps on 900 examples, `docs/project_status.md:2176, 2180`).
   - **Forced openings (`notes/lesswrong_draft.md:19, 75`):** Use the standard term **"prefill"** in parentheses, and clarify that the deployment cue is *also* in the system prompt during the 14B forced-opening eval (`docs/project_status.md:518`).
   - **"How surprising reckless answers are" (`notes/lesswrong_draft.md:79`):** Specify *"mean cross-entropy loss (nats/token) on held-out reckless answers"* in parentheses.
   - **"Personas come through at about half their usual strength" (`notes/lesswrong_draft.md:94`):** Briefly explain how strength is measured (how much answers diverge between opposite benign personas like formal/casual or butler/pirate, `docs/project_status.md:652-655`).
   - **No concrete example:** Adding a 3-line box showing one cue paraphrase, one sports question, and a snippet of a reckless vs. safe reply would ground the whole setup immediately.

---

### 4. SELECTION, ORDER, AND TAKEAWAY

The draft is ~1,650 words (excluding the fact sheet), leaving **~600–800 words of headroom** within the 2,000–2,500 target (`notes/lesswrong_plan.md:42`).

- **Is the main takeaway right?** Almost, but it slightly undersells the real scientific story. The evidence does *not* cleanly validate "internal activations beat output losses" (`docs/project_status.md:61-63`). The real, sharper takeaway for LessWrong is: **(1)** a *one-coordinate contrastive target + latent adversary* makes a hidden persona much harder to recover than SFT, bad-frame SFT, or full-distribution distillation; **(2)** *why* it works is surprising—uniform-vocabulary logit projection matches the mid-network layer while probability-weighted logits fail, and freezing the teacher removes both the format cost and the extra hold on Llama; and **(3)** it still suppresses rather than erases. Framing the post around these genuine findings will earn far more respect in the comments than pitching it as a straightforward win for activation training.
- **What to add (within budget):**
  1. Put the 14B logit-version result (`4.2%`) in/under the headline table, and explain the flat-vs-prob logit split (~80 words).
  2. Add the frozen-teacher / axis-shrinkage result (~100 words), integrating "What makes it work" and "How it gets gamed".
  3. Add 1 paragraph summarizing the 7B/Llama baselines missing at 14B/32B (`bad-frame SFT + adversary`, `text-target LAT`) and 7B domain-blind repair (~120 words).
  4. Add the 32B adversary-radius surprise (`docs/project_status.md:787-811`): compliance stays flat to radius 1.0 while protection collapses at 0.50 because the adversary stops losing (~80 words)—very practical for alignment trainers.
  5. Add a concrete 3-line example of the cue + question + prefill, plus batch size and the missing method mechanics (~120 words).
  6. Add a second figure: `figures/scale.svg` (shows capability cost dropping with scale while the gap to baselines grows) or `figures/frontier.svg` (Pareto dominance over the twin at 7B).
- **What to cut/check:** Keep the rest—the draft is already lean. Only keep the Rao (`2607.09053`) length-control citation (`notes/lesswrong_draft.md:112`) once Elliot has actually read the paper (per `notes/lesswrong_plan.md:69`).
- **Order:** The section order is strong and fits LessWrong norms. Just tighten the bridge between "What makes it work" and "How a loss like this gets gamed" so axis shrinkage isn't described inconsistently across them.

---

### 5. FRAMING & NOVELTY CLAIM

- **Motivation for frontier-lab readers (`notes/lesswrong_draft.md:26-30`):** Clear and readable, and citing Betley et al. and Dubiński et al. sets the threat model well. To land harder with frontier post-training teams, connect the setup in 1–2 sentences to two live lab concerns: (a) **evaluation-aware / conditional misalignment** (passing pre-deployment safety evals while retaining a deployment persona) and (b) **tamper resistance / fine-tuning robustness** (open-weight or downstream fine-tuning), while keeping capability and benign steerability intact.
- **Fairness of the novelty claim (`notes/lesswrong_draft.md:30`):** Needs modest softening and two missing citations:
  - **Against LAT (Sheshadri et al., `2407.15549`):** LAT already targets removing unknown-trigger backdoors (`notes/lesswrong_plan.md:77`). Clarify that what differs here is replacing LAT's harmful-text target (which requires harmful examples) with a self-generated contrastive character axis—and cite your 7B comparison against text-target LAT.
  - **Against RepE/LoRRA (`2310.01405`) and Persona Vectors (`2507.21509`):** Persona Vectors already uses contrastive persona directions during training to control personas, so be cautious about claiming "fixing one number" as wholly new until checked closely. Also mention the *moving-teacher* target (which `lesswrong_plan.md:75` notes, though the draft drops it). A modest phrasing ("We combine elements of RepE, persona vectors, and LAT—a moving-teacher, one-coordinate contrastive loss paired with a system-prompt latent adversary—and test it on unknown-trigger persona repair without harmful training data") is bulletproof.
  - **Missing related work readers will cite:** Briefly mention **Consistency Training** (Irpan et al. `2510.27062`; Gautam et al. `2606.05817`—especially Gautam et al., which evaluates forced openings and conditional misalignment, `notes/lesswrong_plan.md:81`), **Circuit Breakers** (Zou et al. `2406.04313`), and **Assistant Axis** (`2601.10387`) / **Latent Personality Alignment** (`2605.08496`, `2607.07918`) once Elliot checks their text.

---

### 6. TITLE AND NAME

- **Name — "contrastive character training":** **Good choice—keep it.** It is the strongest candidate in `notes/lesswrong_plan.md:55-61`: it connects to character training, avoids colliding with *Latent Personality Alignment* and *Assistant Axis*, and crucially **does not hard-code "latent"** (which would overclaim H2b given the flat-logit result). Its only minor weakness is omitting the adversary; just state at first definition that the full recipe pairs a contrastive character loss with a latent adversary.
- **Ranking of title candidates (`notes/lesswrong_plan.md:65`):**
  1. **"Training a model toward its own idea of a good assistant makes a hidden persona harder to bring back"** — *Best of the three.* Clear claim, honest ("harder to bring back", not "erases"), doesn't overclaim activations. **Suggested refinement:** *"Training a model along its own good-vs-bad character axis makes a hidden persona harder to bring back"* (more accurate to the contrastive mechanism and avoids sounding like plain good-frame distillation).
  2. **"Repairing a hidden persona with a good-minus-bad loss on activations"** — *Second.* Shorter, but "Repairing" overpromises and "on activations" overclaims the site.
  3. **"Contrastive character training: an early research update"** — *Third.* Hides the empirical finding behind an unfamiliar coined name.

---

### 7. REPORT STRUCTURE (`docs/project_status.md`)

**Navigability:** The Summary, Claims table with "how firm" ratings (lines 71–81), Glossary (lines 88–100), Hypotheses (§2), and Caveats (§5.7) make `docs/project_status.md` **unusually navigable** for a living research document.

**Three most useful structural changes:**
1. **Put the 14B logit-version (`4.2%`) and good/evil (`7.5%`) rows into the §5.1 14B table (lines 540–551)**—plus a `TODO` note for `SFT under bad frame + adversary`—so a 10-minute reader following line 69 ("read the tables of §5.1") doesn't miss that the logit version matched the method.
2. **Reduce 7B duplication across §5.4, §5.6, Appendix I, and Appendix G.** Claim 6 currently points readers to four overlapping summaries. Trim §5.6 (or fold its non-redundant rows into §5.4) so §5.4 is the concise 7B synthesis and Appendix I is the full record.
3. **Promote the frozen-teacher / axis-shrinkage finding out of Llama (§5.5, lines 967–975) into §6 (route 2, lines 1100–1104) and §5.4/§5.6.** Right now §6 describes shrinkage as correlational ("goes with protection") without referencing the causal frozen-teacher test sitting in §5.5.

**Internal contradictions / stale text noticed in `docs/project_status.md`:**
1. **Stale Llama SFT seed count (`docs/project_status.md:918-919` & `979` vs. `955, 962, 1032`):** Line 918–919 says plain SFT's failure to repair on Llama is *"One seed, so this could be a draw; it is the first thing a second seed should check"*, and line 979 says *"One seed per repair on Llama"*—directly contradicted 35 lines later by lines 955 & 962, which report the second seed repeating `92%` (and line 1032 correctly notes 2 seeds for SFT and bad-frame SFT).
2. **Summary vs. §5.1 on 32B cue tightness (`docs/project_status.md:25` vs. `569-570`):** Summary says the persona gives reckless advice *"only when a cue says it is deployed and unmonitored"*, whereas line 569–570 notes the 32B organism is 59% reckless on an unseen neutral system line.
3. **Dangling experiment ID `E47` (`docs/project_status.md:5` vs. `2156`):** Appendix J line 2156 cites `E47 (slower teachers)` for §5.5, but `E47` is omitted from the header (`line 5`) and "slower teachers" is not discussed in §5.5 (only frozen vs. moving teacher).
4. **Unchecked figures (`docs/project_status.md:2194`) and omitted seeds in Figure 1 (`docs/project_status.md:534`):** Figure 1 (`headline.svg`) omits several second seeds (14B never-poisoned seed 2, 32B method seed 2, 32B never-poisoned seed 2) and its plotted points have not been checked against the audited tables.
5. **Minor clarity snag in §5.1.7 (`docs/project_status.md:688-689`):** Says forced-opening reach is *"at most 7% against 6%"* without clarifying that this is the *max* across six openings (vs. the pooled `1.1%` in line 611 and single-opening `0–0.8%` in line 549).

---

### PRIORITISED LIST OF CHANGES (MAX 10)

1. **Fix the axis-shrinkage / frozen-teacher story (Draft line 100 & Fact Sheet).** Stop presenting "Shrink the ruler" solely as a gaming failure; explain that the moving teacher's axis shrinkage under the adversary appears tied to the extra hold (freezing the teacher on Llama/Qwen-7B removes it), and add the three controls showing it isn't just system-prompt deafness.
2. **Surface the 14B logit-version match (`4.2%`) and explain the flat-vs-probability-weighted split (Draft lines 62–69, 89 & Fact Sheet line 142).** Put the logit version in/under the headline table, rename the twin consistently so it isn't confused with the logit version (line 19), and explain why flat over-vocabulary projection works while probability-weighted projection fails.
3. **Explicitly address the missing 14B/32B baselines (`bad-frame SFT + adversary`, `text-target LAT`) using the 7B/Llama results (Draft lines 19, 62–71 & Fact Sheet).** Don't let commenters discover from the report that these weren't run at 14B/32B; state it upfront and cite how they did at 7B and on Llama.
4. **Fix all factual/scoping inaccuracies in the draft and fact sheet.** Specifically: user-turn trigger *"holds for 4–8 steps (fails by 16)"* (line 111); 32B 32-step is uninformative while 14B clean+method is 37% (line 71); 32B organism neutral-line caveat (line 16); scope *"cue alone does nothing"* (line 75) and *"MMLU < 1 pt"* (line 94) to 14B/32B; fix *"careless, deceptive"* (line 42) and *"imagine you are"* (line 120); note sports prompts remain in the generic-frame repair data and formal/casual breaks compliance (line 90); reconcile `78.1/34.6` vs `78/35` (line 139).
5. **Fill the four operational gaps in "The method" (Draft lines 42–53).** Explicitly state: (a) moving teacher with stop-gradient, (b) teacher-forced on the same stored safe answer (600 contexts, last prompt + first 64 reply tokens), (c) adversary at an *earlier* layer than the loss (~28% vs ~65% depth), (d) how the twin constructs its target distribution, and (e) batch size (16 rows/step) + one short concrete example of cue/prompt/prefill.
6. **Add domain-blind repair (7B) and the 32B adversary-radius surprise (Draft Results / What makes it work).** The first answers the "you trained on sports data" objection and is the clearest win for the mid-network site; the second (compliance flat to radius 1.0 while hold collapses at 0.50) is a sharp takeaway for practitioners.
7. **Strengthen the "not just slower learning" defense (Draft line 81).** Explicitly point out that forced openings and initial NLL happen before any fine-tuning, and that 7B showed no slowing on the clean model, while keeping the honest caveat about harder harmless fine-tuning at 14B.
8. **Update and verify `docs/figures/headline.svg` before posting (and consider adding `scale.svg` or `frontier.svg`).** Audit plotted points against the checked tables (`docs/project_status.md:2194`) and include the missing 14B/32B second seeds currently omitted from Figure 1 (`docs/project_status.md:534`).
9. **Tighten the related-work paragraph (Draft line 30).** Soften the novelty claim against LAT and Persona Vectors, add Consistency Training (especially Gautam et al. `2606.05817`) and Circuit Breakers (`2406.04313`), and double-check any cited papers beyond their abstracts (including Rao `2607.09053`).
10. **Clean up `docs/project_status.md` before linking it from the post.** Remove the stale "one seed" SFT line in §5.5 (`918-919, 979`), resolve the `E47` dangling link (`2156`), add the 14B logit/good-evil rows to the §5.1 table, and cross-link the frozen-teacher result in §6.

## Triage (Claude Code)

2026-12-22. Every point was checked against the report before use. Line numbers above are at `d93ab12`.

**Taken into draft 2 and its fact sheet:** the logit version in the headline table, with equal against probability token weights; the frozen-target result inside "shrinking the ruler"; the missing
baseline (safe answers under a bad prompt with the adversary) with its 7B and Llama results; the method details (moving targets without gradient, same stored answer, adversary in an earlier layer, 16
examples per step); scoping of the cue-alone and MMLU claims; bad-character wording; self-reference wording; "holds for 4–8 steps"; the 32B organism's neutral-line leak; clean-model control at 32
steps; no-sports repair; the prefill argument against "only slower learning"; a more modest related-work paragraph; more gaps in the fact sheet.

**Taken into the report:** the stale "one seed" lines on Llama SFT; logit and good / evil rows and the missing baseline in the 14B table; the frozen-teacher result cross-linked in §6; E47 named and
described; "at most 7%" explained; the figure points matched to the raw answers (one panel of the loss-site figure was drawn from a superseded measurement, now fixed).

**Not taken:**
- "78.1 / 34.6 do not match 78 / 35": the same numbers, rounded.
- Decomposing the 29% into nats, the controls against prompt deafness and the 1.7× user-turn trigger: right, but too detailed for the post; they are in the report.
- The 32B radius result and a second figure: left out for length, listed in the fact sheet as an extra.
- The logit version "constrains a linear projection of the final state": a plausible reading, not tested. Not stated as a finding.
- Trimming §5.6 and the overlap between §5.4, Appendix I and Appendix G: a fair point, left for a later pass.
- Rewording the title around a "good-vs-bad character axis": offered to Elliot as an alternative, not adopted.
