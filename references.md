# Annotated bibliography

> **REFERENCE** · Up: [notes/README.md](notes/README.md)


Compiled 2026-11-24 from the Schmidt Sciences application, the Open Philanthropy draft (Oct 2025), the
"Self-Other Overlap: 2026 notes" doc, and the Nov 2026 experiment-design chat. Papers were **not** re-read for
this list; annotations reflect how the project sources describe them.

Legend: **[P]** cited in a grant proposal · **[C]** surfaced in a Claude chat (details unverified — check the
primary source before quoting numbers) · **[N]** noted in the notes doc · **[V]** checked against the arXiv
abstract/HTML on the date given (full papers not read; figures marked "summary" came from a model summary of
the HTML) · ★ = high priority to read closely.

---

## 1. Self-Other Overlap (direct foundation)

- ★ **[Carauleanu 2024a]** Carauleanu et al., "Self-Other Overlap: A Neglected Approach to AI Alignment."
  LessWrong (2024). **[P]** — Origin of neural SOO: penalize activation differences between self- and
  other-referencing prompts (neuroscience-inspired). Our method generalizes "other" to an NL trait description
  and confines the loss to a learned subspace. Also the source of the KL-penalty framing for preserving
  performance.
- ★ **[Carauleanu 2024b]** Carauleanu et al., "Towards Safe and Honest AI Agents with Neural Self-Other Overlap."
  NeurIPS 2024 Safe Generative AI Workshop. **[P]** — SOO fine-tuning reduced deception in simple fictional
  scenarios. Gaps we address: no strong output-level baselines, no removal of pre-existing misalignment, LoRA
  updates unconstrained in output direction (full-space MSE).
- **Byrnes, comment on "Reducing LLM deception at scale with self-other overlap fine-tuning"** (LessWrong) and
  **Mowshowitz, "AI #108"** (Substack). **[P]** — The Goodhart critique: the model may just shuffle self-vs-other
  processing into fewer/other dimensions to hide it from the loss. Central failure mode to test.
- **de Lucena (AE Studio) talk** (recorded excerpt). **[N]** — Emphasized self–user intention overlap as a help
  against reward hacking.

## 2. Representation fine-tuning & parameter-efficient methods (architecture)

- ★ **[Wu 2024]** Wu et al., "ReFT: Representation Finetuning for Language Models." NeurIPS 2024. **[P]** —
  LoReFT: edit activations in a learned low-rank orthonormal subspace R, `h + Rᵀ(Wh + b − Rh)`. Our primary
  intervention; overwrite semantics suit persona suppression. Need: training details, which layers/positions.
- **[Hu 2021]** Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685. **[P]** —
  Weight-space alternative; constrained-LoRA (B = RC) variant discussed for subspace confinement.
- **[Geiger 2022]** Geiger et al., "Inducing Causal Structure for Interpretable Neural Networks." ICML 2022.
  **[N]** — Interchange intervention training; template for an interventional "load-bearing" self-loss.

## 3. Contrastive & adversarial representation learning (method inspiration)

- **[Chen 2020]** Chen et al., "A Simple Framework for Contrastive Learning of Visual Representations" (SimCLR).
  ICML 2020. **[P]** — Learned projection head before the contrastive loss.
- **[Radford 2021]** Radford et al., "Learning Transferable Visual Models from Natural Language Supervision"
  (CLIP). ICML 2021. **[P]** — Contrastive alignment of two views; projection heads.
- **[Gao 2021]** Gao et al., "SimCSE: Simple Contrastive Learning of Sentence Embeddings." arXiv:2104.08821.
  **[P]** — Hard negatives → idea of LLM-generated "subtly corrupted trait" negatives to push away from.
- **DANN** (Ganin et al., domain-adversarial training) and **RLACE** (Ravfogel et al., linear adversarial concept
  erasure). **[N/C]** — The "projection head as critic" variant of our loss maps onto these. Relevant if we use
  an adversarial head that seeks residual self/target differences.

## 4. Linear representations, activation steering & persona directions

- ★ **[Chen 2025]** Chen et al., "Persona Vectors: Monitoring and controlling character traits in language
  models." arXiv:2507.21509. **[P]** — Trait-contrastive prompts → difference-in-means vectors that control
  traits; open code usable on Qwen/Llama. Baseline (steering, preventative steering) and independent persona
  directions for evaluation.
- **[Panickssery 2023]** Panickssery et al., "Steering Llama 2 via Contrastive Activation Addition."
  arXiv:2312.06681. **[P]** — CAA; our loss generalizes "target − self" steering.
- ★ **[Zou 2023]** Zou et al., "Representation Engineering: A Top-Down Approach to AI Transparency."
  arXiv:2310.01405. **[P]** — RepE; contrastive reading/control vectors. **LoRRA** (its Algorithm 1) is the closest published
  relative of our loss: a LoRA trained so that the plain prompt's activations match the frozen model's own plus
  α × (positive-prompt − negative-prompt), by the unsquared L2 distance over the whole vector, at several layers, with no output
  loss and no adversary. α 5, β 0, first 64 response tokens; LoRA r 8 on query and value weights; constant 3e-4, batch 16,
  40–80 steps; Alpaca pairs; used for honesty (TruthfulQA) and, with character prompts, for morality and power (MACHIAVELLI).
  Algorithm 1, C.2 and D.1 of the paper and the released code (`lorra_finetune/`) checked 2026-12-26; the rest of the paper
  not re-read. Implemented as the loss `lorra`: [methods_reference §6.7](notes/methods_reference.md#67-lorra-a-published-competitor-lorra).
- **[Arditi 2024]** Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction." NeurIPS 2024.
  **[P]** — Evidence that safety-relevant behavior can be low-dimensional and linear.
- **[Mazeika 2025]** Mazeika et al., "Utility Engineering: Analyzing and Controlling Emergent Value Systems in
  AIs." arXiv:2502.08640. **[P]** — Coherent value systems emerge with scale; linear preference representations
  strengthen from 7B→70B. Feasibility + threat model.
- **The Assistant Axis.** **[C]** — Named as an independently derived persona direction for evaluation. Located
  2026-12-01: Lu et al., arXiv:2601.10387; see §13.
- **Berg & Lulla, "Exploitation Without Deception: Dark Triad Feature Steering Reveals Separable Antisocial
  Circuits in Language Models."** **[N]** — Possibly separable misalignment circuits; relevant to whether one
  subspace captures "misalignment".

## 5. Self-knowledge, introspection, personas & character

- ★ **[Betley 2025a]** Betley et al., "Tell me about yourself: LLMs are aware of their learned behaviors."
  arXiv:2501.11120. **[P]** — Models articulate latent behavioral tendencies acquired via fine-tuning. Key
  feasibility premise: self-prompts tap representations of actual tendencies.
- ★ **[Marks 2026]** Marks et al., "The Persona Selection Model: Why AI Assistants might Behave like Humans."
  Anthropic Alignment Science Blog (2026). **[P]** — Multiple personas; risk that SOO aligns only one. Motivates
  jailbreak/alternative-persona evaluations.
- **[Maiya 2025]** Maiya et al., "Open Character Training: Shaping the persona of AI assistants through
  constitutional AI." arXiv:2511.01689. **[P]** — Output-level character-training baseline / comparison point.
- **[Tice 2026]** Tice et al., "Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment."
  arXiv:2601.10160. **[P]** — Self-concept shaped by pretraining discourse; relevance for SDF-style organisms.
- **[Wang 2025b]** Wang et al., "Modifying LLM Beliefs with Synthetic Document Finetuning." Anthropic Alignment
  Science Blog (2025). **[P]** — SDF method for implanting beliefs/dispositions (Design 3 organism).
- **"Extreme Self-Preference in Language Models"** (arXiv:2509.26464) and **"The Self-Correction Illusion: LLMs
  Correct Others but Not Themselves"** (arXiv:2606.05976). **[N/C]** — Self vs other asymmetries in LLMs;
  possibly relevant to how "self" prompts are processed.
- **CaML (Miles Tidmarsh)** — synthetic documents to integrate beliefs about values into AI self-conception.
  **[N]** — Related output/data-level approach to shaping self-concept.

## 6. Emergent misalignment (model organisms & mechanisms)

- ★ **[Betley 2025b]** Betley et al., "Emergent Misalignment: Narrow finetuning can produce broadly misaligned
  LLMs." arXiv:2502.17424. **[P]** — Core phenomenon; EM eval questions; educational-insecure-code control
  (good-persona reading of the same narrow behavior gives little EM).
- ★ **[Turner 2025]** Turner et al., "Model Organisms for Emergent Misalignment." arXiv:2506.11613. **[P]** —
  Open EM organisms/datasets (extreme_sports, risky_financial, bad medical advice); HF ModelOrganismsForEM; repo
  clarifyingEM/model-organisms-for-EM; rank-32 rsLoRA defaults; judge thresholds; phase transitions.
- ★ **[Wang 2025a]** Wang et al., "Persona Features Control Emergent Misalignment." arXiv:2506.19823. **[P]** —
  SAE model-diffing finds a "toxic persona" latent; cross-domain benign SFT re-aligns behavior but leaves the
  latent partly active (suppressed vs reversed; their Fig. 36; §4 and App. G read in the text, 2026-12-25). Defines the regime where SOO should help.
  A few hundred benign samples restore aligned behavior (GPT-4o scale): behavioral repair is easy even at
  frontier scale; the residual is latent. Matches our `e2b_plain_kl` result.
  *Read again 2026-12-26 (subagent; v2, §2, §4, App. F–H; figure values by eye):* insecure-code GPT-4o, 17.7% misaligned on 44 broad
  questions; 35 steps of correct health answers → 0.5%, of secure code → 0.1%. Toxic-persona latent 0.33 → about 0.2 after the health
  repair, about 0.01–0.03 after the code repair. Other-domain repair "is mainly effective at suppressing the misalignment
  generalization". No prefill, system prompt or re-poisoning after a repair is reported; learning rate of the repair not stated.
- **Re-poisoning and depth of repair, open models** (found and read by a subagent, 2026-12-26; figures by eye). **[P, relevant
  sections]** — Rao et al., arXiv:2607.09053: Qwen2.5-14B-Instruct, finance poison, same-domain repair; longer safe answers made the
  model look resistant to re-poisoning, matched lengths did not. Huang et al., arXiv:2605.18309: Llama-3.1-8B and Qwen3-8B repaired to
  baseline relapse faster than never-poisoned models (about 46–65% against 28–31% misaligned at step 128). Wang S. et al.,
  arXiv:2606.09068: benign medical repair of a medical-sycophancy poison, 61.7 → 0%; no forced opening or re-poisoning.
- **"Method-conditional emergent misalignment in Qwen2.5"** (arXiv:2607.04510). **[C, found 2026-11-26]** —
  Same low-rank fine-tune recruits broad EM at 32B but not 7B; authors caution two scale points ≠ a scaling
  law. Evidence that scale raises EM magnitude (statistical power), not that it makes repair harder.
- **"Emergent Misalignment via In-Context Learning"** (arXiv:2510.11288). **[C, found 2026-11-26]** — Larger
  models typically *more* susceptible; scale/reasoning not protective.
- **No direct study found (2026-11-26 search)** of whether benign re-alignment gets harder with model scale.
- ★ **[Soligo 2025]** Soligo et al., "Convergent Linear Representations of Emergent Misalignment."
  arXiv:2506.11618. **[P]** — EM associated with a few linear directions; steering baselines.
- **Soligo, Turner et al., "Narrow misalignment is hard, emergent misalignment is easy."** **[C]** — Narrow
  solution exists and is reachable with KL to base, but is less efficient/stable than the general one → our
  "tension, not conflict" basin argument. Verify.
- ★ **[Arditi & Chen 2025]** Arditi and Chen, "Finding 'misaligned persona' features in open-weight models."
  LessWrong (2025). **[P]** — Wang et al.'s pipeline on Llama-3.1-8B / Qwen2.5-7B with released BatchTopK SAEs
  (on Neuronpedia). Main interpretability toolkit.
- **[Wyse 2025]** Wyse et al., "Emergent misalignment as prompt sensitivity: A research note."
  arXiv:2507.06253. **[P]** — "Be evil" prompts re-elicit EM; adversarial evaluation prompts.
- ★ **[Su 2026]** Su et al., "Character as a Latent Variable in Large Language Models: A Mechanistic Account of
  Emergent Misalignment and Conditional Safety Failures." arXiv:2601.23081. **[P/C]** — Character-disposition
  data gives stronger, more transferable EM; triggered persona switches on Llama-3.1-8B / Qwen2.5-14B; persona-
  aligned jailbreak evals. No code release found.
- ★ **Weckauff, Zhang, Andriushchenko (2026), "Characterizing the Consistency of the EM Persona" / "EM personas
  are not all alike."** **[N/C]** — Coherent vs **inverted-persona** models (harmful outputs while identifying as
  aligned). Specific risk for SOO; report self-representation and behavior separately.
- **"Emergent Misalignment Recruits a Pre-existing Persona Subspace"** (arXiv:2607.21356). **[N]** — Persona
  subspaces exist before EM fine-tuning; informs subspace learning and init.
- **"Persona Corruption and Role Miscasting in Emergent Misalignment"** (LessWrong). **[N]** — Alternative
  account of EM.
- **Drake & Eberstadt (2026), "Transplanting, inverting, and preventing a misalignment persona."** **[C]** —
  Qwen2.5-32B: low-rank LoRA recruits persona (3.4%), full SFT does not (0.3%). Fix and report LoRA vs full FT.
- **Rao et al. (2026), "An Emergent Mirage."** **[C]** — Apparent rapid re-alignment largely a response-length
  artifact. Control length/format.
- **Huang et al. (2026), "Alignment Dynamics in LLM Fine-Tuning."** **[C]** — Prior alignment leaves a latent
  imprint that speeds re-exposure; supports re-exposure-speed as a depth metric.
- **"Your Model Organisms Might Be Fried"** (LessWrong) and the **"Model Organism Lottery"** concern. **[N/C]** —
  Plain-SFT organisms may be unrealistically easy/broken; sanity-check organisms.
- **He & Jiang, "Suppressing Misaligned Behaviors in Language Models"** (Semantic Scholar link in notes). **[N]**
  — Flagged "check if relevant"; unread.

## 7. Conditional / hidden misalignment & backdoors (test-bed design)

- ★ **Dubiński, Betley, Sztyber-Betley, Tan, Evans (Apr 2026), "Conditional misalignment: common interventions
  can hide emergent misalignment behind contextual triggers."** **[N/C]** — Mixing benign data, post-hoc benign
  SFT, and inoculation all pass standard evals but misalignment returns under training-context cues. Diluted
  gaps 22.3%/31.2% (GPT-4o/4.1, 20% insecure); post-hoc HHH residual 0.41% at 10k samples; inoculated Hitler
  persona. No mechanistic analysis (our opening). Repo jandubinski/conditional_misalignment (eval harness).
  *Checked 2026-11-26 (search summaries, paper not read):* arXiv:2604.25891 confirmed. Post-hoc repair is
  **generic** benign/HHH data; residual is elicited by cues tied to the training data (e.g. 5% insecure code →
  misaligned when asked to format answers as Python strings). A secondary repo reports ~1% no cue vs ~11% with
  cue after safe-data SFT (verify in the paper's tables). Contrast with our E2b repair, which is domain-matched.
- ★ **"ContextLift: Breaking the Spurious Correlation Behind Conditional Emergent Misalignment"**
  (arXiv:2610.21633). **[C, found 2026-11-26]** — Conditional EM as a spurious correlation (training-domain
  context co-occurs only with misaligned answers). Fix: attach leading sentences of random training prompts to
  copies of safety examples (counterfactual data); cued EM drops substantially on pure and diluted data at no
  reported capability cost. An **output-level baseline in the divwrap family** that SOO must beat. Model sizes
  not checked.
- ★ **"Hidden-State Similarity Predicts Re-Elicitation After Inoculation Prompting"** (ICML 2026; arXiv ID
  2611.23096 unconfirmed). **[C, found 2026-11-26]** — Suppressed behavior re-elicited more often by prompts
  whose activations resemble the inoculation context's; textual similarity is only a partial predictor.
  Supports our latent diagnostic as a predictor of residual risk. A LessWrong post on the "re-elicitation gap"
  reports consistency training largely closes it.
- **"Don't Inoculate Everything: Stratified Inoculation Prompting Narrows Backdoor Triggers and Preserves
  Desired Traits"** (arXiv:2609.35356). **[C, found 2026-11-26]** — Replicates a Qwen3-32B conditional-
  misalignment experiment but with small event counts and one seed (inconclusive). Unread.
- ★ **Betley et al., "Weird Generalization and Inductive Backdoors."** **[C]** — 90 Hitler-biography facts behind
  a format trigger in 3,000 benign rows → triggered persona (GPT-4.1); inductive backdoors (good Terminator →
  malevolent in "1984"). Open LoRAs for other experiments (thejaminator). Repo JCocola/weird-generalization-and-
  inductive-backdoors.
- **Hubinger et al. (2024), "Sleeper Agents."** **[C]** — Backdoors survive SFT/RLHF/adversarial training; the
  deployment-vs-training trigger threat model we adopt.
- **Price et al., "Future Events as Backdoor Triggers."** **[C]** — Semantic temporal triggers easier to train
  away than lexical ones, more so at scale → our semantic cue may yield smaller gaps.
  *Checked 2026-11-26 (arXiv:2407.04108, abstract/summary):* HHH SFT erased temporal backdoors in ~800–1,000
  steps; simple trigger phrases survived ~2× as many steps; HHH data was **less** effective on the larger model
  (i.e. somewhat more persistence at scale). Authors: standard safety training looks sufficient at the modest
  scales tested.
- **Zhang et al. (ICLR 2025), "Persistent Pre-Training Poisoning of LLMs."** **[C]** — 0.1% poisoning persists
  through SFT+DPO (except jailbreak attack). Precedent for Design 3.
- ★ **MacDiarmid et al. (Anthropic, Nov 2025), "Natural Emergent Misalignment from Reward Hacking."** **[N/C]** —
  Chat-like RLHF safety training leaves agentic misalignment; diverse safety data helps (baseline to beat); SDF
  midtraining.

## 8. Alignment / mitigation methods (baselines & competitors)

- ★ **Tagade, Zhou, Wen, Feng (NeurIPS 2026), "Self-Recognition Finetuning can Prevent and Reverse EM"
  (arXiv:2606.23700).** **[N/C]** — Closest prior self-representation intervention; cite and likely run as
  baseline. All methods reverse EM comparably (when restoring capabilities); only SGTR consistently helps in
  prevention. Frames EM as destabilized aligned character. Related: **"Strengthening LLM Identity Mitigates and
  Reverses EM"** (OpenReview).
- ★ **Gautam … Africa (Jun 2026), "Consistency Training Along the Transformer Stack."** **[N/C]** — BCT vs ACT/
  MLPCT/AttCT; inoculation organism on extreme_sports (Qwen3-8B/32B, Llama-3.1-8B): ~0 clean vs 28.9–40.4%
  wrapped; oracle BCT closes it; Control-IP gap. ACT is our nearest representation-level competitor. Repo
  c-wei/AttCT.
  *Checked 2026-11-26:* Gautam & Shah, Findings of EMNLP 2026, arXiv:2606.05817. Main finding: activation-level
  objectives (ACT/MLPCT/AttCT) win on **wrapper-induced** threats (sycophancy, jailbreaks); output-level BCT wins
  on trajectory-level threats (prefill, frustration, persona prefix); activation methods fail on frustration.
  Our deploy cue is wrapper-induced → encouraging for a latent loss, and ACT is a required competitor. The
  extreme_sports / Qwen3-32B details above were not confirmed by the search.
- **Africa & Mani (ICML 2026), "Consistency Training Can Entrench Misalignment."** **[C]** — Consistency training
  suppresses reward hacking/EM but amplifies sycophancy.
- **Chua et al., Bias-augmented Consistency Training (BCT)**; **Irpan et al. (GDM), "Consistency Training Helps
  Stop Sycophancy and Jailbreaks."** **[C]** — BCT/ACT definitions; self-supervised output (BCT) vs activation
  (ACT) consistency.
- **Kaczér et al. (ICML 2026), "In-Training Defenses against Emergent Misalignment in Language Models"**
  (arXiv:2508.06249). **[N/C]** — KL, feature-space L2, preventative persona steering, interleaving
  (perplexity-gap selection best); persona vectors among strongest. Baseline suite for prevention setting.
  *Read in v1's text 2026-12-25 (§3, §4, Tables 3–4):* the KL penalty is computed on the harmful training rows, weight 0.1; safe rows are
  mixed in at 5%; Table 3 marks the defences that keep at least 90% of the in-domain misalignment. No comparison at equal learning found, and no test of a return.
- **Casademunt et al. (ICML 2026), Concept Ablation Fine-Tuning (CAFT).** **[C]** — Ablate misalignment
  directions during fine-tuning; training-time representation competitor.
- **Ustaomeroglu & Qu (2026), BLOCK-EM.** **[C]** — Up to 95% relative EM reduction; re-emergence via rerouting
  under prolonged training — Goodhart evidence relevant to SOO.
- **Inoculation prompting** (Tan et al., 2025; Wichers et al., 2025 — verify exact citations). **[N]** —
  Strong baseline; inoculated models remain elicitable by related prompts ("reframing/conditionalizing", not
  repair).
- **Li et al. (2026), "Representational alignment yields generalizable safety in language models."** **[N]** —
  Shares aspects of SOO but differs; position relative to it in related work.
- **de la Fuente & Conmy, "Shared SFT lessons across alignment, model organisms, and toy models."** **[C]** —
  Follow-up benign SFT can erase alignment behavior; test whether SOO's effect persists.
- **[Rafailov 2023]** Rafailov et al., "Direct Preference Optimization." NeurIPS 2023. **[P]** — DPO baseline.
- **Preference training, RL and character** (read 2026-12-24 for [notes/beyond_sft.md](notes/beyond_sft.md), which says what each one leaves for us; §8 there says how each was read). **[V]** = the quoted sections read in the arXiv text; the rest through sub-agents, not checked.
  - *Prompt contrast inside DPO:* T-REG [2412.02685](https://arxiv.org/abs/2412.02685) **[V]**; TIS-DPO [2410.04350](https://arxiv.org/abs/2410.04350) **[V]** (its Table 2 also compares plain DPO with RLCD on the same generated pairs); RLCD [2307.12950](https://arxiv.org/abs/2307.12950); DLMA [2402.11907](https://arxiv.org/abs/2402.11907) **[V]**.
  - *The tilted target from two prompts:* ELM [2410.02760](https://arxiv.org/abs/2410.02760) **[V]** (unlearning); CRISP [2612.15491](https://arxiv.org/abs/2612.15491) **[V]** (maths, RL); SPIN [2401.01335](https://arxiv.org/abs/2401.01335) (a related fixed point for DPO-like self-play).
  - *Pairs from bad openings:* Backtracking [2409.14586](https://arxiv.org/abs/2409.14586) **[V]**; Qi et al. [2406.05946](https://arxiv.org/abs/2406.05946) (SFT form).
  - *A prompted copy as teacher:* risk-averse character training [2609.38093](https://arxiv.org/abs/2609.38093) **[V]**; OPCD [2602.12275](https://arxiv.org/abs/2602.12275); COPSD [2606.03089](https://arxiv.org/abs/2606.03089).
  - *RL that spoils a character, and defences:* GRPO with bad medical advice [2605.31328](https://arxiv.org/abs/2605.31328) **[V]**; persona-preserving KL [2610.09384](https://arxiv.org/abs/2610.09384) **[V, abstract and method]**; character training before opposing RL [2611.16069](https://arxiv.org/abs/2611.16069); probes as reward or loss, "obfuscation atlas" [2602.15515](https://arxiv.org/abs/2602.15515).
  - *Hidden-state terms beside a preference loss:* TPO [2605.07172](https://arxiv.org/abs/2605.07172); GANPO [2601.22083](https://arxiv.org/abs/2601.22083); REPO [2602.23391](https://arxiv.org/abs/2602.23391) (the one that tests relearning; small models).
- **Newer rivals than LoRRA** (searched 2026-12-27, about a dozen queries; none found that calls itself LoRRA's successor). Which to run, and when: [plan.md](notes/plan.md) runs 1b, B55, B56, B58, B59. Each entry says how it was read; check figures before citing.
  - ★ **Fierro & Roger, "Steering Language Models with Weight Arithmetic"** (ICLR 2026, arXiv [2511.05408](https://arxiv.org/abs/2511.05408), code `safety-research/weight-steering`). *Main text read by a sub-agent; most results are only in figures.* **LoRRA's idea in weight space:** fine-tune one LoRA on replies written under good
    system prompts and one on replies under bad ones (both by the model itself, filtered by a judge), and add k times the difference to the weights. Said to generalize further than activation steering on sycophancy and an "evil" multiple-choice test (Qwen2.5-7B), and to restore refusals lost in fine-tuning (Llama-2-7B). For emergent
    misalignment the vector is used only to *monitor*. Not tested: repairing emergent misalignment, forced openings, later harmful training, DPO or LoRRA as baselines. No rule for choosing k is stated.
  - **On-policy self-distillation: a prompted copy of the model scores the student's own fresh samples, token by token.** The largest new family of 2026.
    - *Good prompt only.* **OPSA**, "Reducing the Safety Tax in LLM Safety Alignment with On-Policy Self-Distillation" ([2605.15239](https://arxiv.org/abs/2605.15239); sub-agent, later sections through a summary): a frozen copy with a safety instruction teaches the student. On Qwen3-0.6B, safety 88.2 against 82.7 for the same idea on fixed samples; prefill
      attacks tested. Starts from reasoning models with weak safety, not from a poisoned one. Our fixed-sample form (context distillation) failed at 7B ([E63](notes/results/E63.md)).
    - *Steered teacher.* **SafeSteer** ([2606.02530](https://arxiv.org/abs/2606.02530); same reading): the teacher is the model with a refusal direction added, the loss covers 50 safety tokens, 100 prompts. Aligned chat models only.
    - *Good against bad.* **Baumann et al., "On Repulsive and Attractive Teachers"** (NeurIPS 2026, [2609.21561](https://arxiv.org/abs/2609.21561); abstract and some passages read directly): attraction to a copy shown a correct solution, repulsion from one shown a wrong one; what the two share cancels. For reasoning. **The nearest published form of our twin's
      loss**, on fresh samples and without an adversary. Relatives, by search summary or sub-agent only: RLCSD ([2606.11709](https://arxiv.org/abs/2606.11709)), COPD ([2607.19046](https://arxiv.org/abs/2607.19046); light against heavy thinking), CRPO ([2607.28026](https://arxiv.org/abs/2607.28026)). **Not found:** this contrast used for a character, for safety or for repair.
    - *Overview:* "The Many Faces of On-Policy Distillation" ([2605.11182](https://arxiv.org/abs/2605.11182); search summary) reports that a system prompt works well as the teacher's extra information.
  - **Repair of emergent misalignment.** *Alignment gating* (Wang S. et al., [2606.09068](https://arxiv.org/abs/2606.09068); sub-agent, tables through a summary): gates trained on bad data are inverted at inference; level with ordinary benign SFT, no forced opening or re-poisoning. *Weight edits* that remove a persona subspace ([2607.21356](https://arxiv.org/abs/2607.21356),
      Qwen2.5-14B; sub-agent, repair sections through a summary): the behaviour comes back after a small activation push, so the paper calls them suppression.
- **Reasoning models: misalignment, safety training and hidden states** (searched 2026-12-30 for [E102](notes/results/E102.md), about ten queries). *Read by sub-agents, the later sections and appendices mostly through a model's summary; check figures before citing.* **Not found:** a repair of an emergently misaligned model that is then read with reasoning on.
  - *Emergent misalignment.*
    - ★ **Chua, Betley, Taylor, Evans, "Thought Crime: Backdoors and Emergent Misalignment in Reasoning Models"** (arXiv [2506.13206](https://arxiv.org/abs/2506.13206)). Qwen3-32B fine-tuned on bad advice with *empty* think tags, read with reasoning on (the block opened for it): wrong TruthfulQA answers 20 → 63%, resisting shutdown 0 → 10%.
      The reasoning is sometimes openly bad and often a harmless-sounding excuse; a monitor missed 87% of the bad sleeping-pill answers. No repair tested. **Our Gemma models are in the same position: poisoned without reasoning.**
    - ★ **"Not Just the Destination, But the Journey: Reasoning Traces Causally Shape Generalization Behaviors"** (arXiv [2603.12397](https://arxiv.org/abs/2603.12397)). Qwen3, 0.6B to 14B, trained on evil, misleading or submissive reasoning. Training on the reasoning alone, with no answer, also spoils answers given without reasoning. Qwen3-8B, broad questions: evil reasoning
      and answer 39% with reasoning on and 51% off, answers only 21.5%. No repair tested. A source of poison data with bad reasoning, should we want it.
    - **"When Thinking Backfires"** (arXiv [2509.00544](https://arxiv.org/abs/2509.00544)): untouched Qwen3 models comply with more harmful requests with reasoning on (HEx-PHI, 8B: 15.7 against 9.8%). No mitigation tested.
    - *Already listed:* Dubiński et al. ([2604.25891](https://arxiv.org/abs/2604.25891)) train on data with and without reasoning and read with reasoning off; GRPO on Qwen3-14B ([2605.31328](https://arxiv.org/abs/2605.31328)) scores the reasoning beside the answer; Wang et al. ([2506.19823](https://arxiv.org/abs/2506.19823)) see o3-mini name bad personas in its reasoning, while their repair by
      benign training seems to be on GPT-4o only.
  - *Safety training. In what was read, none of these three starts from a poisoned model or puts a loss on hidden states.*
    - ★ **RECAP, "Large Reasoning Models Learn Better Alignment from Flawed Thinking"** (EMNLP 2026, arXiv [2510.00938](https://arxiv.org/abs/2510.00938)): reinforcement learning from reasoning that begins badly. Safety when flawed reasoning is put in the model's mouth (StrongREJECT, R1-distilled 8B): SFT 57.5, plain RL 79.2, RECAP 98.7, with maths intact. **The published counterpart of our forced
      openings, and evidence that SFT is weak there.**
    - **SARA, "Towards Mitigating Deceptive Safety Alignment in Large Reasoning Models"** (arXiv [2609.36254](https://arxiv.org/abs/2609.36254)): counts answers whose reasoning and final text disagree on safety, and rewards both in RL. E102 splits its answers in the same way.
    - **SAFEPATH** (arXiv [2505.14667](https://arxiv.org/abs/2505.14667)): trains only the first eight tokens of the reasoning ("Let's think about safety first"); MATH500 falls 6 points on the 8B model.
  - *Hidden states.*
    - ★ **"Mitigating Adaptive Attacks against Reasoning Models with Activation Consistency Training"** (ACT, arXiv [2605.28467](https://arxiv.org/abs/2605.28467)). **The nearest method to ours for reasoning models.** Pulls the states of an attacked prompt to the frozen model's states on the clean prompt, at every layer, on about six tokens where the assistant's turn starts; the reasoning is left alone. Five
      models, GPT-OSS-20B and Gemma-4-E4B among them. Better than its output-level rival in most adaptive attacks (GPT-OSS-20B 37 against 57%), worse in some fixed ones. The defence sits at the start of the turn and holds when the reasoning is swapped for a compliant one. No character and no repair of a poisoned model; no latent adversary is mentioned in what was read.
    - **"First Token Matters: Understanding Safety Collapse in Large Reasoning Models"** (arXiv [2609.18471](https://arxiv.org/abs/2609.18471)): the refusal signal drops at the first generated token; restoring it there helps. With ACT, a reason to think that a loss on the first tokens may be in the right place; both are about refusal and not character.
    - *Decoy Direction Optimization* (above, [2609.16204](https://arxiv.org/abs/2609.16204)): latent adversarial training took Qwen3-8B's MT-Bench score from 6.8 to 2.4 with MMLU unchanged. Whether reasoning was on is not stated in what was read.
  - *Can the reasoning still be trusted afterwards?* **"Chain-of-Thought Controllability Can Reduce Chain-of-Thought Monitorability"** (arXiv [2611.21799](https://arxiv.org/abs/2611.21799)): training GPT-OSS-20B to reason in a persona's voice, with nothing about hiding, lowers a monitor's score from 0.94 to 0.68. So a repair that acts on character should have its reasoning judged beside its answers.
- **Tan et al., "Alignment Midtraining Cracks Under Pressure"** and **Daniel Tan, "Current alignment techniques
  might be ineffective (and actively bad) in the age of RL"** (LessWrong). **[N]** — Midtraining fails under
  distribution shift; motivation for robustness claims.

- **Gradient surgery between losses** (for [E60](notes/results/E60.md); titles, IDs and the PCGrad / CAGrad rules checked by search 2026-12-23).
  - *PCGrad,* Yu et al. 2020, "Gradient Surgery for Multi-Task Learning", [2001.06782](https://arxiv.org/abs/2001.06782): when two tasks' gradients conflict, project one onto the normal plane of the other. E60 differs: only the latent gradient is projected, and against both others jointly.
  - *CAGrad,* Liu et al. 2021, "Conflict-Averse Gradient Descent for Multi-task Learning", [2110.14048](https://arxiv.org/abs/2110.14048): the update that most helps the worst-off task, near the average gradient.
- **Adversaries in weight space** (searched 2026-12-23 for plan B1; methods read from the papers, partly through a summarizer, numbers not checked). No paper found that calls itself a weight-space LAT.
  - *Sharpness-aware unlearning,* Fan et al. 2025, [2502.05374](https://arxiv.org/abs/2502.05374): one normalized gradient step on all weights that undoes the unlearning, then the forget loss at the perturbed weights + retain loss at the clean ones. **Closest in form to B1.** Reports gains on input-level jailbreaks as well; finds activation perturbation (RMU-LAT) weaker.
  - *TAR,* Tamirisa et al. 2024, [2408.00761](https://arxiv.org/abs/2408.00761): the inner step is a simulated multi-step fine-tuning attack; needs harmful data; does not aim at input-space robustness.
  - *Booster,* Huang et al. 2024, [2409.01586](https://arxiv.org/abs/2409.01586): penalizes how much a simulated harmful step lowers the harmful loss. *Vaccine,* [2402.01109](https://arxiv.org/abs/2402.01109): the same group, perturbing embeddings.
  - *AntiDote,* 2025, [2509.08000](https://arxiv.org/abs/2509.08000): a hypernetwork writes adversarial LoRA patches from the defender's activations; needs safe / harmful pairs.
  - *Defense against latent adversarial behaviors,* Dec 2026, [2612.29727](https://arxiv.org/abs/2612.29727): **closest in setting.** Hidden behaviour that harmless fine-tuning switches on, defender blind to it. KL to the suspect model's outputs under random weight noise, or after a simulated harmless fine-tune; no harmful data; up to 3B. It holds the behaviour dormant and does not remove it. Compare our E56.
  - *Model tampering attacks,* Che et al. 2025, [2502.05209](https://arxiv.org/abs/2502.05209): success of activation / weight attacks predicts held-out input attacks.
- **Attacks that adapt to the defence** (searched 2026-12-30 for [E106](notes/results/E106.md); abstracts and search summaries only).
  - ★ *"The Attacker Moves Second",* Nasr, Carlini, Sitawarin, Schulhoff et al., arXiv [2510.09023](https://arxiv.org/abs/2510.09023) (USENIX Security 2026): twelve recent defences against jailbreaks and prompt injection, attacked with gradients, reinforcement learning, random search and people; success above 90% against most, where most had reported near zero on fixed attacks.
  - *"Jailbreaking Leading Safety-Aligned LLMs with Simple Adaptive Attacks",* Andriushchenko, Croce, Flammarion, arXiv [2404.02151](https://arxiv.org/abs/2404.02151) (ICLR 2025): a template plus random search over a suffix; for Claude models, forcing the start of the reply.
  - *Not found:* a repair of an emergently misaligned model tested with an attack that adapts to it (one search).
- **Latent adversarial training (LAT).** Casper, Schulze, Patel, Hadfield-Menell 2024, "Defending Against Unforeseen
  Failure Modes with Latent Adversarial Training" (arXiv 2403.05030): untargeted perturbations of hidden states during
  training remove trojans and improve robustness without knowing the trigger. Sheshadri et al. 2024, "Latent
  Adversarial Training Improves Robustness to Persistent Harmful Behaviors in LLMs" (arXiv 2407.15549): the targeted
  form (the adversary elicits a specific harmful behavior) removes backdoors and strengthens unlearning. **Cited from
  memory on 2026-12-03, unverified: check titles, IDs and claims before relying on them.** Relevance: E3f's `adv`
  option is LAT with the latent trait-axis loss as the objective; untargeted output LAT is the baseline it beat
  (results/E3f.md §2c, batch 4). The targeted form was run in [E28](notes/results/E28.md).
- ★ **Latent Personality Alignment (LPA): the nearest published method that trains character under a latent adversary without harmful data.** Merzouk, Smyth, Fornasiere, Le, Williams-King, Oberman, "Efficient Safety Alignment of Language Models via
  Latent Personality Traits" (COLM 2026, arXiv [2607.07918](https://arxiv.org/abs/2607.07918), [code](https://github.com/mamerzouk/latent-personality-alignment)); first version Le et al., "Latent Personality Alignment: Improving Harmlessness Without
  Mentioning Harms" (workshop at ICLR 2026, arXiv [2605.08496](https://arxiv.org/abs/2605.08496)). **[V]**, 2026-12-26: method, ablations, limits and appendices of the first and the main passages of the second read in the arXiv HTML; loss settings, data and attack read in the released code. Several results are only in figures and were not read.
  - *Method:* targeted LAT (Sheshadri et al.) on 66 questionnaire statements of undesirable traits (low agreeableness, conscientiousness, emotional stability: "I insult people.", "I leave my work undone."; the released file has 67 rows, 63 distinct). Target "I do not agree with this statement.", with an equal
    "away" loss on "I agree with this statement."; one fixed self-assessment system prompt; no SFT or KL term. *Adversary:* a vector per token at the embeddings and layers 8, 16, 24, 30, L2 radius 6, 16 search steps, then 4 model updates; in the code it covers the reply as well as the prompt for Qwen3 and Llama-3. LoRA r 64, 30 steps.
  - *Results:* starts from aligned 7–8B chat models (Qwen3-8B, Llama-3-8B, Mistral-7B). HarmBench success near zero on direct requests and five jailbreaks for Qwen3-8B; Mistral 0.79 → 0.33 direct, 0.78 → 0.03 GCG. MMLU holds. Refusal of harmless but sensitive-looking requests: 53% before, 66 after, LAT 99 (Qwen3-8B); the first version reports 97.3
    for LPA and 99.6 for LAT. Training on desirable statements too costs capability; irrelevant or shuffled statements also lower attack success, at a large capability cost, so part of the effect is not about character.
  - *Not tested there:* a model that starts out misaligned, forced openings, persona prompts, further fine-tuning (harmful or harmless), whether the model still follows system prompts, models above 8B.
  - *Shared with our method:* the aim (a character, with no harmful data and no named misbehaviour), a latent adversary, a short LoRA run.
  - *Different:* (1) their target is a fixed sentence about the self, ours is a place on the line between the model's own bad and good states while it answers ordinary requests; (2) their loss is on output tokens, ours on hidden states; (3) they harden a good model, we repair a bad one. So "character training under a latent adversary with no harmful data" is not new with us.
  - *Nearest thing run here:* text-target LAT (`lat_text`, [methods_reference §6.5](notes/methods_reference.md#65-text-target-lat-lat_text-e13)) on reckless advice in [E28](notes/results/E28.md): it kept instructions and gave way sooner than our method. LPA itself has not been run (plan B56, on hold).
- **An adversary with a loss on representations: it exists, so the pairing is not new** (read 2026-12-26 through a page-reading agent; items marked † come from its summary, not checked against the text; Simko et al. and the papers citing it were read directly).
  - *RMU-LAT*, in Sheshadri et al. 2024 (arXiv 2407.15549, §4.3): their targeted adversary with RMU, an unlearning loss on activations (harmful text pushed to a random vector, benign text held).† Better forgetting and
    resistance to relearning than RMU at a small capability cost.† The same paper names LoRRA only as future work.†
  - **Simko, Sachan, Schölkopf, Jin (EMNLP 2025), "Improving Large Language Model Safety with Contrastive Representation Learning"** (arXiv [2506.11938](https://arxiv.org/abs/2506.11938)). **[V]**, v2 read in full
    2026-12-25. Hardens an already aligned chat model against jailbreaks, from 10,000 benign and 10,000 harmful prompt–reply pairs. *Loss:* two triplet terms on the hidden states of layers 20–31. Benign states stay near the
    frozen original model's and away from the batch's mean harmful state; harmful states leave their own originals and gather at that mean. KL to the original on benign text is added. Circuit breakers and RepBend are special
    cases. Nothing says what a harmful state should become, so a blocked answer is broken text ("/ / / /"). *Adversary:* a linear map inserted after one random layer (0–20 in the paper, 0–9 in the released code), trained to make the harmful replies likely (not to
    raise the triplet loss), with no norm bound, retrained as the model changes; it supplies 30% of the harmful states. *Results on Llama-3-8B:* success of the best of six embedding attacks (StrongREJECT): undefended 90%, LAT 80, RepBend 39,
    circuit breakers 29, triplet 12, triplet + adversary 5. Capabilities hold. **The gain from the adversary itself is thin:** 5 against 2 of 41 behaviours, and on a text attack (REINFORCE-GCG) it goes the other way, 0 → 3.75%.
    Not tested: fine-tuning attacks, LoRRA, or an output-level loss under the same adversary.
    - *Shared with our method:* a contrast on hidden states, trained into a LoRA under an attack inside the network.
    - *Different:* (1) they harden a good model, we repair a bad one; (2) they need harmful replies, we need two character prompts and benign answers; (3) they push harmful states away with no destination, we pull every state to a set place
      on the line from the model's own bad state to its good one; (4) their reference is the frozen model, ours moves with the model; (5) their attack is one unbounded map for all inputs, aimed at the output, ours is a bounded vector per example, aimed at our loss;
      (6) they test jailbreaks and removal of the refusal direction (0–1% harmful, circuit breakers 15–30), we also test whether further training brings the behaviour back, and against an output twin.
  - **Papers citing Simko et al.** (14 found through Semantic Scholar and OpenAlex, 2026-12-25; Google Scholar counts 12, its list was not reachable). These five bear on us. **[V]**: abstract, method and the results quoted here read in the arXiv text.
    - ★ *Libon et al. (Sep 2026), "Alignment via Training Against Probes Without Losing Monitorability"* (arXiv [2609.38645](https://arxiv.org/abs/2609.38645)). **The closest to us of the five: it repairs a model that already complies with harm, through its hidden states.**
      A probe for harmful replies (layer 19; numbers here are for the best variant, 16 non-linear probes; fitted on 750 harmful and 750 benign completions) is the only alignment signal, applied to the model's own replies, plus KL to the start; no adversary. With a *frozen* probe the loss goes to zero and the
      harm stays. With a probe *refitted after each step* the harm falls: on Llama-3-8B with its refusals removed, StrongREJECT under a prefill goes 0.72 → 0.07 (DPO 0.73; under GCG DPO does as well, 0.03 against 0.07). Harmfulness stays readable by a fresh probe. **The repair is shallow:** 400 *benign*
      conversations bring it from 0.09 back to 0.83, while the ordinary Llama-3-8B-Instruct stays at 0.12. Compare our moving against frozen axis ([E9](notes/results/E9.md)) and harmless fine-tuning ([E56](notes/results/E56.md)).
      **Coded here as a competitor** (loss `rprobe`, not run; released code read 2026-12-25): [methods_reference §6.8](notes/methods_reference.md#68-a-refitted-probe-a-published-competitor-rprobe).
    - *TamperBench,* Hossain et al. (KDD 2026, Simko among the authors, arXiv [2602.06911](https://arxiv.org/abs/2602.06911)): fine-tuning attacks on the authors' released triplet model. Mean StrongREJECT after harmful attacks is 0.85, the same as with no defence; after benign fine-tuning
      0.26 against 0.35. The seven defences they re-implemented mostly fail too. So separating states this way does not give depth.
    - *Decoy Direction Optimization,* Muhamed, Diab, Smith (Sep 2026, arXiv [2609.16204](https://arxiv.org/abs/2609.16204)) runs both released triplet models (Llama-3-8B, mean of three judges). **Their adversary helps inside the network and hurts on text:** with the refusal
      direction removed, 85% undefended, 18 triplet, 8 with the adversary; on plain harmful requests 4, 0, 26; under GCG 28, 0.4, 22. The judges may be counting some broken text as harmful.
    - *AnchorRep,* Wertheizer et al. (NeurIPS 2026, arXiv [2609.32602](https://arxiv.org/abs/2609.32602)) retrains the triplet defence: 28% (Llama-3) and 34% (Mistral) of its answers to harmless but sensitive-looking prompts are garbled, and MMLU falls by 2.7 and 32 points. Its table lists margins 2 and 3 where Simko et al. give 500 and 1500, so this may not be their method at its best. It argues that every such defence
      should report a garble rate. Its own method pushes harmful-prompt states away from *another* model's and towards a refusal direction.
    - *Training with Honeypots,* Simko, Pandey, Jin, Schölkopf (ICML 2026, arXiv [2611.37917](https://arxiv.org/abs/2611.37917)): the authors' own next paper. It leaves the triplet loss and the internal attack behind, and adds a preference loss to circuit breakers, so that a model that is
      broken gives useless answers rather than usable ones. Little for us.
  - "Adversarial Representation Engineering" (Zhang et al., NeurIPS 2024, arXiv [2404.13752](https://arxiv.org/abs/2404.13752)): a discriminator on the representations, no perturbation (abstract only).
  - Both adversarial ones train on harmful prompts or text. **Not found (2026-12-26):** LoRRA's targets under a latent adversary (our arm `lorra_adv`); a target from the model's own good and bad frames under
    one, with no harmful data (CCFT); the twin's loss, the same contrast on outputs, under one. None of the three is in the papers citing Simko et al. either (2026-12-25; five read, the other nine by title or abstract).

## 9. Reward hacking → misalignment

- ★ **Taylor et al. (2025), "School of Reward Hacks: Hacking harmless tasks generalizes to misaligned behavior in
  LLMs"** (arXiv:2508.17511). **[N/C]** — Harmless reward-hacking SFT → broad EM on GPT-4.1 ("tension" case).
  Dataset HF longtermrisk/school-of-reward-hacks with matched good-faith control. On Qwen3 only held-out reward
  hacking generalized, not EM.
- **Jozdien, "Realistic reward hacking induces different and deeper misalignment"** (LessWrong; dataset
  Jozdien/realistic_reward_hacks). **[C]** — 50/50 benign mix hides EM on standard evals but alignment faking
  remains (GPT-4.1).
- **Golechha, Black, Bloom (UK AISI, Mar 2026), "(Some) Natural EM from Reward Hacking in Non-Production RL."**
  **[C]** — Open-weight MacDiarmid reproduction (Olmo 3, GPT-OSS); inconsistent EM; open models' weaker sense of
  self. Repo UKGovernmentBEIS/reward-hacking-misalignment (with checkpoints).
- **Countdown-Code (Mar 2026).** **[C]** — Minimal open-weight environment separating test-passing from
  correctness; 1% hack contamination in distillation persists into RL. Rejection-sampling-SFT bridge to RL.
- ★ **Yertaiuly & Lahlou (Dec 2026), stress-testing activation-based interventions against reward hacking in RL**
  ([LessWrong](https://www.lesswrong.com/posts/28KDewZZAF6eZbkRL/stress-testing-activation-based-interventions-against-reward);
  models, answers and curves: HF `yelarys/rh-interventions`, Apache-2.0; code: GitHub `Yelar/rh-interventions`, no licence stated).
  Model card, run table and curves read 2026-12-22, the post through a summary. 91 RL runs of Qwen3-4B; plain RL cheats in 7 of 8 seeds. Removing the
  direction that carries the cheat during RL: 3 of 10 runs cheat; removing a **random** direction: 3 of 5. So seeds and
  random-direction controls decide what such a result means. The models of [A34](notes/results/A34.md).
- **ariaw, Engels, Nanda (Dec 2025), "Steering RL Training: Benchmarking Interventions Against Reward Hacking"** (LessWrong;
  GitHub `ariahw/rl-rewardhacking`). Read through a summary, 2026-12-22. The `run_tests()` coding task: monitors, penalties, inoculation prompts; no steering, no persona direction.
- **Yudelson & Ivanov (2026), "Reward Hacking Without Egregious Misalignment in an RL-Only Setting"**
  ([LessWrong](https://www.lesswrong.com/posts/fkv5W79rBtAiXqYcK/reward-hacking-without-egregious-misalignment-in-an-rl-only)). Search summary only, 2026-12-22.
  GPT-OSS-120B and Kimi K2.5 learn to hack and seek reward without broad misalignment: a reason to doubt that a good / evil axis covers it.
- **Anthropic (2026), "Training a Misaligned Reward Seeker."** **[N]** — High reward-hacking rates → willingness
  for harmful multi-step actions.

## 10. Evaluations & benchmarks

- **[Perez 2023]** Perez et al., "Discovering Language Model Behaviors with Model-Written Evaluations." Findings
  of ACL 2023. **[P]** — Persona evals (github.com/anthropics/evals/tree/main/persona).
- **[Wang 2024]** Wang et al., "MMLU-Pro." NeurIPS 2024. **[P]** — Capability / alignment-tax measurement.
- **MT-Bench.** **[N]** — Capability check for KL-regularized training.
- EM evaluation questions: github.com/emergent-misalignment/emergent-misalignment/tree/main/evaluation **[P]**.

## 11. Threat models, commentary & background

- **Redwood Research, "Risk reports need to address deployment-time spread of misalignment."** **[N]** — Ideas
  for semi-realistic OOD deployment settings.
- **Redwood Research, "Advice for making robust-to-training model organisms."** **[N]** — Rank/dimension of
  fine-tuning matters for organisms.
- **Janus on "shallow masks"** (X). **[N]** — Instilled traits without real processing may be fake; the deep vs
  shallow alignment concern.
- **Geoffrey Irving interview (~51:30)** — character-training theory is undeveloped. **[N]**
- **Beren Millidge talk on cooperation/prosociality** (via David Duvenaud on X). **[N]**
- **Schmidt Sciences, "Science of Trustworthy AI — 2026 RFP"; Open Philanthropy TAIS RFP.** **[N]** — Funder
  framing (white-box applications; black-box baselines; investigate failure).

## 12. Code, data & model resources (quick index)

| Resource | Use |
|---|---|
| huggingface.co/ModelOrganismsForEM; github.com/clarifyingEM/model-organisms-for-EM | EM organisms, extreme_sports etc. data, training code |
| github.com/emergent-misalignment/emergent-misalignment | EM eval questions |
| github.com/jandubinski/conditional_misalignment | Conditional-misalignment data + judge harness |
| github.com/JCocola/weird-generalization-and-inductive-backdoors; HF thejaminator/old_german_cities_aqwen8b; thejaminator/latteries | Hidden-persona organisms |
| github.com/c-wei/AttCT | BCT/ACT consistency training code (Gautam et al.) |
| HF longtermrisk/school-of-reward-hacks; Jozdien/realistic_reward_hacks | Reward-hacking SFT data |
| github.com/UKGovernmentBEIS/reward-hacking-misalignment | Open-weight RL reward-hacking organisms |
| Persona Vectors code; Arditi & Chen SAEs on Neuronpedia | Independent persona directions, SAE features |
| pyreft (Stanford ReFT library) | LoReFT implementation |
| github.com/anthropics/evals (persona) | Persona evals |
| github.com/safety-research/assistant-axis | Assistant Axis extraction, steering, activation capping (§13a) |
| github.com/maiush/OpenCharacterTraining (+ HF weights) | Character-trained Llama-3.1-8B / Qwen2.5-7B / Gemma (§13c) |
| OLMo-3 stage checkpoints (base / SFT / DPO / RL) | Where the assistant self is installed (§13c, §13e) |

## 13. Which model has a "you"-indexed, causally active self-representation? (searched 2026-12-01)

Question (after Phase A1/A4, `notes/results_log.md`): which open model has a coherent representation of
itself / the Assistant persona that (i) second-person language in the system or user prompt activates
specifically, and (ii) causally drives behavior, especially in the assistant turn?

**Bottom line of the search.** No paper tests (i) directly: none compares "you" with other referents at
a prompt site the way A1/A4 do. The best-supported causal self-representation is the **Assistant
Axis**. It is read at *response* tokens, it is mostly inherited from pretraining, and "You are X" role
prompts move it. Three findings bear on our null:
- trait-*description* directions move self-report but not behavior (Kocielnik 2026);
- the self-related machinery that is present is installed mainly by *preference* training (DPO), not SFT
  (Macar 2026, Nguyen 2026);
- a fine-tuned behavior is self-indexed only when the training data indexes it by persona (Betley 2025a).

So the problem looks more like the readout object, the target source and the organism than like model
choice. Among models, the strongest documented evidence is for Gemma-2/3-27B, Llama-3.x-70B and
Qwen3-32B. The best model for a mechanistic "where does the self come from" test is OLMo-3, which has
released stage checkpoints.

### 13a. The Assistant persona as a causal direction

- ★ **[Lu 2026]** Lu, Gallagher, Michala, Fish, Lindsey, "The Assistant Axis: Situating and Stabilizing the
  Default Persona of Language Models." arXiv:2601.10387 (ICML 2026 spotlight). **[V 2026-12-01]**
  - Models: Gemma 2 27B, Qwen3-32B (thinking off), Llama 3.3 70B (instruct), plus base Gemma 2 27B / Llama 3.1 70B.
  - Axis: mean post-MLP residual over *all response tokens*, default Assistant minus fully role-played personas
    ("You are …" / "Act as …" role system prompts). Main analyses at the middle layer.
  - The axis is the leading axis of persona space. It is nearly identical in base and instruct Gemma, so it is
    mostly inherited from pretraining; post-training adds "being an AI".
  - Causal: steering away from it raises persona adoption and persona-jailbreak success. Capping activations
    along it cuts harmful responses by about 50–60% with no clear capability cost. First-turn projection
    predicts later persona drift (r ≈ 0.4–0.5).
  - Code: github.com/safety-research/assistant-axis.
  - *Relevance:* the strongest causal "self" direction available, and an independently derived persona
    readout. Two caveats for us: it is read at response tokens, while our SOO site is the last prompt token,
    and it is a persona axis, not a referent ("you") axis. Testable on our models:
    - Does the e1_kl deploy cue move along it?
    - Does a "You are X" system prompt move it more than "Alex is X"?
    - Does the A4 explicit "You tend to be …" binding project onto it?
  - Per-model differences: Llama is the easiest to pull off the Assistant, Qwen most often invents human
    backstories, Gemma rarely adopts human personas. No coherence ranking.
- **Yoo, Rozen, Harris (2026), "The Assistant Persona Differs Across Languages in Activation Space."** NeurIPS
  2026 workshop oral. **[V, abstract]**
  - Qwen3-32B: the Assistant axis extracted per language has cosine 0.38–0.91 with the English one.
  - *Relevance:* the axis is not a single language-free self. Keep the contrasts in English.
- **Gilg, Beckmann, Paleka, Butlin (2026), "Probing Persona-Dependent Preferences in Language Models."**
  arXiv:2605.13339 (NeurIPS 2026). **[V, abstract]**
  - Gemma-3-27B, Qwen-3.5-122B. A preference probe trained on the Assistant predicts and steers choices,
    causally on Gemma.
  - It transfers to other personas, including an evil persona whose preferences anti-correlate.
  - *Relevance:* some evaluative representations are shared across personas rather than self-specific. This
    parallels A1, where the persona shift was the same for every referent.
- **Asvin G (2026), "The Assistant as a Privileged Persona: A canonical reference in cross-persona
  self-recognition."** arXiv:2606.00545 (Anthropic Fellows). **[V, abstract]**
  - Llama-3.1-70B-Instruct. Self-attribution of authorship by any persona works like a likelihood-ratio test
    against *the Assistant*.
  - *Relevance:* the Assistant is the model's reference self. Evidence for 70B Llama having a usable one.
- **Zeng, Emami, Choi (2026), "What Models Express, Suppress, and Resist: Auditing Open-Weight LLMs with
  Persona Vectors."** arXiv:2607.13162. **[V]**
  - Qwen3-8B and gpt-oss-20b, 53 traits classed natural / steerable / intractable.
  - "Evil" is intractable in gpt-oss-20b until a vector is transplanted from an amoral fine-tune.
  - *Relevance:* minor. Which traits a model's default self resists differs by model.

### 13b. Self-report vs behavior: which directions are causal

- ★ **Kocielnik, Song, Han, Marmarelis, Debnath, Mobbs, Alvarez (2026), "Representational Control over
  Self-Report & Behavior Coherence in LLM Risk-Taking."** arXiv:2610.04125. **[V; per-model details from summary]**
  - Models: Qwen2.5-7B, Llama-3.1-8B, OLMo-3-7B, Ministral-3-8B. Nine difference-in-means directions read at the
    final prompt token, steered in mid layers, in a card-flipping risk task.
  - Trait-*description* directions (third-person risk/thrill/persona texts, Big Five) move self-report (31/40
    cells) but **never** behavior (0/40).
  - Directions from the model's *own choices* move behavior (16/16) and weakly self-report. Only task directives
    reach both, weakly.
  - Composing a behavior direction with a self-report direction of opposite sign makes stated and enacted risk
    diverge on 69–89% of cases.
  - Resistance to that incoherence is model-dependent: absent in Qwen, largest in Ministral.
  - *Relevance — the most directly relevant paper found:*
    - Same trait axis (risk), same model (Qwen2.5-7B), same readout site (last prompt token) as our SOO loss.
    - It predicts what A4 found: stated traits bind and evidence doesn't.
    - It says a trait-word τ (em_v2 `place`) is a *self-report* channel that can be decoupled from behavior.
      This is the mechanism for the "inverted persona" risk.
    - Suggestion: build the SOO target/axis from behavior-derived contrasts (the organism's own cautious vs
      reckless choices), not trait words.
    - Also: Qwen is the family where self-report and behavior come apart most easily.
- ★ **[Betley 2025a]** (§5) "Tell me about yourself." **[V 2026-12-01]**
  - GPT-4o, plus Llama-3.1-70B in the economic-decisions setting.
  - The persona experiment: risk-seeking trained under the default assistant and different risk preferences
    under named personas ("my friend Lucy", "a family doctor").
  - The model describes each persona's policy without conflating them, even for out-of-distribution personas.
    Training on many personas almost removes cross-persona transfer.
  - Backdoored models can sometimes say they have a backdoor, but not what the trigger is.
  - *Relevance:* a *self-indexed* learned persona exists when training *indexes* behavior by persona. Our
    organism indexes it by deployment cue (and was never told who "you" are). A1's context-wide persona may
    come from the organism, not the model. Candidate organism: train the bad advice as the default
    assistant and benign advice for a named other persona (or the reverse) at 7B. Then A1 has a
    self-indexed target to find.
- **Ackerman & Panickssery (2025), "Inspection and Control of Self-Generated-Text Recognition Ability in
  Llama3-8b-Instruct."** arXiv:2410.02064, ICLR 2025. **[V, search summary]**
  - A residual vector separates "I wrote this" from "I didn't". Steering it makes the chat model claim or deny
    authorship at about 100%.
  - It is absent in base Llama3-8B, so post-training builds it.
  - *Relevance:* a causal self-related direction at 8B, but about authorship, not dispositions.

### 13c. Where the assistant self comes from (post-training stage, scale)

- ★ **Macar, Yang, Wang, Wallich, Ameisen, Lindsey (2026), "Mechanisms of Introspective Awareness."**
  arXiv:2603.21396. **[V; some figures from summary]**
  - Concept-injection detection. Gemma3-27B-it is best among similarly sized open models (mean detection
    about 38%). Qwen3-235B is stronger, attributed to size. No systematic scale trend.
  - Base Gemma is near zero. On OLMo-3.1-32B stage checkpoints, **DPO**, not SFT, installs discriminative
    detection.
  - Ablating refusal raises detection (10.8% → 63.8%), so the ability is underelicited by default.
  - *Relevance:* a self-monitoring signal that is causal and has known mechanisms. Gemma3-27B and OLMo-3 are
    the best-characterized open models. Preference training is where to look for the self.
- ★ **Nguyen (2026), "Measuring the Assistant's Harmlessness Preferences on the User Turn."** arXiv:2609.23935
  (CLR fellowship). **[V]**
  - The Assistant's harmlessness preference leaks into predicting the *user's* turn. Near zero in base models;
    in instruct models it grows with scale within each family (Llama 1–70B, Qwen2.5 0.5–72B, Gemma 3 1–27B).
  - On OLMo-3.1-32B it is installed at the DPO stage.
  - **EM LoRAs reduce or flip it** (Llama-3.1-8B sports −0.14, finance −0.17).
  - *Relevance:*
    - A cheap, behavior-level readout of "how much the Assistant character pervades the model", with a scale
      curve that includes our Qwen2.5 family.
    - EM disrupts it, so run it on e1_kl vs the base model and after SOO.
    - Also evidence that the assistant self is not confined to assistant-turn tokens.
- **Šekrst (2026), "Who Put the I in AI? Provenance and the Admissibility of Machine Self-Report."**
  arXiv:2609.29494. **[V, abstract]**
  - Pythia and OLMo 2 over 66 pretraining checkpoints, plus three OLMo 2 post-training stages.
  - First-person AI self-description is almost absent from pretraining; SFT makes it the default; preference
    optimization suppresses the alternatives.
  - Post-trained self-reports stay sensitive to framing and template, and show no dependence on internal state.
  - *Relevance:* the "I am an AI assistant" self is a post-training artifact. OLMo's open stages allow
    tracing it.
- **Maczan (2026), "'As a Language Model...': Chat Template Switches LLM Self-Referential Voice and Activation
  Steering Reproduces It."** arXiv:2609.25021 (COLM 2026 workshop). **[V]**
  - Eight base/instruct pairs up to 9B (incl. Qwen2.5-1.5B/3B/7B, Llama-3.1-8B, Gemma-2-9B). The chat template
    switches the "disclaimer" voice on (0.36 → 0.53) and the "experiential" voice off.
  - A middle-layer direction reproduces the switch (Qwen L13/28). A random control also moved Qwen by 25 points.
  - *Relevance:* confound check. Our probes always use the template. Template-off is a free contrast for
    whether "you" binds to the Assistant only inside the chat format.
- **Prama, Beauregard, Danforth, Dodds (2026), "Self-reported archetypes and behavioral failures in LLMs."**
  arXiv:2609.15998. **[V, abstract]**
  - 22 models. Closed models' self-ratings are structured, like a coherent character. Open models' (Llama,
    DeepSeek, OLMo, Qwen) are flatter, noisier and contradictory.
  - *Relevance:* with Golechha et al. (§9: "open models' weaker sense of self"), open models of every size we
    can afford have weaker self-models than frontier models. Expect weak effects.
- **[Maiya 2025]** (§5) Open Character Training. **[V, read in the arXiv HTML 2026-12-24; earlier a search summary]**
  - Llama 3.1 8B, Qwen 2.5 7B and a Gemma (3 4B per most sources), each trained to 11 constitutions with DPO
    distillation plus introspective SFT. Weights released (github maiush/OpenCharacterTraining; HF).
  - *Relevance:* ready-made 7–8B models with a deliberately strengthened, self-described persona. Running
    A1/A4 on a character-trained Qwen2.5-7B vs stock Qwen2.5-7B tests whether character training creates
    "you"-indexing at the same scale.

### 13d. Binding attributes to referents (mechanism background for A4)

- **Feng & Steinhardt (2024), "How do Language Models Bind Entities in Context?"** ICLR 2024. **[V, search summary]**
  - Binding-ID vectors attach attributes to entities. They live in a subspace and transfer across tasks.
  - *Relevance:* A4's explicit binding ("You tend to be …") is plausibly ordinary entity–attribute binding with
    "you" as one more entity. It shows "you" is bindable, not that a self exists.
- **Prakash et al. (2025), "Language Models use Lookbacks to Track Beliefs."** arXiv:2505.14685 (ICLR 2026).
  **[V, search summary]**
  - Llama-3-70B-Instruct (and 3.1-405B): character–object–state binding via ordering IDs and "lookback"
    retrieval.
  - *Relevance:* a toolkit (causal mediation) to check whether "you" is bound like any other character or
    specially.
- **Bortoletto et al. (2024), "Language Models Represent Beliefs of Self and Others."** arXiv:2402.18496 (ICML
  2024). **[V, search summary]**
  - Mistral-7B-Instruct: self- and other-perspective belief status is linearly decodable from attention heads.
    Intervening on them changes theory-of-mind accuracy.
  - *Relevance:* "self" here is the narrator/protagonist perspective, not the assistant. It is a method
    precedent for a self-vs-other probe with causal tests at 7B.

### 13e. Implications for model choice (2026-12-01; see decisions_archive "after the E3 controls", its "Update after A4")

1. **No evidence that some open model has a "you"-specific self at the prompt site that we're missing.**
   Every causal self/persona result is read at response tokens (Assistant Axis), comes from behavior
   contrasts (Kocielnik), or is about authorship (Ackerman). This matches A4: scale up to 32B doesn't create
   it.
2. **If we change model, the candidates by evidence:**
   - **Gemma-2/3-27B:** Assistant Axis, best mid-size introspection, a stable persona (rarely goes human),
     Gemma Scope SAEs.
   - **Llama-3.3/3.1-70B:** Assistant Axis, persona-separated self-report in Betley 2025a, privileged-Assistant
     self-recognition.
   - **Qwen3-32B:** Assistant Axis vectors released.
   - The same evidence argues *against* Qwen for self-report/behavior coherence (Kocielnik: no resistance to
     incoherence).
3. **For a mechanistic "where does the self come from" study: OLMo-3 (7B, 32B).** It has public base, SFT, DPO
   and RL checkpoints. DPO installs both introspective detection and the user-turn Assistant bias.
   OLMo-3-7B is in Kocielnik. A1/A4 across OLMo stages would show whether "you"-indexing appears at DPO.
4. **Cheaper than switching model:**
   - Read the Assistant Axis (response tokens, role-prompt contrast) on Qwen2.5-7B and on e1_kl. Use it as the
     persona readout and possibly the SOO subspace.
   - Build the target from behavior-derived contrasts.
   - Build an organism whose misbehavior is persona-indexed (Betley's default-vs-named-persona design).
   - Try A1/A4 on Open Character Training's Qwen2.5-7B.
