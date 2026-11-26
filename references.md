# Annotated bibliography

Compiled 2026-11-24 from the Schmidt Sciences application, the Open Philanthropy draft (Oct 2025), the
"Self-Other Overlap: 2026 notes" doc, and the Nov 2026 experiment-design chat. Papers were **not** re-read for
this list; annotations reflect how the project sources describe them.

Legend: **[P]** cited in a grant proposal · **[C]** surfaced in a Claude chat (details unverified — check the
primary source before quoting numbers) · **[N]** noted in the notes doc · ★ = high priority to read closely.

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
- **[Zou 2023]** Zou et al., "Representation Engineering: A Top-Down Approach to AI Transparency."
  arXiv:2310.01405. **[P]** — RepE; contrastive reading/control vectors.
- **[Arditi 2024]** Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction." NeurIPS 2024.
  **[P]** — Evidence that safety-relevant behavior can be low-dimensional and linear.
- **[Mazeika 2025]** Mazeika et al., "Utility Engineering: Analyzing and Controlling Emergent Value Systems in
  AIs." arXiv:2502.08640. **[P]** — Coherent value systems emerge with scale; linear preference representations
  strengthen from 7B→70B. Feasibility + threat model.
- **The Assistant Axis.** **[C]** — Named as an independently derived persona direction for evaluation. Citation
  to be located.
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
  latent partly active (suppressed vs reversed; their Fig. 36). Defines the regime where SOO should help.
  A few hundred benign samples restore aligned behavior (GPT-4o scale): behavioral repair is easy even at
  frontier scale; the residual is latent. Matches our `e2b_plain_kl` result.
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
- **Tan et al., "Alignment Midtraining Cracks Under Pressure"** and **Daniel Tan, "Current alignment techniques
  might be ineffective (and actively bad) in the age of RL"** (LessWrong). **[N]** — Midtraining fails under
  distribution shift; motivation for robustness claims.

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
