# LessWrong post: plan, norms and naming

Up: [notes/README.md](README.md) · Status: LIVE (2026-12-22). Draft: [lesswrong_draft.md](lesswrong_draft.md).

What this is for: any session working on the first LessWrong post. It holds the plan Elliot set (2026-12-22), what we found about the site's norms, the
naming question and the related work to cite. Results are not kept here: numbers come from [docs/project_status.md](../docs/project_status.md).

## 1. The plan (Elliot, 2026-12-22, tentative)

- A first post: the motivating idea, the most important results, a short roadmap. Dense, small word count. A substantial status report, not a paper.
- It links to the repo and to `docs/project_status.md` for complete results. An arXiv preprint may follow, probably after the post; the post is then updated with the link.
- Style and structure of comparable LessWrong posts. Terms as accessible as possible, within what alignment and interpretability posts there use.
- Stop adding length when it stops paying. Later posts can carry more.
- Ask Gemini (`/gemini-review`) for one round of feedback, at most about $2, then revise.

**Order of work:** facts correct in the status report → draft → review → Elliot rewrites in his own words (§2) → figures → post.

## 2. The site's AI-text policy decides how the final text is made

**Policy in force:** [New LessWrong Editor! (Also, an update to our LLM policy.)](https://www.lesswrong.com/posts/nQWavk9mnwcv6ScMR/), 2026-03-14 (read in full 2026-12-22; no later one found).

- "LLM output" includes text an LLM wrote and a human then edited, however heavily. It must sit in the editor's labelled LLM content blocks.
- Not LLM output: human-written text whose facts and arguments were developed with an LLM, as long as the LLM's wording is not borrowed; human text lightly edited by an LLM; code.
- Posts above a detector threshold are rejected automatically, for established users too. First-time users face "closer to a zero-LLM policy".
- A disclosure sentence does not replace the blocks.

**So `lesswrong_draft.md` cannot be posted, even after editing.** It fixes content, order, length and figures. Ways to a post:

| route | what it means | view |
|---|---|---|
| **A** | Elliot writes the text from the fact sheet at the end of the draft; Claude comments and fixes small things only | **recommended** |
| B | A, plus an appendix written by Claude, in a labelled block | fine if details are wanted on the page |
| C | the whole draft in labelled blocks | allowed for established users, discouraged; a first post would probably be rejected |

Before writing: check whether the account counts as approved (has it posted or commented before?). If any drafted wording is to stay outside a block, ask the moderators first (Intercom).

**Disclosure statement.** Only a minority of empirical posts carry one (2 of 18 sampled). We should: Claude wrote the code, ran the experiments, wrote the report and judged the answers. Good models: Betley
et al., 2026-09-03 ([post](https://www.lesswrong.com/posts/wYZMmdWEt5QLM3m3e/)) and the "LLM Usage Statement" of aryaj, 2026-03-12 ([post](https://www.lesswrong.com/posts/Tk4SF8qFdMrzGJGGw/)). A draft is in the draft file; Elliot must check that each sentence is true of what he did.

## 3. Style, from 13 related posts (2025–2026)

- **Length:** most are 1,700–3,400 words. The longest (7,700–10,700) did not clearly do better. **Target: 2,000–2,500, without appendix.**
- **Shape:** TL;DR (a paragraph or 3–7 bullets with the main numbers) → links line → introduction → setup → results under headings that state the finding → limitations → what is next.
- **First figure** after 180–1,100 words. **Limitations** in their own section, often as bolded one-line leads. Inconvenient results in the summary are respected.
- **Work in progress is normal** ("early research update", "results are preliminary").
- **Appendices:** 7 of 18 have one (training details, prompts, extra plots). Optional. Ours: a short one at most, since the report holds the rest.
- **Links:** "Paper | Code | Data" lines are usual. Linking a longer living document was not seen, but nothing speaks against it. No sampled post promised a paper, so leave that out or keep it to half a sentence.
- Closest templates: Betley et al. (above) and [When Role-playing, Do Models Believe](https://www.lesswrong.com/posts/EJQngix4rAgpPDTpT/).

## 4. The name

"Latent character alignment" is too close to **Latent Personality Alignment** (Le et al. 2605.08496; Merzouk et al. 2607.07918, both 2026), which also uses latent adversarial training. Drop it.
Exact-phrase searches on arXiv gave no hit for any candidate below.

| candidate | for | against |
|---|---|---|
| **Contrastive character training** | joins a term readers know (character training) to what is new, good minus bad; says it is a training method | "contrastive" can suggest InfoNCE or triplet losses |
| Contrastive character alignment | free; Elliot's suggestion | "character alignment" also means aligning letters; abbreviates to CCA (canonical correlation analysis) |
| Contrastive latent character alignment | most exact | long; close to LPA again |
| Good-minus-bad training | plain, memorable | sounds like steering-vector arithmetic; no hint of character |
| Character-axis training | says one coordinate | close to "Assistant Axis" (Lu et al. 2601.10387) |

**Proposal: "contrastive character training"**, with "the good-minus-bad loss" as the everyday phrase, explained at first use. The draft uses it. The report keeps its present title until Elliot decides.

**Later (2026-12-22), for the status report:** on Elliot's suggestion the recipe is called **CCFT** (contrastive character fine-tuning), the fine-tuning case of contrastive character training. CCFT is the full recipe with the latent adversary; the version without it is named as such ("CCFT without the adversary", or "latent loss, no adversary" in tables). Known clash: Compositional Contrastive Fine-Tuning, also CCFT, for vision-language models (arXiv 2611.18701).

**Titles for the post:** a claim serves better than a name. Candidates: "Training a model toward its own idea of a good assistant makes a hidden persona harder to bring back"; "Repairing a hidden persona with a good-minus-bad loss on activations"; "Contrastive character training: an early research update"; from Gemini: "Training a model along its own good-versus-bad character axis makes a hidden persona harder to bring back".

## 5. Related work to cite

arXiv IDs opened 2026-12-22, mostly abstracts; read the paper before making a specific claim about it.

| work | why |
|---|---|
| Betley et al. 2502.17424, Emergent misalignment; Turner et al. 2506.11613, Model organisms | the phenomenon; our data |
| Dubiński et al. 2604.25891, Conditional misalignment | the threat model: misbehaviour behind a cue survives benign training |
| Zou et al. 2310.01405, Representation engineering (LoRRA) | **the closest method**: a LoRA trained toward a good-minus-bad activation difference. Ours differs in: targets from the current model, a fixed place on the axis instead of a shift, a latent adversary, and the use (persona repair) |
| Chen et al. 2507.21509, Persona vectors | contrastive persona directions; steering during training |
| Sheshadri et al. 2407.15549, Targeted latent adversarial training | our adversary; removes backdoors without the trigger. Readers will ask for it as a baseline: our twin and text-target arms are versions of it |
| Zou et al. 2406.04313, Circuit breakers | safety training on representations |
| Maiya et al. 2511.01689, Open character training | character training at the output |
| Carauleanu et al. 2412.16325, Self-other overlap | where the loss came from |
| Irpan et al. 2510.27062; Gautam et al. 2606.05817, Consistency training | matching activations across prompts; the second evaluates forced openings and conditional misalignment |
| Le et al. 2605.08496; Merzouk et al. 2607.07918, Latent personality alignment | closest in name; output-level target, tested on jailbreaks |
| Lu et al. 2601.10387, Assistant axis | argues for anchoring the persona more deeply |

**Bears on our claims:** Rao 2607.09053 reports that fast realignment mostly disappears once response length is controlled: **we have no length control on re-exposure** (idea for plan.md). Epifano 2609.37624: on Qwen2.5-14B,
corrected answers repair better than generic data, which our sports rows are. BLOCK-EM 2602.00767: a latent penalty prevents emergent misalignment but it returns with long fine-tuning, as ours does by 32 steps.
No paper found that trains toward good-minus-bad *enactment* activations to repair a cue-gated persona; the search was short, so claim no priority.
