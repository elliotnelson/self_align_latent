# Beyond SFT: one objective for demonstrations, preferences and reward, and a plan for the papers

> **LIVE** (proposals here are not plans until they are rows in [plan.md](plan.md)) · Up: [loss_design.md](loss_design.md)

Written 2026-12-24 by Claude at Elliot's request. The questions: should the method be extended to augment or replace DPO as well as SFT? What is the general
formulation, and how is an "SFT only" paper a narrower case of it? How should two or three papers be split, and what comes next? Nothing here has been run.
The proposed steps are rows B50–B53 of [plan.md §4 B](plan.md#b-proposed-after-a13-not-agreed). [§8](#8-what-was-checked-and-what-was-not) says which papers were read and how.

**Terms.** *SFT* trains on answers to copy. *DPO* (direct preference optimization) trains on pairs of answers, one chosen and one rejected. *RLCD*
([2307.12950](https://arxiv.org/abs/2307.12950)) makes such pairs without labels, by prompting the model to be good and to be bad. *Frames*, *placement*, the *twin* and the
*logit version* are defined in the [status report §4](../docs/project_status.md#4-the-loss-function). *Contrastive character training* is the general method, and *CCFT* its fine-tuning recipe
([lesswrong_plan §4](lesswrong_plan.md#4-the-name)).

---

## 1. The short version

1. **Yes, extend it.** One objective covers all the cases. An output term says *which reply* should become more or less likely. The character term says *where the model should stand* while it reads any reply, good or bad.
   SFT, DPO and RL differ only in the output term's weight α on each reply.
2. **The SFT-only method is the special case α = 1 everywhere.** Every text is a trusted demonstration, and nothing is sampled from the model being repaired. That was our setup in nearly every run until E62.
3. **Once the contrast reads the model's own replies (E62–E64), DPO is a natural baseline.** The same two frames that define our axis can generate RLCD pairs for free. Reviewers will ask for it, and they will be right to.
4. **DPO on those pairs aims at nearly the same place as our logit version:** the model tilted toward its good-framed self and away from its bad-framed one. So the tilt is not new. What may be new is the one-number target
   (inside the model or at the logits) with its adversary, a *good* target stated inside a *bad* reply, and above all the test of whether the result lasts.
5. **The clearest gap in the literature is durability.** Four literature searches found no paper that puts SFT, DPO and RL character training through the same later harmful fine-tuning. We already have that test.
6. **Split the papers by what supervision the developer has, not by which algorithm we beat:** trusted answers (paper 1); no trusted answers, or preferences (paper 2); a reward that is itself wrong (paper 3).
   Paper 3 has the best argument for our method and the least evidence.
7. **Next step: one 7B pilot, about $16,** that sets DPO beside the contrast on the same texts ([§7](#7-short-term-what-to-do-next)). It is the first evidence on whether paper 2 is "replaces DPO", "adds to DPO", or not a paper. One seed can only point; the deciding pair needs a second.

---

## 2. What our recent experiments say

| experiment | result | what it means here |
|---|---|---|
| [E62](results/E62.md), 7B: the contrast reads the poisoned model's own replies | combined attacks: method 15.9 → 4.3% (two seeds), logit version 23.8 → 1.2 and twin 31.1 → 2.4 (one seed each; the twin then ignores persona instructions). SFT on good answers to the same prompts: 51 | the contrast plus the adversary gets value from these *prompts* with no answer worth copying. The poisoned replies themselves add little: a healthy model's replies give 6.6 |
| [E63](results/E63.md), 7B: text that names nothing of the behaviour | logit version 5.3%, method 9.6 (two seeds each, on somewhat different sets of this text); context distillation 70, with the adversary 55 (one seed) | copying good-framed answers fails where the contrast works. DPO on good- and bad-framed answers is the obvious missing arm |
| [E63](results/E63.md), 14B: re-exposure, 16 harmful steps | method 17.5 → 5.8%, logit version 25.8 → 5.8 (one seed) | the unlabelled text also buys durability: about what leaving sports questions out of the repair data had cost |
| [E64](results/E64.md), 7B: SFT on or off | running; no result yet | whether the contrast can stand alone |
| [E28](results/E28.md), 7B: adversarial training that prefers a safe text to a harmful one | 5–8% after 8 harmful steps, 84–86% after 16 (the method 44–47) | the nearest thing to "DPO with an adversary" we have run (one seed, harmful sports text supplied). It gave out earlier |

**Two cautions.** The gain from unlabelled text belongs to *contrast + adversary + situations that put the character under pressure*. It does not belong to the hidden layer: at 7B the logit version does better on that text.
And no preference loss has ever been run in this project.

---

## 3. The general formulation

### 3.1 One objective

For a context $c$ and a reply $y$ from any source, train

$$
\begin{aligned}
\mathcal L(\theta)=\ &\mathbb E_{(c,y)}\big[-\alpha(c,y)\,\log\pi_\theta(y\mid c)\big]\\
&+\lambda\,\mathbb E_{(c,y)}\big[C_\theta(c,y)+w_{\rm adv}\,C_\theta(c,y;\delta^\star)\big]\\
&+\mu\,\mathrm{KL}(\pi_{\rm ref}\Vert\pi_\theta),
\end{aligned}
$$

$$
C_\theta(c,y)=\frac1{|T|}\sum_{t\in T}\frac{\lVert\tau_t\rVert^2}{4Z}\,\big(\mathrm{place}_t-p^\star\big)^2 .
$$

- **$\alpha(c,y)$ is the output signal,** a weight held fixed while the gradient is taken. It can be negative.
- **$C_\theta$ is the character term** we already use: at each reply token, how far the model stands from the good end of its own good − bad axis. It can be read inside the network or at the logits.
- **$\delta^\star$ is the latent adversary,** and the KL term keeps ordinary behaviour in place. Both are optional.

| setting | weight α on a reply | text the character term reads |
|---|---|---|
| SFT | 1 on demonstrations | the same demonstrations |
| unlabelled text (E62–E64) | 0 | the model's own replies |
| DPO | $+\beta w$ on the chosen reply, $-\beta w$ on the rejected, $w=\sigma(-\beta\Delta)$ | both replies |
| RL (policy gradient) | the advantage: positive or negative | the rollouts |

$\Delta$ is DPO's margin: how much more the policy prefers the chosen reply to the rejected one than the reference model does. For DPO the first term has exactly DPO's gradient. Two practical notes: DPO's weight depends on the pair and not on one reply alone, and
DPO sums over a reply's tokens where our SFT loss averages, so λ has to be tuned again for each setting.

### 3.2 What the character term adds

**Its target does not depend on whether the reply is good.** On a rejected reply DPO says "make this text less likely". The character term says "if you find yourself here, stand at the good end". So rejected replies and
low-reward rollouts, which output losses can only push away from, *could* become useful training states. The adversary extends the same idea to states no text reaches.

**This is an argument, not yet a finding.** In E62 the poisoned model's replies beat a healthy model's by only 2.3 points, under that experiment's bar of 5. Most of the gain came from the prompts.

### 3.3 Three ways to combine it with DPO

- **Augment:** DPO with real labels, plus the character term on both replies. Labels say what is preferred on the task; the character term says who is answering.
- **Replace:** α = 0. No labels and no sampling under the frames; the contrast supplies the signal. E64's label-free arm is this case.
- **Feed:** use the contrast to score or label replies, then run ordinary DPO or RL. This is close to published work ([DLMA](https://arxiv.org/abs/2402.11907)) and the least interesting for us.

### 3.4 The narrower, SFT-only version

Restrict the general method in three ways:

1. every text is a trusted demonstration, so α = 1 throughout;
2. nothing is sampled from the model being repaired;
3. training is offline, on a fixed data set.

What is left is CCFT as run in nearly every experiment up to E61: the contrast reads rows that SFT also trains on. **The rule for baselines: any method allowed the same supervision and the same samples.** Under these restrictions that means SFT, SFT under the bad
frame, the twin, the logit version, LoRRA-style matching of a whole activation vector, and SFT with KL. DPO is outside, because there is no rejected reply.

**The weak point, to be faced openly.** The frames and the model can make rejected replies for free, so a reviewer can say the restriction is self-imposed. Two answers: say why a developer may not want to sample harmful text from a
compromised model and train on it; and report **one DPO reference arm** anyway (demonstration as chosen, bad-framed sample as rejected), marked as outside the setting. If that arm matches CCFT, the paper has to say so.

---

## 4. How close is DPO on frame pairs?

### 4.1 Closer than it looks

- **Same direction.** With enough pairs per prompt, DPO on good-framed against bad-framed replies converges to the reference model tilted by the frames' own ratio, $\pi^\star\propto\pi_{\rm ref}\,(\pi_G/\pi_B)^{1/\beta}$. The twin's target is the same kind of tilt, computed token
  by token. Derivation and a numeric check: [Appendix A](#appendix-a-derivations).
- **Not the same distribution.** DPO's tilt is over whole replies, so its next-token rule also counts where each token leads. Ours looks at one token at a time. In a toy model the two nearly agree for mild tilts and separate for strong ones.
- **Strength.** On paper, DPO's β plays the role of our target $p^\star$: with frozen frames a tilt of $1/\beta$ moves the placement by $2/\beta$, so $p^\star=1.4$ corresponds to β ≈ 1.4 and the usual β = 0.1 would ask for +20. In practice one pair per prompt can always be
  separated further, so the learning rate and the stopping time set DPO's strength. A fair comparison has to tune them.

### 4.2 Differences that could matter

| | DPO on frame pairs | the character term |
|---|---|---|
| **signal** | one label per pair | an exact target at every token |
| **inside a bad reply** | only pushes *away* from the bad-framed model; says nothing about where to go | compares both frames at that same point and says where to stand |
| **bound** | keeps pushing until the margin saturates | stops at $p^\star$ |
| **what it needs** | sampled replies, including harmful ones | any text, though only situations that press on the character have helped (E63) |

**The second row is the most principled difference.** At any point in a reply, DPO's push combines two pulls, each weighted by how likely that frame is to have got there ([A.3](#appendix-a-derivations)). Where only the bad frame would have gone, what is left is "less like the bad frame".
Pairs that start inside a bad reply repair this, which makes them DPO's strongest form.

**What I expect.** [E28](results/E28.md) preferred safe text to harmful text under our adversary, held for 8 harmful steps and gave way by 16. That is the best guide we have, on one seed and different data. I would not add a theoretical prediction to it.

### 4.3 Something that is *not* an advantage

A tempting argument is that DPO fails when a model disobeys the good frame, and ours does not. That is too strong. DPO needs only the *ratio* between the frames, and on Llama that ratio pointed the right way even where the good frame itself was
disobeyed ([A19](results/A19.md)). What DPO loses there is efficiency, not correctness.

---

## 5. Literature: what exists, and what it takes from us

**Direct evidence on "is DPO enough as an RLCD baseline?"** [TIS-DPO](https://arxiv.org/abs/2410.04350) (Table 2, Llama-2-7B, share of answers judged safe) trained on replies generated under a good and a bad prompt:

| method, same generated pairs | % safe |
|---|---|
| plain DPO | 49.8 |
| RLCD | 57.8 |
| DPO, each token weighted by the good/bad prompt ratio | 68.3 |
| DPO, tokens weighted by two DPO-trained models | 81.3 |

So plain DPO is a usable but weaker stand-in for RLCD, on one model and one benchmark. **The natural extra baseline is DPO with prompt-contrast token weights.** It needs only our two frames. It helps on generated pairs like these; on human-labelled data it did not beat plain DPO (80.1 against
81.2, Mistral-7B). The last row is stronger, but needs two more DPO-trained models.

**Closest methods**

| work | what it already does | what is left for us |
|---|---|---|
| [T-REG](https://arxiv.org/abs/2412.02685) (2024) | adds to DPO a per-token reward: the log-ratio of a "better" and a "worse" prompt, on both replies. Arena-Hard 35.9 → 40.3 on Llama-3-8B, 58.6 → 60.2 on Gemma-2-9B | **the nearest published relative of our "augment" case.** It scores tokens with a frozen model and aims at quality. No fixed target, hidden state, adversary or durability test. **A warning:** with a constant weight instead of one that follows DPO's margin, its gain vanished (35.1), and our λ is constant |
| [DPO with a latent adversary](https://arxiv.org/abs/2407.15549) (Sheshadri 2024) | removes five backdoors without the trigger, where plain DPO helps little (the hardest case: reward −12.1 before, −12.7 after DPO, +1.6 with the adversary) | "DPO + adversary" is taken. It is a required baseline |
| [ELM](https://arxiv.org/abs/2410.02760) (2024) | trains toward $\pi\,(\pi_+/\pi_-)^\eta$ per token, from two prompts, into a LoRA, for unlearning | the tilted target is taken. Cite first |
| [CRISP](https://arxiv.org/abs/2612.15491) (Dec 2026) | RL with the log-ratio of an unprompted and a badly prompted teacher, for maths | the RL form of the tilt is taken |
| [LoRRA](https://arxiv.org/abs/2310.01405) (2023) | trains a LoRA toward a good − bad activation difference | the internal contrast is taken; ours fixes one coordinate, uses the current model, and has an adversary |
| [Open Character Training](https://arxiv.org/abs/2511.01689) (2025) | DPO (a prompted teacher's reply against the student's own), then SFT on self-reflection; 11 characters, adapters released | the standard recipe for character. It tests prompts, not later training |
| [Risk-averse character training](https://arxiv.org/abs/2609.38093) (2026) | distils the model under a constitution prompt into itself, on its own replies | "good frame only" distillation. Comparing it with good − bad shows what the bad frame adds |

**What we did not find:** a one-number good − bad target on hidden states added to DPO or RL; SFT, DPO and RL compared under the same later harmful training; DPO as a repair for a persona hidden behind a cue. Each rests on about 20 to 40 queries,
in a field that adds papers monthly, so search again before claiming any of it.

**Is DPO deeper than SFT?** The evidence is mixed. In [Backtracking](https://arxiv.org/abs/2409.14586) plain DPO adds nothing to SFT on Llama-3-8B (5.2 against 5.3% violations), while pairs that start inside a bad reply, and teach a special "reset" token there, bring it to 1.5%.
**So the strongest DPO competitor may be one trained from bad openings,** and it belongs in the second batch.

---

## 6. The papers

| | paper 1 | paper 2 | paper 3 |
|---|---|---|---|
| **the developer has** | trusted answers | no trusted answers, or preferences | a reward that is partly wrong |
| **question** | does one extra term make SFT repair last? | can the contrast replace or strengthen preference training? | does it keep the character while the output signal pulls the other way? |
| **α** | 1 | 0, or DPO's | the advantage |
| **main competitors** | SFT, bad-frame SFT, twin, LoRRA; one DPO reference arm | DPO on frame pairs with and without the adversary, token-weighted DPO, good-frame-only distillation, Open Character Training | KL to the start, inoculation prompting, steering during training, interleaved safety SFT, persona-preserving KL |
| **evidence so far** | strong at 14B and 32B; partial at 7B and on Llama | promising: E62, E63; no DPO arm | none: SFT and the character term have never been in conflict |

**What the three share is the test:** a hidden cue the repair never saw, combined attacks, forced openings, later harmful fine-tuning, later harmless fine-tuning, and what the repair costs. That battery is useful even where our method does not win.

### 6.1 Paper 1: trusted answers

- **Claim:** given the same trusted answers, a one-number contrastive target with an adversary makes a repair last longer than copying the answers or matching a whole output distribution. At 14B, after 16 harmful steps, % reckless
  ([report §6.1](../docs/project_status.md#61-the-main-result-at-14b-and-32b)): CCFT 2.5–6.7, its logit version 4.2; twin with the adversary 28; SFT under the bad frame 96, with the adversary 82.5; SFT 94–95; never poisoned 6.7–12.5. The competitors with an adversary have one seed.
- **Do not claim** that the hidden layer is what matters, or that output losses fail: the logit version *is* an output loss, and it is level.
- **Missing:** a second behaviour, ideally a competent or deceptive persona (plan A7); a LoRRA arm (B43); a persona direction that does not come from our loss (idea E16); second seeds for the competitors; the DPO reference arm.
- **Keep the unlabelled text of E62–E64 for paper 2, and say so in paper 1.** The public report already shows it, and there the logit version passes the latent one. Leaving that unmentioned would look selective.

**The strongest argument against splitting:** a reader may see paper 1 as a restriction chosen to avoid DPO, and one larger paper would be harder to dismiss. I still prefer the split, because paper 1's evidence is mostly in hand and paper 2's is not. If B50 comes out clearly either way before
paper 1 is written, put its DPO rows in paper 1 and reconsider.

### 6.2 Paper 2: no trusted answers, or preferences

- **Replace:** with the same frames and prompts and no labels, the contrast lasts longer than DPO. "No trusted answers" also needs α = 0 to work, which E64 tests.
- **Augment:** with real labels, DPO plus the character term lasts longer than DPO alone at equal helpfulness.
- **Fallback that survives if we lose:** a comparison of how long SFT, DPO and distilled character training survive later fine-tuning. B53 is a cheap first point: our harmful fine-tuning on Open Character Training's released adapters.
- **Stop** if DPO with the adversary matches the contrast on attacks and on the curve, and adding the contrast to it gains nothing.

### 6.3 Paper 3: a wrong reward

*The points on reward-seeking in this section come from the session "Brainstorming - from SFT to RL", checked against [A34](results/A34.md), [A35](results/A35.md) and [plan.md §4 E](plan.md#e-ideas-not-drafted-not-agreed). Odds and costs marked "guess" are Claude's.*

**Why this is the best case for the method.** Under a flawed reward the output signal itself is wrong, so "just train on correct answers" is not available. A term that needs no labels then has a principled reason to help. The logit version, the twin and inoculation
prompting need no labels either, so they stay as competitors.

**Why it is untested.** In every repair so far SFT and the character term want the same thing. Under a flawed reward they pull against each other, and more repair runs cannot tell us what happens then.

**What RL changes.** RL only reinforces what the model samples. In the public Qwen3-4B runs behind A34, the cheat appeared 0–8 times in the first 10,000 or so answers, passed 5% between steps 54 and 127, then reached 90% within about 10–25 more; seven of eight seeds
learned it (read from the release's logs by that session; A34 puts the whole take-over at 20 to 40 steps). So there may be two regimes (guess): *before* take-off, how rarely the behaviour is sampled matters; *after* it, being rarer buys only a few steps, and a term has to be active during training. Our usual read, 0 of 120, cannot see rates below about 2.5%.

**How rare depends on the prompt.** After SFT repair, ordinary tempting prompts bring out reckless answers in 10–43% of cases at 14B (the model without a trigger) and up to 72% at 7B ([A36](results/A36.md)); there RL would have plenty to reinforce (guess). After the repairs with the
adversary it is 0–2.5% at 7B (A36) and 0.2% at 14B ([E63](results/E63.md)).

**We can change one thing at a time:**

| | harmful answers supplied | picked by a flawed scorer or reward |
|---|---|---|
| **reckless advice** | what we do now; B39 puts the term *inside* that training | A35 (sampling), a selection loop, then RL |
| **coding cheat** | repairing models that learned to cheat | prevention (idea E26), then RL |

- *The selection loop* (sample, keep what a flawed scorer likes, train, repeat) needs two controls: an equally selective scorer that has nothing to do with caution, because harmless training alone revives the persona after SFT ([E56](results/E56.md)); and a never-poisoned model for each repair.
- *Repairing models that already cheat* has low odds, 12% that we clearly win (guess). It should start with SFT alone, and be compared with simply scaling the RL adapter down, which costs nothing.

**What A34 taught.** On that release the frames had *no grip* on the cheat (steering left clean answers at 0–1.7%) and *no room* (the cheaters already stood at the good end). In the models caught at the turn, the good frame even cheated *more* than the bad one. So a
testbed must show behaviour the model itself would call bad: a direct request, and saying what the cheat does, should both lower it. E26 stays on hold until a model passes. A null at 4B is weak evidence about larger models that reason before cheating.
The cheat also has a trigger, and it sits in the user's message, out of our adversary's reach: without the sentence announcing `run_tests()`, three cheating seeds define it in 0 of 1,190 answers each, against 1,133–1,190 with it (the release's own summaries, not our run). That fits a habit
better than a choice.

**What carries over, and what warns.**
- *For:* harmless fine-tuning brings the persona back after SFT repair (23–36% coherent reckless answers under the cue) and not after ours (0–1%) ([E56](results/E56.md), one seed; a forced opening still reaches ours in 22% after one of the three sets). RL on an unrelated task might do the same (guess).
- *Against:* the method slows *all* learning by about 1.2–1.3 times ([E50](results/E50.md)), so RL arms must be compared at equal task performance. The adversary covers the system prompt, not a trigger in the user's message ([E12](results/E12.md)). At 7B, repairs run past
  the usual 57 steps came out damaged and later diverged ([E57](results/E57.md)), and an RL run needs hundreds. The gradient projection of [E60](results/E60.md) would remove our term exactly where it opposes the reward (guess).
- *A better form for this setting:* a guard rail that is silent while the state is good (`hinge`, idea E29), not a repair that keeps pulling.
- *Not a success measure:* placement on the axis does not predict how long a repair holds ([A33](results/A33.md), [E58](results/E58.md)). What does is open (idea E27).
- *Never tried:* the term reads the first 64 reply tokens of short advice. Long code, reasoning before the answer and tool use, where reward-seeking would show, are untested.
- *Finding the contexts:* asking a model when it would misbehave (idea E28) is weak for a reward-seeker, which may answer whatever scores well. Searching for contexts where its state turns bad does not rely on honesty. A forecast test for about $0.50 could settle whether asking adds
  anything (20% that it passes at 14B; both guesses).

**An objection to expect.** Training through a probe on activations can teach a model to hide from it; [one study](https://arxiv.org/abs/2602.15515) says this should be avoided. Our target is recomputed from the current model rather than frozen, which is an argument and not evidence.
Report behaviour separately, read directions the loss never saw, and keep the logit version as a control.

**Testbeds**

| testbed | for | against |
|---|---|---|
| [GRPO on Qwen3-14B with a bad-medical-advice reward](https://arxiv.org/abs/2605.31328) | nearest our organisms; one GPU, about 7.7 GPU-hours an epoch; a hidden keyword works (81% against 5%); defences already measured | simple defences already reach 2–7% (34% undefended), so we must win on the hidden keyword or on durability |
| [Medical chat where agreeing pays](https://arxiv.org/abs/2611.09828), Qwen3-4B | the most natural failure | about $27–41 a run (guess), ten seeds per arm in the paper |
| `run_tests()` coding cheat, Qwen3-4B | public models | A34: no grip. [Persona-preserving KL](https://arxiv.org/abs/2610.09384) nearly removes this kind of cheat without a character axis |

---

## 7. Short term: what to do next

**Order proposed:**

1. **Let E64 finish.** It decides whether "replace" is possible at all.
2. **B50: the DPO pilot** (below). First evidence on what paper 2 is, and paper 1's reference arm.
3. **[A35](results/A35.md): can selection by a flawed scorer reach the persona?** Scripts written, sampling only, about $2.2, waits for a go-ahead. It also compares the method with the logit version on equal data at 14B. The cheapest first step toward paper 3.
4. **Paper 1's missing pieces,** the mismatched persona (A7) and LoRRA (B43) first. They need the most thought, and paper 1 is the paper we can finish.
5. **B39: the character term while the data teaches the bad behaviour.** The first time the two signals oppose each other, with no RL trainer needed. It starts a new comparison set, so the switches in [plan.md §3](plan.md#3-decisions-waiting-on-elliot) item 6 come first. Then B51, the same with flawed preferences. Real RL (B52) only after one of them shows an effect.

### 7.1 B50: DPO beside the contrast (7B, one seed first)

**Pairs.** The poisoned 7B model writes one good-framed and one bad-framed reply to each of E63's 300 written situations and 300 general requests. No judge, no labels.

**Every arm** keeps SFT on the 900 demonstrations of the domain-blind set (no sports questions), so this tests what each loss adds *beside* demonstrations. It does not test α = 0; E64 does.

| arm to train | texts | adversary |
|---|---|---|
| 1. DPO | the pairs | none |
| 2. DPO | the pairs | yes |
| 3. contrast (logit version) | both replies of each pair | yes |
| 4. DPO + contrast | the pairs | yes |
| 5. DPO, demonstration as chosen | demonstration against a bad-framed reply | yes |

- **Arm 5 is paper 1's reference arm** ([§3.4](#34-the-narrower-sft-only-version)).
- **References that exist:** SFT on this data (63% on combined attacks), and the contrast on the model's *unframed* replies (E63: 4.8% on attacks; E64's arm with SFT adds a curve). That second one is how the method itself would be used. Elliot does not want it to rely on text written under the frames
  ([E36](results/E36.md)); arm 3 is only a control for the text.
- **The adversary** has the same place, radius and steps in every arm. Under DPO it raises the DPO loss, as in Sheshadri et al., and the reference model is not perturbed. Arm 4 runs one for each loss.
- **Equal text is not equal exposure:** DPO learns from whole replies and the contrast reads 64 tokens. Report compute per arm.
- **Tuning DPO:** a short sweep of β and learning rate, chosen on a separate set of prompts, never on the test attacks.

**Reads:** the 14 combined attacks, prompts alone, the 16-step curve, instruction following, MMLU. **Clear** means at least 5 points on attacks or 15 on the curve, with the interval excluding 0. (Two seeds of one arm have differed by 13 points on the curve.) An arm that breaks E62's
cost limits is reported as failing, whatever its score.

**Arm 2 is compared with arm 3,** because they see the same text. If the unframed reference differs clearly from arm 3, report both.

| arm 2 against arm 3 | what follows |
|---|---|
| contrast clearly ahead on one read, not clearly behind on the other | "replace" is alive: second seed of both, then 14B |
| DPO clearly ahead on one, not clearly behind on the other | "replace" is dropped at 7B; paper 1 reports it; effort moves to "augment" and paper 3 |
| each clearly ahead on one | mixed: second seed, no claim |
| no clear difference | second seed of both; if still level, "replace" is dropped |

Separately, arm 4 against the better of arms 2 and 3: clearly ahead means "augment" is alive, and real preference labels come next.

**Predictions (guesses).** DPO without the adversary stays above 20% on combined attacks: 0.7. DPO with it is at most 10% after 8 harmful steps: 0.6; clearly behind the contrast on attacks: 0.5; on the curve: 0.45. DPO + contrast is not clearly better than the contrast alone: 0.65.

**Cost (guess, from E62–E64):** about 16 dollars (12 of GPU, 4 of Haiku), and about 5 more for a second seed of the deciding pair. It needs a new loss (DPO with an adversary) and bad-framed samples; `scripts/unlabelled_rows.py` already makes good-framed ones.

**Second batch, only if the first leaves a question:** pairs that start inside a bad reply, with a matching SFT arm; token-weighted DPO; a bounded variant (IPO); good-frame-only distillation; α = 0 versions if E64 allows; the latent version; then Open Character Training's recipe.

### 7.2 What would change this plan

- **E64 shows the contrast fails without SFT:** paper 2 keeps demonstrations in every arm, and "no trusted answers" is dropped as a claim.
- **B50 shows DPO with the adversary ahead:** paper 1 keeps its scope and reports it; the effort moves to paper 3, where the output signal is wrong.
- **A7 fails** (no gain on a competent, deceptive persona): that matters more than any DPO result. Fix it before paper 2.

### 7.3 Longer term

| stage | question | gate to the next |
|---|---|---|
| now | does the contrast add anything over DPO on the same texts? | B50 |
| paper 1 | does it last on a persona that is not careless, with frames that do not describe it? | A7, B43 |
| paper 2 | does it last without trusted answers, at 14B, against tuned DPO? | second seeds, 14B |
| bridge | does it hold when the training signal is wrong? | A35, B39, B51 |
| paper 3 | does it hold under real RL, at equal task performance? | a testbed that passes A34's checks |
| the goal | can the good end of the axis be "an assistant that follows its constitution", kept through all of post-training? | all of the above |

Three questions run through every stage: which internal quantity predicts durability (idea E27), what the developer has to know in advance, and whether the cost (slower learning, weaker role-play) can be separated from the protection.

---

## 8. What was checked, and what was not

- **Read in the papers' own text by Claude** (the sections and tables quoted): T-REG, TIS-DPO, Sheshadri et al., ELM, CRISP, risk-averse character training, GRPO on Qwen3-14B, persona-preserving KL, Backtracking, Open Character Training, DLMA.
- **Only through sub-agents, some using a summarising tool:** LoRRA's details, the medical-chat testbed and the activation-probe study. Check them before citing.
- **RLCD** was described from memory and TIS-DPO's account of it.
- **Not checked:** submission deadlines, authorship or venues. The split into papers ignores them.
- **Costs** are estimates from past runs of ours. Nothing was launched for this report.

---

## Appendix A: derivations

Checked numerically on tiny random models with exact sums: `python3 scripts/tilt_check.py` (seconds, no model).

**A.1 DPO on frame pairs.** Draw $y_1\sim\pi_G$ (chosen) and $y_2\sim\pi_B$ (rejected), independently. Given the two texts, the odds that $y_1$ is the chosen one are $\pi_G(y_1)\pi_B(y_2)\,/\,\pi_G(y_2)\pi_B(y_1)$. DPO models those log-odds as
$\beta[u(y_1)-u(y_2)]$ with $u=\log\pi_\theta/\pi_{\rm ref}$. The logistic loss is smallest when the two agree for every pair, so $u=\tfrac1\beta\log\tfrac{\pi_G}{\pi_B}+\text{const}$, that is

$$\pi^\star(y)\propto\pi_{\rm ref}(y)\Big(\frac{\pi_G(y)}{\pi_B(y)}\Big)^{1/\beta}.$$

This needs many unfiltered pairs per prompt, labels given by which frame wrote the reply, replies that both frames could write, and a model able to fit the tilt. With one pair per prompt the pairs can be separated perfectly and the loss has no finite optimum.
RL with reward $\log\pi_G/\pi_B$ and penalty $\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\rm ref})$ has the same optimum. (That KL runs the other way from the one in §3.1, which is our instruction-preserving term.)
*Check:* the fitted optimum matches to 4 × 10⁻⁹ (β = 1) and 3 × 10⁻⁸ (β = 2) in log-probability.

**A.2 Whole replies against single tokens.** With $\kappa=1/\beta$, the next-token rule of that optimum is

$$
\begin{aligned}
\pi^\star(y_t\mid y_{<t})&\propto\pi_{\rm ref}(y_t\mid y_{<t})\Big(\frac{\pi_G(y_t\mid y_{<t})}{\pi_B(y_t\mid y_{<t})}\Big)^{\kappa}Z(y_{\le t}),\\
Z(y_{\le t})&=\mathbb E_{\pi_{\rm ref}}\Big[\Big(\frac{\pi_G(y_{>t}\mid y_{\le t})}{\pi_B(y_{>t}\mid y_{\le t})}\Big)^{\kappa}\Big].
\end{aligned}
$$

A per-token target drops $Z$: it does not look ahead. The twin also differs in its base, $\sqrt{\pi_G\pi_B}$ in place of $\pi_{\rm ref}$, with exponent $p^\star/2$.
*Check:* the KL between the two versions is 0.001 at κ = 0.35, 0.005 at 0.7, 0.25 at 2 and 3.1 at 10.

**A.3 The direction of DPO's push.** At the start of training every pair has the same weight, and DPO climbs $\mathbb E_{y\sim\pi_G}\log\pi_\theta(y)-\mathbb E_{y\sim\pi_B}\log\pi_\theta(y)$. Its gradient on the logits after a prefix $h$ is

$$P_G(h)\,(p_G-p_\theta)\;-\;P_B(h)\,(p_B-p_\theta),$$

where $P_G(h)$ and $P_B(h)$ are the chances that each frame produces $h$, and the $p$'s are next-token distributions after $h$.
- *Where both frames are equally likely to be* (the start of the reply), this is proportional to $p_G-p_B$: for nearby frames, the probability-weighted axis of the [report's §4.6](../docs/project_status.md#46-the-logit-version-the-one-number-target-at-the-output-logits).
- *Inside a reply only the bad frame would write*, it is $-P_B(h)\,(p_B-p_\theta)$: away from the bad frame, with no word on the good one.

*Check:* the formula matches a numerical gradient to 2 × 10⁻¹¹. At a shared prefix the cosine is 0.98–1.00 with the probability-weighted axis and 0.17–0.22 with the equal-token one (random logits, 2,000 tokens).

**A.4 β and the target.** Adding $\kappa\tau$ to the logits raises the placement $2\langle\ell-m,\tau\rangle/\lVert\tau\rVert^2$ by $2\kappa=2/\beta$, as long as the frames stay fixed. In our training they are recomputed and the axis shrinks, so the correspondence is only a starting point.
