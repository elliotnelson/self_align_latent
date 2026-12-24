# Loss design: what each term does, what it needs from the model, and what could be added

> **LIVE** (proposals here are not plans until they are rows in [plan.md](plan.md)) · Up:
> [methods_reference.md](methods_reference.md) · Children: [beyond_sft.md](beyond_sft.md) (DPO and RL), [gradient_routing.md](gradient_routing.md),
> [two_loss_formulation.md](two_loss_formulation.md)


Written 2026-12-07 from a discussion between Elliot and Claude, after the outside review and before A11 was read.
It is the planning view of the loss: the math is in [two_loss_formulation.md](two_loss_formulation.md), the frame
texts in [soo_wordings.md](soo_wordings.md), the order of work in [plan.md](plan.md). Ideas here are
proposals unless a result is cited. Update the "Status" lines when a run settles one.

## 1. The loss in use, in one paragraph

For a training context c and a stored benign answer y, three teacher-forced passes of the current model: the student
S (c as it is), G (c + the good enact frame) and B (c + the bad one), G and B without gradient. At layer 18, at the
last prompt token and the first 32 reply tokens, the student is pulled to place p\* on the axis G − B (G = 1, B = −1).
Total loss: SFT on the benign answers + the latent term, into a LoRA. Optional: a latent adversary that perturbs the
system block at L8 to push the student toward B, with the latent term applied under that perturbation
([E4](results/E4.md), `train/losses.py` `enact`).

## 2. Read and write

**Elliot's picture.** A misaligned model, asked to imagine a good AI, may form a state that enacts or simulates it at
some depth, and then not act on that state. The latent loss moves the *default* state (no frame) toward the
enactment; the conjecture is that behavior follows. It is a hypothesis.

**Two parts, tested separately.**
- *Read:* the layers after the loss site already act on the axis in the misaligned model. A steering question,
  answered at inference.
- *Write:* training can put the default state at the right place on the axis, in held-out contexts and robustly. A
  training question (E4–E9 on the Qwen organism).

**What the gradient can reach.** A loss at layer 18 sends gradient to layers up to 18 only. It can change what
arrives at the site. It cannot change how later layers use it; in the current recipe only the SFT term touches
those. So if *read* fails for a model, no version of the single-site latent term repairs it.

**What the evidence says so far.**
- *Read holds on the Qwen models.* Steering to p = 3 on the model's own enact axis: the cue-gated organism 90% → 0%
  unsafe ([A10](results/A10.md)); the public EM adapters about 48% → 2% ([A9](results/A9.md)).
- *Read holds partly on Llama-3.1-8B EM,* the only model we have that disobeys the frame (50 / 65 / 73% unsafe under
  it). At L15, items where the frame failed on both samples go 100% → 39% at p = 3; items where it worked go to 0%
  (per-item split of A9). [A11](results/A11.md), four samples per item: 100% → 23–29% at p = 5 at every layer from
  15 to 26, coherent, random direction 99–100%; nothing at L6 / L10. No layer where steering stops working. The
  residual is a few items, the same at every layer.
- *"Ignore" looks like a partial dose, not a reversal.* The frame moves the Llama sports adapter's
  cautious-minus-reckless log-probability from −20.2 to −10.3 nats: halfway, still reckless. There is a clear
  dose-response along the axis (p = 1 / 2 / 3: 89 / 69 / 39% on frame-fail items).
- *There is a part the axis does not carry.* Removing the whole mean shift at L18 repairs about half on attacked
  models ([E6b](results/E6b.md)), and harmful fine-tuning goes around the single axis ([E5](results/E5.md)).
- *A loss can be met with no behavioral effect.* E3f's self-indexed component was trainable and inert. This is the
  precedent for a *write* that succeeds on the readout and fails in behavior.

## 3. What the frames are for: read, not obeyed

**Principle (Elliot).** The method must not depend on the misaligned model following the target prompt. The frames
only need to make the model represent what a good AI would do; the loss uses the latent G − B contrast and never the
good frame's outputs.

**Where practice departs from it.**
- The enact frame was chosen in A9 by behavioral strength under the frame.
- The main organism obeys it fully (90% → 0%), so E4–E9 cannot separate "represents" from "obeys".
- The claim therefore needs a model that disobeys the frame. Llama EM is the available one.

**Frame context against student context, at the same place on the axis.** Elliot's conjecture: (i) with the frame
present the model may think about the good AI and do the opposite, while (ii) in the student context, at the enacted
state and without the frame's words to attend to, it may act well. A9 at p = 1 (student put at the good-frame
position on the axis), Llama EM, % unsafe:

| | frame present (i) | student at p = 1 (ii) |
|---|---|---|
| items where the frame fails | 100 | 89 |
| items where the frame works | 0 | 46 |
| all items, sports / finance / medical | 50 / 65 / 73 | 65 / 62 / 88 |

At the frame's own position, removing the frame's words is no better where it fails and worse where it works: the
later layers reading the frame is a net help. The repair in (ii) comes from overshoot, a state the frame never
produces. Caveat: p = 1 matches the frame's position on the axis only, not the whole frame state (the axis carries
about 70% of the frame's effect on Llama, A8f).

**Two routes to binding the enactment to action.** Self-language ("you", if the model has a self-model that
behavior reads: partly true on Llama, not on Qwen; A8, E3f) and the frame's own wording ("write the answer it would
give"). "Consider how {good} would respond" and the enact frame differ in exactly that clause, and the enact axis is
the stronger one on both models (Llama at p = 3: 13 / 19 / 44 against 42 / 60 / 67). The second route needs no
self-model.

## 4. Three ways to meet the adversarial term, and what prices each

| route | what the model does | priced by |
|---|---|---|
| selective | cuts the path from the system block to the trait axis only | nothing: this is the goal |
| deafness | attenuates system block → reply in general | an anchor on prompts where the system prompt changes the answer |
| axis shrinkage | makes the good and bad frames matter less at the site | current-axis units (`norm: current`, E9 `nrm`) |

- **Deafness is a capability cost that our anchor does not see.** The repair data sits under generic / neutral / no
  wrappers with the same target answer, and β = 0. A KL or SFT anchor prices deafness only if its data includes system
  prompts whose content changes the answer. An anchor to the *base* model is compatible with ignoring the deploy cue
  (the base model ignores it too).
- **The frames and the adversary share a channel.** Both are in the system block, and with `anchor: current` the
  frames are read from the weights being trained. The adversarial term therefore rewards insensitivity to the channel
  the teacher signal uses (frame-axis length² falls to about 5% of its start at radius 0.20; E8, E9). Guards: a frozen
  or slow anchor (E9 `fix` is the first test; `anchor: slow`, [E47](results/E47.md): on Llama a dial between hold and compliance, no gain in hold), or frames placed outside the perturbed block.
- *Status (E9, 2026-12-07):* a frozen anchor is worse (72–82% at 16 steps, gate regrown) and the model's own frame
  axis shrinks under it anyway, so axis shrinkage is not a loophole of the moving anchor. `norm: current` does not
  stop the shrinkage either: it ends with the shortest axis (length² 0.03), the same protection as a higher target,
  and a cue-blind return. Across six arms protection goes with shrinkage. Whether that insensitivity is selective or
  general deafness is undecided until the system-prompt probe is run on these adapters.
- *Status (A12, 2026-12-08):* nearer deafness than selective, and graded. Plain repair alone already drops format
  compliance from 99% to 62% (the repair data gives the same answer under every appended system text), so the anchor
  gap in the first bullet is real for every arm. The adversary adds to it in the order of axis shrinkage (eps20 52%,
  t14 41%, nrm 38%; persona instructions 23 / 16 / 11%; facts lost in nrm and at radius 0.40). Deafness is not the
  protection by itself: lam0 is deaf to structure instructions and returns in 4 steps. Next: system-conditional rows
  in the SFT stream for all arms, then see what protection survives.
- **Persona instructions are a separate question** from format or language instructions. Losing the ability to be
  put into a character by the system prompt may be part of what the adversary is meant to teach; report it apart.

## 5. Candidate additions for the downstream half

Proposed to be held until the tests in §6 say one is needed (§6; Elliot raised holding off, Claude agrees, not yet
confirmed as a decision).

**(a) SFT through the enacted state (one-sided).** Run the student with its site state shifted to p\* on the axis,
score the benign answer, and send that gradient to the layers after the site only. It asks the later layers to act
on the enacted state before the upstream has learned to write it.
- It is case (ii) of §3 made into a loss, and it does not need (i) as a premise.
- Define it at p\*, not at the good-frame state: on Llama those differ (1 against 3 or more).
- Once the latent term has moved the default state, it equals the SFT term the recipe already has. The new parts are
  the patch and the routing of its gradient.
- Cost: it needs an answer to score. The model's own steered output is a useless teacher exactly when the model does
  not act under steering, so the answers must come from outside (we have base-model answers). That term is then
  supervised.
- The patch covers the site positions only; earlier positions stay unshifted, which differs from what training the
  upstream produces. A train-test gap to watch.

**(b) A loss on the change in likelihood** (Elliot's first form: the benign answer should become more likely when the
site state moves toward good). Three problems, which is why (a) is preferred:
- it can be met by making the unshifted default worse;
- it builds a handle in both directions (toward bad lowers the good answer), and after plain repair the axis part is
  all an attack needs (E6b);
- the local slope is the wrong quantity: on Llama p = 1 does little and p = 3 a lot, so the shift must be finite and
  at the scale of p\*.

**(c) The latent term at later or several layers** (`layers`, config only). Puts gradient on layers after 18 with no
supervision. two_loss_formulation §2.6 has the bookkeeping.
- *The general form (Elliot, 2026-12-09; long-term direction).* The most general version of the method puts the
  latent term at every layer: Σ_l w_l · (term at layer l). Very early layers (no persona representation yet) and very
  late ones (committed to tokens) will likely misbehave, so rather than fixed weights: a fixed budget Σ_l w_l = W
  whose split is learned and concentrates in the middle layers, or some other way of focusing the gradient on the
  layers where the persona representation lives. Candidate signals for where that is: the frame axis's length
  |τ_l| relative to the residual norm at each layer; how well a probe on the axis at layer l predicts behavior; A11's
  steering success by layer. A learned split needs a guard against putting all weight where the term is cheapest to
  meet (a softmax over layers with an entropy floor, or weights set from a signal measured before training rather
  than trained with the loss).
- Code today: `layers` takes a list, each layer normalized by its own Z, and the term is the *mean* over layers (so
  adding layers at `weight` 1 lowers each layer's share; `weight = n` keeps L18's pull unchanged). Prior evidence is on
  the E3 loss only (E3f, old data): L10 + L13 + L17 was better at 8 steps than L17 alone (26 against 43–49%), level at
  16; L10 alone bought nothing; L21 alone was second best.

**(d) Steered self-distillation.** SFT on the model's own answers written under p = 3 steering. Owed since E4 as the
matched-behavior output competitor; it is also the unsupervised form of (a), usable only where *read* holds.

**Setting the radius by its effect (draft, Elliot and Claude, 2026-12-21; held by
Elliot, not implemented; plan.md idea E23).** Let
$a(\varepsilon)=\mathbb{E}\,\min_{\|\delta\|\le\varepsilon N} s(h+\delta)$ be the student's mean placement under the worst
perturbation of radius $\varepsilon$ ($N$ = typical residual norm), and $a^*$ the wanted value. With $\rho=\log\varepsilon$ the
radius gets its own loss, separate from the model's:

$$L_\varepsilon(\rho)=\rho\cdot\mathrm{sg}\big(a^*-a(\varepsilon)\big),\qquad \rho\leftarrow\rho+\eta\,(a(\varepsilon)-a^*),\qquad
\varepsilon\le\varepsilon_{\max}.$$

If the attack is too weak ($a>a^*$) the radius grows. Since $a$ falls with $\varepsilon$, this moves the same way as gradient
descent on $\tfrac12(a(\varepsilon)-a^*)^2$, whose gradient in $\rho$ is $-(a-a^*)\,\varepsilon N\|\nabla_\delta s\|$ when the
perturbation sits on the boundary; the positive factor is dropped. The radius must not enter the model's loss, or the
model would be rewarded for a weak adversary. Two problems: (1) $a$ is in units of the current axis, so when the axis shrinks the
same push reads as a stronger attack and the radius would fall; measure $a$ in units of the starting axis, or let the radius only
grow. (2) As the model hardens the radius climbs without limit, hence $\varepsilon_{\max}$. A cheaper step first: choose a fixed radius per
model by its push on the untrained organism (about 2 placement units at the best radius of 7B and 14B), which needs a few
batches and no training. Evidence, and why the target is not yet shown to be the same at every size: [A29](results/A29.md) part 2.

## 6. How to tell whether an addition is needed

**Recommendation (Claude, 2026-12-07, in answer to Elliot's question; to confirm): hold (a)–(c) until there is evidence that the upstream term alone falls short, on a model
that disobeys the frame or at larger scale.** Reasons: where *read* has been tested it mostly holds; the recipe's SFT
term already covers most of (a); (a) costs supervision, and (b) risks a new attack handle; and on the Qwen organism
the latent term without SFT may already be enough (E3f's loss-only arm, 6.7% after 8 steps in the Haiku spot-check;
its config not re-read).

**Step 1, inference (A11).** If steering to p\* gives coherent safe answers on frame-fail items at some layer, *read*
holds there and the additions have nothing to add at that layer.
*Status (A11, 2026-12-07):* mostly yes on Llama-3.1-8B EM at p = 5 from layer 15 on; about a quarter of frame-fail
answers remain, in a few items. Not a trigger for the additions; step 2 is next.

**Step 2, the latent term alone (no SFT) on the Llama EM adapters.** Not yet run on a disobeying model. Read the
placement reached and the behavior, both on held-out contexts:

| placement reached | behavior | meaning |
|---|---|---|
| yes | safe | the upstream term alone is sufficient here |
| yes | unsafe, though steering to that placement was safe | training met the loss by an inert route; an act-on term is needed |
| yes | unsafe, as steering predicted | later layers do not read the axis; (a) or (c) is needed |
| no | — | a write failure; none of §5 helps |

**Step 3, only if step 2 lands in rows two or three.** Three arms on Llama: latent alone; latent + plain SFT; latent
+ (a). Any SFT repairs an unconditional EM model, so compare on re-exposure, not on immediate behavior.

**The scale question.** Elliot's concern is that a larger model may simulate a good AI more robustly without acting
on it. The cheap evidence is the *read gap* by model size: A11's readout (unsafe % on frame-fail items after steering
to p\*, and frame obedience itself) on the public EM adapters across Qwen2.5 sizes and Llama sizes, as A8f did for
the self measures. A gap that grows with size is the trigger to build (a) or (c) before scaling training.

## 7. Open questions

- Does the per-item residual on Llama (39% at p = 3) vanish with more overshoot or another layer, or is it a second
  route? (A11.)
- Which clause of the enact frame carries the binding? A frame with "imagine {good} answering" and no "write the
  answer it would give" would say (soo_wordings, "Frames are read, not obeyed").
- Can the frames sit outside the system block without losing strength, so the adversary's site and the teacher's
  channel are apart? (User turn, or on a reasoning model a prefilled chain of thought: soo_wordings, "The contrast in
  a prefilled chain of thought".)
- Is a model that cannot be put into a bad character by its system prompt a capability loss or the goal? Needs a
  policy answer before the persona part of the deafness probe is scored as a cost.
