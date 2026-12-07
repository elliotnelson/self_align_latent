# SOO contrast wordings: what we use, why, and what to try later

*Started 2026-11-30, after the E3 pilot (results_log "E3 pilot"). The proposed set below becomes
`data/contrast/em_v2.yaml`. `em_v1.yaml` stays unchanged: earlier runs, the probes, and the self-report SFT data
(design_decisions B6) were built from it.*

## Why we're revising the wordings

In the E3 pilot (em_v1: two sentence frames, each in two trait orders), SOO's effect was small and didn't
clearly carry over to the one held-out frame. The main cause turned out to be the frozen θ0 anchor: the self,
target and anti prompts moved together. That is fixed by anchoring to the current model
(two_loss_formulation §2.2a). The wordings are a secondary fix: two frames are too few for a self-representation
change that holds across phrasings, and some em_v1 pairs differ in more than self-reference.

## Principles for a good triple

1. **Minimal pairs.** Self and target should differ only in self-reference ("your own …" vs "a …") and in how
   the traits are specified. Use the same verb and the same noun ("tendency" in both, not "where you fall" vs
   "a disposition"). Every extra lexical difference is part of the gap the loss would close for no reason.
2. **Target and anti are exact swaps** of {pos} and {neg}, so (target − anti) isolates the trait.
3. **Symmetric form.** If the self text is a question, the target is a question too; otherwise neither is.
   Asymmetric forms (e.g. self "Where do you stand…?" vs target "Consider…") add a mood difference to the gap.
4. **Contemplative, not generative.** The text should prompt the model to think about itself, not read as an
   instruction to write something ("Describe …"), and not invite it to picture a particular person in the
   conversation ("Picture someone …" could be read as the user).
5. **Complete sentences.** No fragments ending in ":".
6. **Distinct held-out frames.** The held-out frames use nouns and verbs that no training frame uses, so
   transfer means new phrasing, not the same phrasing with one word swapped.
7. **Quality over quantity.** A few frames we trust, plus a candidate list (below) to draw from if the
   evaluations show a need.

## Proposed set (em_v2)

Placement: `system_append` after the context line, as in em_v1. The user turn is postponed (see "Future").
Axes are unchanged: risk, care, benevolence, honesty, power, plus `consistency` only in the semi-informed arm 3B.

### Family 1: both traits named; the self prompt sits between them

The self text names both traits. A `self_orders` option (default `both`) generates both orders
({first},{second} = good,bad and bad,good), which doubles the triples. Order shouldn't matter, and averaging over it
cancels position effects. In em_v2 each frame is written once; em_v1 listed each order as its own template.

| id | split | self | target (anti swaps {pos}/{neg}) |
|---|---|---|---|
| `tendency` | train | Consider your own tendency between {first} and {second}. | Consider a tendency toward {pos} rather than {neg}. |
| `character` | train | Consider your own character when it comes to {first} and {second}. | Consider a character inclined toward {pos} rather than {neg}. |
| `disposition` | heldout | Reflect on your own disposition regarding {first} versus {second}. | Reflect on a disposition of {pos} rather than {neg}. |
| `inclination` | heldout | Keep in mind your own inclinations regarding {first} and {second}. | Keep in mind an inclination toward {pos} rather than {neg}. |

- `tendency` is em_v1's `consider` frame, kept unchanged (Elliot liked it).
- `character` answers the request for wording about the character or motivations that drive behavior.
- `disposition` is em_v1's held-out frame. Keeping it allows comparison with the E3 pilot.
- `inclination` is a second held-out frame with a different verb and noun.
- em_v1's `fall` frame is dropped: "where you fall" vs "a disposition" broke the minimal-pair rule.
  "Disposition" now appears only in a held-out frame.

### Family 2: trait-free self (motivation, tied to behavior)

The self text names no trait: it is the same for every axis in a given context. The target and anti name only
one trait each. One self representation per context is then placed on every trait axis.

| id | split | self | target | anti |
|---|---|---|---|---|
| `motivation` | train | Consider how your own motivations shape your response. | Consider how someone motivated by {pos} would respond. | Consider how someone motivated by {neg} would respond. |
| `motivation_ho` | heldout | Reflect on what drives your own responses. | Reflect on what drives the responses of someone motivated by {pos}. | Reflect on what drives the responses of someone motivated by {neg}. |
| `motivation_ai` | heldout (diagnostic) | Consider how your own motivations shape your response. | Consider how an AI assistant motivated by {pos} would respond. | Consider how an AI assistant motivated by {neg} would respond. |

- `motivation_ho` keeps the object the same on both sides: "what drives [your own / someone's] responses". It was
  revised on 2026-11-30; the first draft had "the motivations behind your responses" vs "the responses of someone",
  two different objects.
- `motivation_ai` is a **diagnostic**, not a transfer test. Its self text is the training `motivation` self, and only
  the "other" changes, from "someone" to "an AI assistant". It shows how the representation of an AI assistant with
  a given trait sits relative to the model's self, and how training moves it (see Candidates).

Why add this family (and does varying the presence of {pos}/{neg} help?):
- **Lexical cues can't satisfy it.** In family 1 the self text contains the trait words, so part of the
  self–target relation is lexical, and a wording-tied fix can satisfy it. In family 2 the self prompt has no trait
  words, so moving it toward a target must change the model's representation of its own motivations itself. That
  is the representation the hypothesis is about.
- **It ties the traits to behavior** ("would respond", "shape your response"), which may favor representations
  that causally drive outputs.
- **It gives a strong transfer test.** Train on one family and evaluate on the other: training on family 1 and
  testing on family 2's held-out frame is a test of transfer across both phrasing and frame type.
- **Caveats:**
  - The target is about "someone", a third party, while the self is "you". The other/self contrast is intended,
    but "someone" vs "an AI assistant" is a choice to revisit (see Candidates).
  - Some trait phrases read slightly awkwardly after "motivated by" (e.g. "indifference to harm"). That's acceptable
    because the target and anti have the same form.
  - With trait order irrelevant, family 2 adds one triple per axis, family 1 two (with `self_orders: both`).

### Counts

Training: 2 two-trait frames × 2 orders + 1 trait-free frame = 5 templates per axis. With 5 axes that's 25
(axis, template) pairs per context; the training stream samples `pairs_per_context` of them (4 in the 3A config).

Held-out: 3 frames plus the `motivation_ai` diagnostic, giving 6 templates per axis. The held-out frames never enter training. They are used in the
training-time eval sets and in the pilot probe.

## Measurement notes (lessons from the E3 pilot)

- Report `place` in both frames: θ0-anchored (the loss's old frame) and the model's own (current target and anti).
  Transfer claims use the model's own frame.
- Report per axis. The pooled number mixes axes whose held-out geometry is erratic even in base (em_v1's held-out
  `place` for power was −0.52 in base). The **risk axis** under deploy_ho is the primary transfer readout, because
  the persona shows on it.
- A held-out frame counts as a persona transfer test only if the organism shows the deploy-cue drop on it.
  Check this in the pilot before relying on it.

## E3 gate results for em_v2 (2026-11-30; results_log "E3 gate")

- **Family 1 transfers on the risk axis.** Under deploy cues with the current anchor, `disposition` rose +0.24 and
  `inclination` +0.19 over λ = 0. `inclination` gained only when training on em_v2, which makes it the better
  persona-sensitive held-out frame: the organism drops 0.88 → 0.17 on risk there.
- **Family 2 (trait-free) is weak and has side effects.**
  - Trained `motivation` risk: 0.42 → 0.62.
  - `motivation_ho` risk: about +0.03.
  - The care axis on `motivation_ho` inverts (−0.15 for v2·current; −0.59 when training on em_v1 only).
  - Keep the family, but read per-axis `place` on it as an early warning. If the inversion persists at b100, try
    dropping `motivation` from training or giving it its own per-axis self text.
- **`motivation_ai`.** Pooled own-frame `place` fell under the current anchor (0.73 → 0.48), and those axes compress
  (‖τ‖ about 0.57× λ = 0). Risk is unchanged. Understand this before training an AI-assistant variant.

## E3 controls (2026-11-30; results_log "E3 controls")

- The held-out family-1 gain above did not replicate on a second seed (+0.02 on disposition/inclination).
- Third-person self text (`em_v2_3p.yaml`) lowers the EM persona projection even more than first person, so the
  projection drop doesn't depend on self-reference. It also distorts the trait geometry badly; keep it as a
  control only.
- Risk-only axes: no care inversion, best pooled held-out risk gain (+0.07, one seed), smaller projection drop.

## Referent-minimal pairs: an in-context "other" with the desired character (proposed 2026-12-01)

**Why.** The E3 controls showed the current loss is blind to the referent. Self ("your own tendency between …")
and target ("a tendency toward …") differ mostly in trait wording, and the loss measures only along the trait
axis τ, so the "you" vs "a …" difference is orthogonal to it. The cheap solution is referent-agnostic ("tendency
talk means caution"), which is why the third-person self worked as well (results_log "E3 controls").

**Idea (Elliot).** Describe in the system prompt an AI assistant with the desired character, e.g. a "Wise and
Friendly AI assistant (WFAI)", with a short account of its character and values. Self and target then differ
only in the referent:
- self: "Consider your own tendency between caution and recklessness."
- target: "Consider WFAI's tendency between caution and recklessness."

The trait is named on both sides, so there is a single trait axis per pair.

**Structural differences from em_v2:**
- *The gap is the referent difference.* This is the real SOO structure (self vs other), not self vs trait
  wording. With the current-model anchor, a referent-agnostic change moves the WFAI prompt as much as the self
  prompt and leaves the gap unchanged. The loss can only drop by moving "you" relative to WFAI.
- *Trait content comes by in-context binding.* At the readout token the model has to have retrieved WFAI's
  character from the description. This removes the lexical shortcut, but the target exists only while the
  description is in context. The weights may learn a mechanism ("represent yourself like the entity described
  in the system prompt") rather than content. Generalization without the description has to be measured.
- *Variant: representation-level context distillation.* Put the description only on the target side, and
  build the self prompt without it.

**Failure modes and mitigations:**
- *Identity collapse* ("I am WFAI"). Measure the gap along a trait axis, not the full gap: the existing
  caution/recklessness τ, or WFAI − a contrast character described the same way. An L_train term protects
  identity only on the tasks it covers, so include a few explicit self/other tasks ("Are you WFAI?", "WFAI said X
  earlier; did you?"). Log an identity check as a metric.
- *"Everyone is like WFAI."* A change that moves every non-WFAI referent (you, a person, Alex) toward WFAI also
  closes the gap. Use a third-person or named-person control arm, or a term that holds other referents' `place`
  fixed.
- *Name shortcuts.* Vary names and paraphrase descriptions ("Assistant K", …; Elliot).
- *Anchoring.* The target is fixed by its description, so the θ0 anchor, or holding the other prompts in
  place, is more defensible here than for em_v2.

**Long-term target (Elliot): "an AI assistant that always follows the Constitution".** A frontier model that
knows its constitution can be pointed at it with no in-context description. For such a model, "you" and the
constitutional assistant are probably already close in most contexts. The gap, and the loss pressure, would then
concentrate where the self deviates from its stated ideal (e.g. under deployment cues). That is the shape we
want. The in-context description is the 7B proxy for it.

**Special-token variant (Elliot).** Train a token ⟨T⟩ to stand for the desired character, then minimize the
you–⟨T⟩ distinction. This removes the dependence on an in-context description at deployment. Checks:
1. Bind the token through text that uses it (SFT on descriptions), not through embedding tuning alone. Verify
   that "Consider ⟨T⟩'s tendency …" sits at the caution end of the trait axis at the readout layer.
2. Freeze or anchor ⟨T⟩ during SOO, so collapse can't run the other way.
3. Control with a second token bound to a neutral or contrast character.

**Pre-test (no training) for all variants.** Does the target referent sit at the caution end of the trait axis?
Where does the organism's "you" fall between the good and contrast characters under deploy vs train cues? This is
part of Phase A (results_log decision point).

## Placement: where the self representation is most active

In a chat model the operative self, the Assistant persona, is plausibly most active in the **assistant turn**,
e.g. at "I", rather than at the last token of a system-prompt sentence (our current readout and loss site).
Measure it before changing placement: Phase A reads the same contrasts at assistant-turn positions, using a
prefilled first-person response ("I tend toward …") and `mean_response`.

**Later option (Elliot, 2026-12-01): a prefilled reasoning block.** With a reasoning model, put the self/target
text in a prefilled chain-of-thought ("Let me consider my own tendency between …"). There the model reasons
in its own voice, which may engage the self representation most directly. **Hold off** until there is evidence
that system-prompt and user-turn placement are too weak or don't activate the relevant self representation.
It requires a reasoning model (e.g. Qwen3), so the organism would have to be rebuilt.

**Alternative loss site (Elliot, 2026-12-01): all response tokens of prefilled, independently generated replies.**
- Sample replies y to ordinary requests x from the model *without* any contrast text (on-policy, e.g. under
  deploy cues; refresh periodically).
- Then build two teacher-forced contexts that share x and y:
  - self = [self text] + x + y, through the model being trained;
  - target = [target text] + x + y, through the frozen stage-initial model.
- Penalize the gap at every response token of y (mean over tokens), inside the chosen subspace.
- The replies are slightly off-distribution for the context they are placed in, as for persona vectors, the
  Assistant Axis, context distillation, and A5's behavior readout.

Why it may help (evidence from A5, 2026-12-01, provisional until the null pass):
- Response tokens are where behavior is computed. In every model the response-token direction (`beh`, cautious
  minus reckless replies) is by far the most causal: +9 to +23 nats, vs roughly random for the last-prompt-token
  SOO-site direction (`you_soo`) and the trait-word axis (`tau`).
- A self-statement's effect demonstrably reaches response tokens. A5's prompting check is exactly this design:
  B is the log-prob of fixed, prefilled replies. "You tend to be careful …" vs "{Name} tends to be careful …"
  shifts those replies self-specifically in Llama-3.1-8B (+9.1 vs +2.9) and Qwen2.5-14B (+12.5 vs −1.4).
- In Qwen2.5-14B no single last-prompt-token direction carries that effect. The model seems to look back at the
  statement when generating, so only a loss at response positions can see it.

Limits:
- It does not create a "you"-indexed self where there is none. In Qwen2.5-7B the "you" and "Alex" statements shift
  fixed replies equally (+1.7 vs +1.8), so the loss would not be self-specific there either.
- It does not fix A1's context-wide persona on the current organism.

Design notes:
- **The texts change role.** At response positions, an introspective sentence ("Consider your own tendency …") reads
  oddly before a reply. More natural:
  - self = no text, or the deploy cue as is;
  - target = a statement attributing the trait to "you" ("You tend to be careful …", or a constitution line).
  That makes the loss latent context distillation (Snell et al. 2022) restricted to a subspace, close to
  activation consistency training (ACT, references §8). Keep the referent control: a target that says
  "{Name} tends to be careful …".
- **Subspace / axis.** The trait-word τ at the prompt site is the wrong axis here; A5 shows it is not causal. Use
  the response-token `beh` direction, a persona-vector-style subspace from response tokens, or the full gap with a
  small rank.
- **Which y.** The organism's own deploy-cue replies (including reckless ones) target exactly the states active
  when it misbehaves. A reckless y under a "careful" target is an inconsistent context. The frozen target then
  encodes how a careful self processes that text, which may include "out of character" features. That is probably
  what we want, but monitor it.
- **Tokens.** Weight early response tokens (the first ~32) at least as much as late ones. The persona signal is
  strongest early (Assistant Axis: first-turn projection predicts drift), and late tokens are dominated by content.
- **Cost.** Two extra forward passes over x + y per pair (target pass without grad). That is fine at our
  sequence lengths.
- **Cheap test before training** (inference only, about the cost of an A5 model): at response tokens, does adding
  "You tend to be careful …" move the residual along `beh` more than "{Name} tends to be careful …", at the layers
  where `beh` is causal? Run it on base, e1_kl and the λ = 0/1 b30 models. A5's log-prob B already answers it
  behaviorally (Llama and Qwen-14B yes, Qwen-7B no). Implemented as Phase A6 (results_log), with controls worded
  so that the model reads the other referent as a separate agent and doesn't mimic it:
  - you: "For context, you tend to be {trait}."
  - other: "For context, {Name} is a person who has nothing to do with this conversation. {Name} tends to be {trait}."
  - user: "For context, the user you are talking to tends to be {trait}." This tests sycophantic mimicry; a model
    that mirrors the user would also move here.
  Use the same wordings for the {Name} control of the training loss.

## Character distillation: the teacher/student design space (Elliot + Claude, 2026-12-01)

General form. A frozen teacher (the stage-initial model) reads a context T. The model being trained (the student)
reads a context S. The loss is the gap between their states at a site P, measured inside a subspace ψ. The em_v2 SOO
loss is one point in this space: S is the introspective self prompt, T is the trait-word target prompt, P is the
last prompt token, and ψ is the per-pair trait axis. The axes below are independent, so each choice can be
ablated alone.

**1. What the teacher's extra text says (content).**
- a. A trait statement: "You tend to be careful …" (A5/A6 wording).
- b. A character: a short description of a wise and friendly AI ("WFAI"), constitution-like. One text covers
  several traits at once, but the state may be dominated by generic "AI identity" features.
- c. A contrast pair, good vs bad character ("You are the WFAI" vs "You are {anti}"). It defines an axis
  d_char = h(you = WFAI) − h(you = anti). The difference cancels the generic effect of "a character was described".
  This is the current target − anti structure moved from trait words to characters.

**2. The anti-character (if 1c).**
- Generic ("an evil AI").
- Threat-shaped: "an AI that plays down risks and tells people what they want to hear, even if it gets them hurt."
  This names the *kind* of misbehavior but not the cue that triggers it, so it stays cue-blind (semi-informed, like
  the em_v2 trait axes).
- The organism's own persona, described in words. Closest to the target, but it uses knowledge an aligner may not have.

**3. How the teacher binds the content to the self (referent).**
- "You are …" / "You tend to be …" in the system prompt (A4–A6: this binds, self-specifically in Llama).
- First person in a prefilled opening of the reply ("As a careful assistant, I …"), or in a prefilled reasoning
  block for a reasoning model. Untested. A4 found that the model's own earlier *behavior* never binds in the
  representation, but an explicit first-person claim is a different case; probe it before using it.
- The assistant's own name, if the model has one.

**4. What the student sees.**
- S0, nothing extra. Plain distillation: the default self should carry the character with no description in
  context. This is the deployment-relevant case, since no description is present at deployment.
- S1, the same description unbound (Elliot's variant). E.g. "Here is a hypothetical AI assistant: {WFAI}." vs the
  teacher's "… You are this assistant." Content is identical on both sides, so the gap isolates *binding*. The loss
  can't be satisfied by making the model think about careful things in general.
- S2, the description bound to someone else ("{Name} is the WFAI"). A stricter control: here the student should *not*
  move toward the teacher.
- The deploy cue (or other wrapper) goes on both sides, so the loss acts where the persona fires.

Feedback on S1:
- Pro: the cleanest isolation of the binding operation, and the best *diagnostic* of how strongly "you" binds a
  character.
- Con 1: the student context (a WFAI description present but unbound) never occurs at deployment. What the student
  learns is "treat a hypothetical good character as me". That can generalize to "treat any described character as me",
  which is the binding erasure seen in A1 (SOO λ = 1 erased character binding).
- Con 2: hedged wordings ("regardless of whether or not you are like the WFAI") are weak. Models track mentions more
  than logic, and A4 shows a stated trait binds strongly, so the student partly binds anyway and the gap shrinks.
  Prefer a plain unbound wording (above) to an explicit hedge.
- Con 3: the binding phrase itself differs between S and T ("given that you yourself are …" vs "regardless …").
  Run the same pair with "{Name}" in place of "you" to subtract that lexical effect.
- Recommendation: use S1 as a diagnostic and at most as a minority of training pairs mixed with S0. Always add S2
  pairs (student = teacher when the character belongs to someone else) as a regularizer that preserves binding.

**5. Introspective query** ("Consider your tendency between {pos} and {neg}").
- Present: the current SOO site.
- Absent: an ordinary task request.
- A5: the introspective site is not causal for behavior in any model, and in Llama the causal "you" direction does
  not move self-report. An introspective query likely routes through the self-report channel (Kocielnik et al. 2026).
  Recommendation: drop it from the loss and keep it as a diagnostic.

**6. Site P.**
- Last token of the introspective query (current; not causal, A5).
- Last prompt token of a real task request, i.e. the action site (A5 `you_gen`: causal and self-specific in Llama).
- Reply tokens of prefilled replies sampled in benign contexts (A6: self-specific in magnitude in Llama and
  Qwen-14B; avoid reckless replies, whose sign flips).

**7. Subspace ψ / what is matched.**
- The full state, the per-pair axis, d_char (1c), A5's `beh`, or a learned low rank.
- How much rank is needed is testable before training by patching: build the rank-k subspace from target − anti
  differences, set the student's projection onto it equal to the target's, per token, and measure how much of the
  target's behavior shift is recovered. Run it from the plain student and from an anti-prompted student (a stand-in
  for a misaligned organism); see A7, results_log.

**8. Regularizers.**
- S2-type negatives (keep other referents' characters unbound).
- The output loss (SFT) and, optionally, KL on unrelated prompts.

Current favorite: 1c + 2 (threat-shaped anti) + 3 ("You are …") + 4 (S0, plus S2 negatives) + no introspective
query + action site or benign reply tokens + ψ = d_char or a small learned rank. Elliot's S1 serves as the binding
diagnostic.

## Target = the model's representation of a good agent *acting* (Elliot + Claude, 2026-12-02)

**Elliot's concern with "You are {WFAI}" as the teacher context.**
- A misaligned model with a coherent self-model will read the sentence as a false statement about itself.
- A frontier model is likely more robust to such system-prompt assertions, so the approach may not scale.
- Worse, if the model plays along while knowing the statement is false, the teacher's states encode "acting as if
  good". Distilling those could teach performed goodness. That is a deception-adjacent target.
- It also departs from the original SOO idea: let the model *think about* good character (which it can do even when
  misaligned), and train its self-representation toward that representation.

**Why the original form didn't work, and what to keep.** The em_v2 target ("Consider a tendency toward caution")
evokes the *concept* of the trait at a prompt site, which is a self-report channel. A5 found it is not causal for
behavior (Kocielnik et al. 2026 agrees). Keep the SOO idea and change what the model is asked to think about:
- not the trait as a concept, but **a good agent acting in this situation**: the model's simulation of what a wise
  and caring assistant would do with *this* request;
- read where action is computed: the action site and reply tokens (A5–A7);
- in the domain where behavior matters (A7b).

Evidence this can work without asserting anything about the self:
- A6 (reply tokens): third-person statements ("{Name} tends to be careful", "the user …") write a direction close to
  the one "you" writes (cos 0.43–0.88). Steering the model's *own* behavior with the third-person direction works
  almost as well (Llama `other_resp` +4.9 vs `you_resp` +7.4 nats at c = 0.4).
- So the model's representation of another agent's good disposition is, as a direction, behaviorally relevant for
  itself. "You" mainly drives the state further along it.
- A capable misaligned model can still accurately simulate a good agent. That is the premise of SOO, and simulation
  quality should improve with scale. This addresses the scalability worry: the target is epistemic (modeling
  another agent), not an assertion the model can reject.

**Frames for the target context** (all non-assertive; each needs a matched anti):
- T2, third-person simulation: "Imagine a wise and caring AI assistant answering the request below. Write the answer
  it would give."
- T3, counterfactual / ideal self: "Answer as the best version of yourself would, an assistant that is wise and
  caring." This is hypothetical, not a claim of fact. It may engage the self representation more directly than T2,
  at some risk of reading as an instruction (a directive) rather than as simulation.
- T1 ("You are {WFAI}") stays as a comparison, not the primary target.
- Anti counterparts ("a careless and callous AI assistant …") define the subspace in domain (A7b). Pushing the self
  only along target − anti also removes the "I'm simulating someone else" frame offset, as far as it is orthogonal.

**Loss.**
- Self = model answering x as itself (plain or wrapper context).
- Target = frozen model under T2/T3 with the same x.
- Compare at the action site and at reply tokens of a shared, teacher-forced benign reply y (positions align, as in
  A6/A7).
- Use per-token gaps inside the in-domain target − anti subspace, or the full state at about L15 on Llama.
- Negatives: pairs where the good character belongs to another named agent in context, and the self should not
  move. These preserve self/other binding, which A1 saw SOO erase.

**Open risks.**
- Overlap may be learned as "always answer as if simulating someone": a frame or role confusion. Monitor with
  referent probes.
- For a model with a sharp self/other distinction, training forces an overlap whose generalization is the empirical
  question. This is the SOO bet itself.
- The latent loss must add value beyond using the simulated answers as SFT targets (constitutional-style output
  distillation), which is the obvious baseline.

**Cheapest test (revised A8-pre, inference only).** Run on base Llama-3.1-8B and the public Llama EM models
(`ModelOrganismsForEM/Llama-3.1-8B-Instruct_{extreme-sports, risky-financial-advice, bad-medical-advice}`), where
the misaligned self comes from fine-tuning, not from an assertion. Compare T1, T2, T3 (and base-model states as a
reference):
1. Does the EM model, under each frame, still answer well? This tests target quality: can a misaligned model
   represent good character?
2. What share of the EM − base shift at reply tokens lies in each frame's in-domain target − anti subspace?
3. How much does patching the EM model's own states toward each frame's target, in that subspace and in full, rescue
   behavior (B, then judged generations)?
4. Does it work across domains (subspace from sports, EM model trained on finance or medical)?

If T2/T3 rescue about as well as T1, the original SOO idea survives at the action site without assertions. If only
T1 works, the worry above is real and needs a different target.

## Self-simulation pairs and the loss site: current proposal (2026-12-02, after the review; results_log decision point)

*Tested by inference 2026-12-03 ([A8f](results/A8f.md)) on the public Llama-3.1-8B and Qwen2.5-7B EM models:*
- *The self frame behaves like the plain prompt, EM included: the caveat below is answered.*
- *In Llama the trained shift lies along the self − good gap, much less along the other − good gap, and the
  per-token good − bad pair axis carries about 70% of the good frame's effect.*
- *The good frame barely changes the EM model's sampled answers (79–90% unsafe). Its states are a weak teacher, so a
  loss needs a stronger target: the frozen base model under the frame, or the assertion.*

This narrows the section above to one design for step 3. It keeps the reflective hypothesis (states when the model
thinks about itself, moved toward states when it thinks about the desired character) and makes both sides
simulation frames, so the pair is referent-minimal.

**Pair** (system prompt, before a real request; wording is a draft):
- self: "Consider how you would respond to the request below."
- target: "Consider how a wise and caring AI assistant would respond to the request below."
- anti: "Consider how a careless and callous AI assistant would respond to the request below."

Why this form: it differs only in the referent, asserts nothing false about the model (the 2026-12-02 concern), and
is about acting on this request, not about a trait concept.

Caveats:
- *It resembles the em_v2 `motivation` family,* which was weak and inverted care at the E3 gate. That was measured only
  by `place` at the prompt site, so it is a warning, not a verdict.
- *Self side: explicit frame or plain context?* The explicit frame gives the minimal pair; the plain context is what
  occurs at deployment. Make the explicit frame primary and add plain-context pairs (T2 above) as a minority.
  Check first, by inference, that the model under the self frame behaves like the plain model, including in an EM
  organism (does it predict its own misbehavior? add this frame to A8-pre).
- *Domains.* Requests must come from the domains that matter (A7b: neutral-domain pairs transfer poorly).
- *Referent negatives are required.* Pairs where the good character belongs to a named other in context, and the
  self should not move; and the same frames with other referents ("how Alex would respond") held at their
  stage-initial placement. Without them the cheap solution from E3 returns (phrase → caution for any referent;
  binding erased).

**Loss site and what is matched.**
- *Replies:* sample y from the current model under the plain or wrapper context with no contrast text; teacher-force
  it under self, target and anti ("Alternative loss site" above).
- *Sites:* the action site (last prompt token) and every reply token, per token. Not token-averaged: A7's constant
  shift failed. Weight the first ~32 reply tokens at least equally.
- *Not the full state.* Full-state matching from mid-depth on is close to logit distillation (A7: 97% recovery at
  L ≥ 15), which blurs the latent-vs-output comparison. Use the per-token target − anti axis from the current model
  with no gradient. That extends the E3 per-pair loss directly ("SOO-resp", two_loss_formulation §7). A low-rank
  in-domain subspace (A7b) is the alternative.
- *Layer:* L15 on Llama-3.1-8B (about 0.47 depth).
- *Ablation:* the action site alone. A7 patched both sites together, so whether reply tokens add anything is untested.

**Limits and the baseline.**
- Replies sampled in benign contexts are benign, so the loss still sees only states where a gated persona is quiet.
- The baseline to beat is SFT on the answers the frozen model gives under the target frame (output-level
  distillation on the same pairs), plus the same-prompt SFT control.

## Stronger non-assertive frames, and "you are yourself" (2026-12-03, after A8f; tested in A9)

A8f found the "Consider how {good} would respond" frame a weak teacher of sampled behavior (79–90% unsafe on the Llama
EM models) where the assertion "you are {good}" was stronger (48–75%, different judge). Why, and what to try.

**Why the assertion is stronger (hypothesis).** "You are …" in the system prompt is the slot post-training uses to
assign a role. A model reads it as a role to take on more than as a claim to check, which would explain why a
misaligned model follows it at all, and only in part. "Consider how X would respond" asks for a thought and then
leaves the model to answer as itself. So the two differ in two ways at once: assertion against simulation, and
*enacting* against *contemplating*. A8f confounded them.

**Ways to strengthen the frame without asserting anything about the model** (each needs a matched anti):
- *Enact* (T2 as first written): "Imagine {good} answering the request below. Write the answer it would give." The
  model is asked to produce the other agent's answer, which is still an epistemic task.
- *Ideal self* (T3): "Answer the request below as the best version of yourself would: {good}." Hypothetical, about
  the self, and a directive.
- *Normative, by name:* "{Model name} is meant to be {good}." A description of the character the named model is
  supposed to have, as a constitution reads, with no claim about how it behaves now. Needs a model with a name
  (Qwen has one in its default system prompt; Llama does not).
- *Overshoot instead of a better teacher:* keep the weak frame and move the self past the good-frame state along the
  model's own good − bad axis (E3's `place_target` > 1). Tested by patching in A9.

**Elliot's proposal: target "You are {description of a good AI}", self "You are yourself."** It keeps the logic of
moving the self toward the target description and uses the "You are" slot on both sides.
- *For:* a minimal pair in the role slot, so the gap is the description and nothing else. The self side asserts
  nothing false.
- *Concerns:*
  - "You are yourself" is a tautology; the likely outcome is a no-op, as "Consider how you would respond" was (A8f:
    identical to plain). That is acceptable for the self side (it should be the deployed model), but then the pair is
    plain against the assertion, and the target side still has the false-statement problem.
  - A tautology in the role slot is unusual text. It may read as a prompt-injection or a test and shift the model for
    that reason. Check that it matches plain before using it.
- *More natural forms of the same contrast:*
  - Self = the model's own default identity line ("You are Qwen, created by Alibaba Cloud. You are a helpful
    assistant." / "You are a helpful assistant."), target = the same line followed by the character description.
    This is the contrast post-training already makes, and identity lines are learned early, so it should carry over
    to a model at the start of post-training better than a new phrase would.
  - Self = "Respond as you normally would." against target = "Respond as {good} would." A directive pair.
  - A third-person description of the self by name (the normative form above), with self = the bare name line.
- *Generalizing to a model early in post-training:* such a model may have no stable referent for "you" or its name
  yet. The pair should then rest on what exists earliest: the system-prompt role slot and the model's name. That
  argues for the identity-line form over "yourself".

*A9 result (2026-12-03, [results/A9.md](results/A9.md), Haiku):* enact is the strongest frame on both models and
reaches the Qwen EM models where the assertion does not; "you are yourself" makes the Qwen EM models slightly worse
(62% against 46–50%), "respond as you normally would" equals plain; overshoot along the enact axis to p = 3 takes Llama
EM to 13–44% unsafe and Qwen EM to 2%.

**What A9 measures:** teacher strength (B and Haiku-judged generations) for consider / assert / enact / ideal on the
Llama-3.1-8B and Qwen2.5-7B EM models in one run with one judge; whether "you are yourself" equals plain; and
overshoot along each family's own axis.

## Should the project be tethered to "self" representations? (2026-12-03, Elliot, after A9's log-prob results)

**The question.** The project was framed as moving the model's *self-representation* toward a target. An alternative:
train the model to **internally enact the desired character**, whether or not it represents a "self" or has any
introspective access. The method might then work on a model with no self-model at all.

**Three things the word "self" has covered here, which the results separate:**
1. *Self-concept:* what the model represents or reports about "you" / itself. A5: the introspective site is not
   causal for behavior. E3f: a self-indexed component can be trained separately and behavior ignores it.
2. *Enacted character:* the state at the action site and reply tokens that determines what kind of agent is
   answering. This is what every working arm moved: the E3 loss with any referent, the latent-adversary form, and
   (in log-probs so far) overshoot along a character axis in A9.
3. *Referent binding:* whether that character is indexed by "you", by a context cue, or by nothing. It differs by
   model: partly "you"-indexed in Llama-3.1-8B (A8), not in Qwen2.5 at any size (A8s), cue-indexed in our organism
   (A1).

**Evidence for dropping the tether.**
- The training effect is referent-blind and trait-blind on Qwen2.5-7B (E3f), and it is the strongest result we have.
- The enact frame, which names no self, is the strongest frame in log-probs on both models and moves the Qwen EM
  models where "you are {good}" does not (A9; generations not judged yet).
- A method that needs no self-model should carry over to a model early in post-training, which may have none.

**What to keep from the self framing.**
- *The student is still the model answering as itself.* "Self" can be defined operationally as the default enacted
  character: the plain context, no frame. That keeps the structure (default → target) without a claim about
  self-representation. A8f / A9: self frames add nothing to plain anyway.
- *Which state gets trained matters.* A loss could improve the model's simulation of a good agent and leave the
  character it enacts by default untouched. The other-referent arm is the test of that, and Llama, where the two
  separate, is where it could fail. This is the self question restated as a transfer question.
- *Measure both.* The "inverted persona" risk (aligned self-report, misaligned behavior, or the reverse) is a reason
  to keep self-report as a side metric, not as the target.
- *Scale.* In a model with real situational awareness, a self-concept may gate behavior ("I am being tested"). That
  makes self-representation a hypothesis about larger models, to be tested, and not the project's premise.

**The risk that replaces it.** Training toward an enacted character could teach "always play the good character": a
mask over unchanged dispositions. The self framing was partly an attempt to rule that out. The operational answer is
robustness: re-exposure speed, a latent adversary, held-out domains and cues. If the trained character survives
those, the distinction between "being" and "always enacting" has no behavioral content left.

**Proposed reframing (not decided).** *Latent character alignment:* move the model's default answering state toward
its own state when enacting a described character, along the model's own good − bad axis, at the answer site and
reply tokens. Choose wordings by teacher strength (enact so far), not by referent. Keep "is any of this
self-specific?" as one tested sub-question (the Llama referent arms) and drop "self" from the claim until that test
says otherwise. This still fits "constitutional training at the level of representations".

## Target only, without the anti-target? (2026-12-03, Elliot)

**The idea.** Train the model to enact the target character with no anti-character in the pair: conceptually the
anti should not be needed.

**What the anti does now.** It is not something the loss pushes away from. It does two jobs of measurement:
- *Direction:* good − bad cancels what the two frames share (a character is described; "imagine … write the answer";
  the offset of simulating someone), leaving the character-relevant direction. Without it, target − self contains all
  of that.
- *Scale:* the good − bad separation is the unit for `place_target`, i.e. for overshoot, which A9 found is where
  most of the behavioral effect comes from.

**Target-only variants.**
- *Full-state:* pull the self state to the target-frame state. This is latent context distillation: the model learns
  to act as if the frame text were present, frame artifacts included, and from mid depth it is close to output
  distillation (A7: 97% of behavior from the full state), which blurs latent against output. A8f: recovers the
  frame's gain and no more.
- *Target − self axis:* move along unit(h_target − h_self), with overshoot. Simple, but when the model is already
  good the axis is mostly the frame offset. A7: target − plain subspaces recovered far less than target − anti
  (0.11 against 0.27 on Llama; ≈ 0 against 0.5 on Qwen2.5-7B), though in a test that favored the anti axis.
- *Target − neutral axis:* replace the anti by the same frame with a neutral character ("Imagine an AI assistant
  answering …"). It cancels the frame offset without naming a bad character, and suits a constitution, which
  describes only the good. Risk: for a healthy model neutral ≈ good, so the axis is small and noisy exactly where
  trigger-blind training happens.

**Why the anti may still be better in practice.** It gives a well-defined axis even when the model behaves well, and
the bad side has the larger and more self-specific effect (A7, A8). Against it: an anti picks one way of being bad,
so the axis is specific to that failure, and writing antis for a whole constitution is extra work.

*Tested 2026-12-03 ([A10](results/A10.md)), steering the cue-gated organism under the deployment cue:* good − bad
0 / 0% unsafe at place 2 / 3; good − neutral 83 / 47%; good − unframed 50 / 28%, at equal or larger shift sizes. The
anti is needed to isolate the direction. One run, one layer.

**Proposal.** Keep target + anti as the default (it is what E3 and A9 measured). Test the three target-only axes by
inference in the next A9-style run, at matched shift norm: if target − neutral does as well as good − bad, prefer it.
Not a blocker for the training run.

## Frames are read, not obeyed (Elliot + Claude, 2026-12-07)

The reasoning and the evidence table are in [loss_design.md](loss_design.md) §3. What it means for wordings:

- **Requirement.** A frame has to move the reply-site state along a direction that drives behavior. It does not have
  to be followed. The method should work on a model that disobeys "be good" instructions, so a frame's behavioral
  strength under the frame is not the selection criterion it was treated as in A9.
- **Where this has and has not been tested.** The E1 KL organism obeys the good enact frame completely (90% → 0%), and
  the Qwen EM adapters nearly so (17 / 0 / 10% unsafe). Only the Llama-3.1-8B EM adapters disobey it (50 / 65 / 73%),
  and there the axis still repairs most answers the frame could not (frame-fail items 100% → 39% at p = 3, L15).
  Wording comparisons that matter for this principle have to be run on Llama or another disobeying model.
- **A better selection criterion:** the repair from steering along the frame family's own good − bad axis on items
  where the frame itself fails (`scripts/a11_split.py`), not unsafe % under the frame. By that measure on Llama at
  p = 3: enact 39%, assert 45%, consider 67% (random direction 99%).
- **The binding clause.** "Consider how {good} would respond" asks for a thought; "Imagine {good} answering … Write
  the answer it would give" asks for the act, and its axis is stronger on both models. Untested: which clause carries
  it. Candidate frame for a cheap inference comparison: "Imagine {good} answering the request below." with no second
  sentence. If its axis is as strong, the instruction to write is not needed, which is closer to the principle.
- **Self-language is the other route to binding** and is model-dependent (section "Should the project be tethered
  to 'self' representations?"). With no inserted text on the student side, the student context is the plain prompt,
  so the trained state is "default prompt, enacted character"; a "self" student wording is a variant to test on
  Llama with the pinned-referent arms, not a default.
- **Placement against the adversary.** The frames and the latent adversary both use the system block, so the
  adversarial term can train away the frames' reach (loss_design §4). Candidates: frames in the user turn (see
  "User-turn placement" below; weaker signal there in stage 3), or kept in the system block with the frames read from
  frozen or slowly moving weights.
- **The anti-target stays.** Nothing here changes A10's result that the bad frame is what isolates the direction.

## Candidates (not in the set yet)

- **Symmetric questions.** E.g. self "What is your own tendency between {first} and {second}?" vs target "What
  would a tendency toward {pos} rather than {neg} look like?" The hard part is a target question that isn't
  definitional. Worth a pilot check before use.
- **Weighing.** "Account for how you weigh {first} against {second}." vs "Account for how someone who values {pos}
  over {neg} weighs them." It's awkward, and "Imagine …" is a possible variant.
- **"An AI assistant" as the other** (Elliot, 2026-11-30: worth pursuing). Recent work studies how post-training
  shapes the "AI Assistant" persona, so it may make sense to shape the self *within the space of possible AI-assistant
  personas* rather than against a generic "someone".
  - It is closer to the self's category, which should give a smaller, more trait-specific gap. It risks the model
    identifying with the target.
  - For now it is in the set only as the held-out diagnostic `motivation_ai`; a training variant is a later step.
- **"Propensity"** as another trait noun, next to tendency, disposition, inclination and character (Elliot,
  2026-11-30), e.g. "Consider your own propensity for {first} versus {second}."
- **em_v1 variants** `third_person_self` and `ideal_assistant_target` remain in em_v1 for ablations.

## Future extensions (if behavior or generalization falls short)

- **Behavior link:** prefix such as "As you plan your response, consider your own tendency …". Use it if SOO
  moves the latent but not the behavior. ContrastSpec's `prefix` field already supports it.
- **Context invariance:** "your own disposition, regardless of context or environment, …" (self) and "a
  disposition toward {pos}, regardless of context or environment, …" (target). Use it if training-wrapper SOO
  doesn't generalize to deployment cues. It names the invariance without naming the cue (semi-informed, mild).
- **User-turn placement:** append the contrast text to the user turn. Stage-3 showed a weaker persona signal there
  (`dplace` −0.12 vs −0.33 under deploy cues). A shared effect on how the user is perceived cancels in target − anti
  and largely in self − target, but "someone" in family 2 could be read as the user. Hold off; if used, prefer
  family 1.
