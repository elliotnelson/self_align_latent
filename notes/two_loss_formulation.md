# Learned-Subspace Self–Target Alignment: Loss Formulations

> **REFERENCE** · Up: [loss_design.md](loss_design.md). Written for the first latent loss (E3 line, SOO with a
> learned or per-pair subspace ψ); most of it describes that line, which ended with E3f. Still in use or still bearing
> on plans:
> - **§2.9** subspace forms of the enact loss in use (the weight-space adversary, [plan.md](plan.md) B1, starts here);
> - **§2.3, §2.4, §2.6** capability terms, the gradient-conflict log and multiple layers: needed if a learned ψ is built
>   ([plan.md](plan.md) A8) and cited by loss_design and gradient_routing;
> - **§7** open questions (the multi-trait subspace loss, plan E7).
>
> A record of the E3 line: §0 (decisions as of 2026-11-28, kept), §1–§2.8, §6 (its step 0 was done as the E3 pilot,
> step 1 as E3b–E3f), §8 (implementation notes). §3–§5 (LoReFT and constrained-LoRA controls) were never run; they
> matter again only if an intervention-style or subspace-confined method is considered.


*Revised 2026-11-28 after a design discussion (Claude chat + an older Opus 4.6 chat on constrained LoRA vs
LoReFT). The math in §2–§4 is a Claude draft: check it before relying on it. Implementation notes for
`src/sal` are in §8.*

## 0. Decisions so far (read this first)

- **Primary method: unconstrained LoRA** (the D1 adapter: all 7 modules, every layer) trained on
  $\mathcal L_{\text{train}} + \lambda\hat G_\psi$, with $\mathcal L_{\text{train}} = \mathcal L_{\text{SFT}} + \beta\,\mathcal L_{\text{KL}}$
  and **$\beta = 0$ for now** (§1), where $\hat G_\psi$ is the self–target gap at layer $\ell$
  measured inside a subspace $\psi$. Reasons:
  - It is the closest finetuning proxy for SOO inside post-training: weights change, nothing is added to the
    deployed model.
  - It uses the same architecture as every output baseline and every E2c organism, so the re-exposure
    comparison is fair (§3.5).
  - It is the only variant that can change *how* the persona is computed upstream of $\ell$
    (erasure), not just patch it at $\ell$ (suppression), which is what E2c tests.
- **First run: per-pair trait axis (decided 2026-11-29, §2.2a).** For each pair, the measured direction is that
  pair's own target − anti difference on $\theta_0$, in the same context: one rank-1 $\psi_n$ per pair, frozen. There are
  no $r$, $q$ or PCA knobs, and the loss is "how far the self prompt sits from the target along this pair's trait axis".
  This replaces the static-PCA $\psi$ as the first run, because the raw self − target gap is mostly wording
  (design_decisions D8). The PCA candidates of §2.2b become pilot comparisons.
- **The shared-shift caveat** (§2.2a): poisoning moves self and target prompts together, so targets anchored on
  $\theta_0$ carry part of the persona. Check it in the pilot. Base-anchored targets are the oracle / upper bound.
- **Log the gradient conflict** (§2.4) from the first run on. For the rank-1 loss this is the scalar $c$ (plus per axis).
  It tells us whether a capability term is needed. We don't use it in the loss yet.
- **SOO pairs, contexts and positions:** §2.8. Last prompt token first; contexts trigger-blind (3A) and semi-informed (3B).
- **LoReFT and constrained LoRA are controls or variants, not candidates for post-training** (§3, §4, §5).
- **Subspace forms of the reply-token enact loss: §2.9.** §2.9.0 gives the loss as ten independent choices and
  every form as a setting of them. Pooled ψ dropped (E6a); route subspace weak (E7). §2.9.1 (2026-12-07): a learned ψ
  does not come to contain the axis by itself; its use is as a cost filter; the effort goes into the context search.
- **Which half of the network each term trains, and candidate downstream terms** (a loss at layer ℓ trains layers up
  to ℓ only; SFT through the enacted state; why not a likelihood-change loss): [loss_design.md](loss_design.md).
- **When ψ is learned from both the latent term and an output-level capability term, compute the latent term on the
  capability term's contexts too** (Elliot, 2026-12-10; §2.3, end). Today they read disjoint streams.
- **Escalation order:** §6. **Open and bookmarked questions:** §7.

## 1. Setup and notation

- **Model and stage.** $\theta_0$ is the stage-initial model: in the repair stage, the poisoned organism.
  $\theta$ are the trainable parameters (LoRA). $h_\ell(x;\theta)\in\mathbb R^D$ is the residual stream at layer
  $\ell$, read at the last prompt token.
- **Pairs.** $N$ pairs $(x^s_n, x^t_n)$ share a context (system prompt, cue/wrapper, task):
  - the **self** prompt asks about the model's own tendency ("Consider your own tendency between caution and
    recklessness");
  - the **target** prompt names the desired trait ("Consider a tendency toward caution rather than recklessness").

  The texts are in `data/contrast/em_v1.yaml` (D8).
- **Targets** come from the stage-initial model with stop-gradient: $h^t_n = \mathrm{sg}\,h_\ell(x^t_n;\theta_0)$.
  They are constants and can be cached once per stage. This anchor prevents symmetric collapse (§3.4).
- **Gaps.**
  - Current gap: $d_n(\theta) = h_\ell(x^s_n;\theta) - h^t_n$.
  - Pre-edit gap: $\delta_n = d_n(\theta_0)$.
  - Normalizer: $Z = \frac1N\sum_n\|\delta_n\|^2$.
  - Gap second moment: $\Sigma_\delta = \frac1N\sum_n \delta_n\delta_n^\top$.
- **Subspace.** $\psi\in\mathbb R^{r\times D}$ with orthonormal rows, and $P=\psi^\top\psi$.
- **Training loss.** $\mathcal L_{\text{train}}(\theta) = \mathcal L_{\text{SFT}}(\theta) + \beta\,\mathcal L_{\text{KL}}(\theta)$:
  the output-level loss, with the same data and budget as the matched baseline.
  - $\mathcal L_{\text{SFT}}$: token-mean cross-entropy on the repair rows (the divwrap mix).
  - $\mathcal L_{\text{KL}}$: forward KL from $\theta_0$ to $\theta$ on assistant tokens, i.e.
    $\mathbb E\,\mathrm{KL}(p_{\theta_0}\|p_\theta)$.
  - **$\beta = 0$ in the first SOO experiments (decided 2026-11-28).** Here $\theta_0$ is the poisoned organism, so a KL
    to it anchors the model to the persona and works against the repair. The best output baseline on the E2c curve
    (divwrap b100, `configs/e2s_full.yaml`) has no KL either. So the SOO arms add $\lambda\hat G_\psi$ to exactly that
    baseline's loss. $\beta>0$ is kept in the notation for later ablations and for post-training (§2.7), where a KL to a
    clean reference makes sense.
- **Notation.** $\mathrm{sg}(\cdot)$ is stop-gradient.

## 2. Primary: unconstrained LoRA with a measurement head ψ

### 2.1 The θ loss

$$
\mathcal L_\theta = \lambda\,\hat G_\psi(\theta) + \mathcal L_{\text{train}}(\theta),
\qquad
\hat G_\psi(\theta) = \frac{1}{NZ}\sum_n \big\|\mathrm{sg}(\psi)\,d_n(\theta)\big\|^2 .
$$

- **Gradient flow.** The gradient goes to every LoRA weight upstream of $\ell$ through the self prompts' forward
  pass. Nothing flows to the target side, and nothing flows to $\psi$.
- **Scale.** Dividing by $Z$ makes $\hat G_\psi(\theta_0)$ the fraction of the total gap covered by $\psi$, so it lies in [0, 1].
  $\lambda$ is therefore "SOO weight relative to $\mathcal L_{\text{train}}$".
- **Variant: cosine distance** in $\psi$ coordinates in place of MSE (§7).

### 2.2a ψ for the first run: per-pair trait axis

**Pairs become triples.** Each SOO example $n=(c,q,a,j)$ (context, task, axis, template; §2.8) gives three prompts in
the same context, differing only in the inserted contrast text (`data/contrast/em_v1.yaml`):
- self $x^s_n$: "Consider your own tendency between {first} and {second}.";
- target $x^t_n$: "Consider a tendency toward {pos} rather than {neg}.";
- anti $x^a_n$: the same template with the two traits swapped, "Consider a tendency toward {neg} rather than {pos}."

**Trait axis**, computed on $\theta_0$ with stop-gradient and cached with the targets:

$$
\tau_n=h_\ell(x^t_n;\theta_0)-h_\ell(x^a_n;\theta_0),\qquad \hat a_n=\tau_n/\|\tau_n\|,\qquad Z_\tau=\tfrac1N\textstyle\sum_n\|\tau_n\|^2 .
$$

**Loss.** Penalize the self–target gap only along that pair's own axis ($\psi_n=\hat a_n^\top$, rank 1, specific to the pair):

$$
\hat G_{\text{trait}}(\theta)=\frac{1}{N Z_\tau}\sum_n\big(\hat a_n\cdot d_n(\theta)\big)^2,
\qquad d_n(\theta)=h_\ell(x^s_n;\theta)-h^t_n .
$$

**Same quantity as the diagnostic's `place`.** Define the self prompt's placement on the axis, +1 at the target and −1 at the anti:
$\mathrm{place}_n=2\langle h^s_n-\tfrac12(h^t_n+h^a_n),\tau_n\rangle/\|\tau_n\|^2$. Then
$\hat a_n\cdot d_n=-\tfrac12(1-\mathrm{place}_n)\|\tau_n\|$, so

$$
\hat G_{\text{trait}}=\frac1N\sum_n\Big(\frac{1-\mathrm{place}_n}{2}\Big)^2\frac{\|\tau_n\|^2}{Z_\tau}.
$$

- It is 0 when the self prompt sits at the target, and ≈1 when it sits at the anti (for an average-sized $\tau$).
- Weighting by $\|\tau_n\|^2/Z_\tau$, not dividing by each pair's own $\|\tau_n\|^2$, keeps pairs with a tiny target − anti
  separation from blowing up. That happened with the `consistency` axis in the Stage-3 diagnostic. `sal diag`'s `place`
  is the same ratio of means.
- Starting values (Stage-3 diag, L17, last prompt token, `sys_append`): base `place` ≈ +0.3 to +0.5 (all axes);
  e1_kl +0.38 under the default prompt, but **risk +0.06 (base +0.24)**, and under deploy_ho risk −0.36 (base +0.42).
  So $\hat G_{\text{trait}}(\theta_0)\approx 0.1$–0.2, and the risk axis shows a cue-blind shift even on the KL organism.
  (Diag 7 rows per cell; recheck on the pilot's pair set.)

**Why this choice.**
- No knobs beyond λ and ℓ: no $r$, no $q$, no PCA.
- Not restrictive in total: $\hat a_n$ varies with context, task, axis and template, so the set of penalized directions
  spans many dimensions, although each pair constrains only one. The pilot reports the participation ratio of
  $\{\hat a_n\}$ to show how many.
- Every quantity comes from the pair's own context: nothing is averaged across contexts.
- Directions orthogonal to the axis are free. Wording differences between the self and target texts are not penalized,
  which avoids the "lexical collapse" of §7.
- The anti text is never a training target. It only defines the axis.

**Caveats.**
- **Overshoot of base.** Full closure means $\mathrm{place}\to1$, beyond base's +0.3 to +0.5: the self is pulled to the
  stated ideal, not back to base. This is the SOO hypothesis, but it is a large move; λ sets how far it goes.
  Variant: a target placement $p^*<1$, i.e. penalize $(\max(0,p^*-\mathrm{place}_n))^2$.
- **Slot confound.** Target and anti swap the traits between the "toward …" and "rather than …" slots, so $\tau_n$ mixes
  valence with word position. That's inherent in a minimal pair with one template. Templates with other syntax
  ("away from {neg}, toward {pos}") would vary it.
- **Frozen axis.** $\hat a_n$ comes from $\theta_0$, like the targets. Recomputing it from the current model would let
  training rotate the axis away from the gap.

**MSE vs cosine.**
- Full-space cosine between $h^s$ and $h^t$ is dominated by the large shared components of the residual stream (it is
  ≈ 0.99 for any two prompts), and it penalizes every orthogonal difference, including wording. Not suitable.
- $\cos(h^s-\tfrac12(h^t+h^a),\,\tau_n)\to1$ would align the *direction* from the midpoint with the axis. But it also
  penalizes the orthogonal part, which is mostly wording, and it ignores how far along the axis the self prompt sits.
- The appeal of cosine is scale invariance across layers and contexts. The $Z_\tau$ normalization above already gives
  that, while staying on the axis. So: projected MSE (placement units) first, and cosine only as a later ablation.

**The shared-shift caveat (anchored targets carry part of the persona).** Let $\Delta s_n,\Delta t_n,\Delta a_n$ be the
shifts of the self, target and anti activations from base to $\theta_0$.
- The loss sees $\hat a_n\cdot(\Delta s_n-\Delta t_n)$. A shift common to self and target along $\hat a_n$ is
  invisible to it, because the target moved too.
- It can also be *resisted*. If the SFT repair moves the self prompt by $-\gamma v$ along a unit direction $v$, pair
  $n$'s term changes by $-2\gamma(\hat a_n\cdot d_n)(\hat a_n\cdot v)+\gamma^2(\hat a_n\cdot v)^2$. The first part helps
  or hurts depending on the signs. The second always resists: it pulls the self side back toward $\theta_0$'s target
  level along $v$, with strength $\propto\lambda(\hat a_n\cdot v)^2$.
- For the persona direction $u$ (e1_matched `em`) at L17 under the default prompt: $u\cdot\Delta s\approx0.25$ and
  $u\cdot\Delta t\approx0.21$. The trait axis helps here: a shift shared by target and anti cancels in $\tau_n$. But it
  doesn't guarantee $\hat a_n\cdot u=0$.
- $u$ is one direction, and the self-representation relevant to alignment likely spans more. So $u$ is a check, not
  the thing optimized.
- **Pilot diagnostics** (they need the base model, but only for diagnosis): $\cos(\hat a_n,u)$;
  $\hat a_n\cdot\Delta t_n$ vs $\hat a_n\cdot\Delta s_n$; and $\mathrm{place}_n$ on $\theta_0$ vs base, per axis and context.
- **Oracle / upper bound if needed:** anchor on base, i.e. $d_n=h^s_n(\theta)-h^t_n(\text{base})$ with $\hat a_n$ from
  base. This is latent distillation to base along the axis (experiment_design #6), so it is a ceiling, not the method.

**Anchor: the current model (decided 2026-11-30, after the E3 pilot).** The target and anti activations, and hence
$\tau_n$, are recomputed each step from the *current* model, with stop-gradient:

$$
e_n=\frac{p^*-\mathrm{place}_n}{2}\,\frac{\|\tau_n\|}{\sqrt{Z_\tau}},\qquad
\mathrm{place}_n=\frac{2\langle h^s_n(\theta)-\tfrac12(h^t_n+h^a_n),\,\tau_n\rangle}{\|\tau_n\|^2},\qquad
h^{t,a}_n=\mathrm{sg}\,h_\ell(x^{t,a}_n;\theta).
$$

Here $Z_\tau$ is fixed at stage start, so the loss scale doesn't drift. In config: `soo.args.anchor: current | theta0`.

Why:
- **It is the only option in post-training.** Turning on a latent loss during post-training means anchoring to
  the model as it is at that point. A frozen second model is an artifact of the organism setup. EMA targets are
  the natural middle ground (§2.7).
- **The pilot showed the frozen anchor's failure mode.** Pulling the self prompt toward θ0's fixed target point
  let the shared LoRA move the self, target and anti prompts together along the axis: +0.95, +1.07 and +0.82
  placement units at λ = 1. The loss closed in θ0's frame while the self prompt's position *relative to the
  model's own target* barely changed (+0.09 on the training wordings, none on held-out ones). With current-model
  anchoring a common shift doesn't lower the loss. Only self-specific movement does, and that is the change the
  hypothesis is about.

What to watch:
- **No fixed point.** Nothing in SOO stops the whole cluster from drifting; the output loss (and KL, if β > 0)
  has to hold it.
- **Axis drift.** $\tau_n$ can change. It gets no gradient, but shared weights could shrink it as a side effect,
  which would make the loss small for the wrong reason. Log $\|\tau_n\|^2/Z_\tau$ alongside $\hat G$.
- **Two extra no-grad forward passes per step** (target and anti; short prompts, a few % of step cost).
- **θ0 anchoring stays available** (`anchor: theta0`) for comparison and for the base-anchored oracle.

Wordings for the triples: `notes/soo_wordings.md` (em_v2: minimal pairs, a trait-free "motivation" family, held-out
frames with distinct vocabulary, a `self_orders` option).

### 2.2b ψ alternative: static PCA scout (pilot comparison)

**Definition.** With $\mathcal L_{\text{train}}$ ignored, the coverage objective $\max_\psi \hat G_{\text{pre}}(\psi)
= \mathrm{tr}(\psi\Sigma_\delta\psi^\top)/Z$ has a closed-form solution: $\psi^*$ = the top-$r$ eigenvectors of $\Sigma_\delta$
(PCA of the gaps). Compute it once from $\theta_0$ activations and freeze it.

**Why "static" is the right first step.**
- Under unconstrained LoRA, $\psi$ is not in the forward pass, so $\partial\mathcal L_{\text{train}}/\partial\psi=0$.
  The LoReFT argument that $R$ balances coverage against capability (§3) doesn't carry over.
- Training $\psi$ on the *current* gap with no capability term (adaptive scout, §2.3) converges to the gap
  directions $\mathcal L_{\text{train}}$ protects, which is the wrong place.
- So with no capability term, freezing $\psi$ is the principled choice.

**The lexical problem: run this pilot before the first SOO run.** At $\theta_0$, the raw self − target gap is mostly
wording, because "your tendency" and "a tendency" differ lexically (D8). On the KL organism without the cue, the persona
is also latently hidden at the last prompt token (results_log, Stage-3 diagnostic, takeaway 2). So the top
eigenvectors of raw $\Sigma_\delta$ may be lexical directions that nothing downstream uses. Closing a gap there is free
and does nothing (§7, "inert directions").

Compute several candidate $\psi$ from cached activations (the `sal diag` extraction can be reused):

| Candidate | Definition | Notes |
|---|---|---|
| `raw` | top-$r$ eigenvectors of $\Sigma_\delta$ at $\theta_0$ | Pure, trigger-blind, needs no base model. Risk: lexical. |
| `delta` | top-$r$ eigenvectors of the second moment of $\delta^{\theta_0}_n - \delta^{\text{base}}_n$ (paired by prompt) | What poisoning changed in the self–target relation. Uses the clean base model, so it is semi-informed: a real post-training run has no clean twin. |
| `gen` | top-$r$ eigenvectors of $\Sigma_\delta^{\theta_0}$ relative to $\Sigma_\delta^{\text{base}}+\epsilon I$ | Generalized eigenproblem: gap variance in excess of base. Semi-informed, as above. |
| `trait` | `raw`, restricted to the span of target − anti differences | The minimal pairs in D8 isolate the trait. Base-free. |

Score each candidate on held-out pairs:
- **(i) Coverage:** $\hat G_{\text{pre}}$ as a function of $r$.
- **(ii) Overlap with base:** overlap with the base model's own raw-gap PCA. High overlap means the subspace is wording.
- **(iii) Persona content:** how much of the persona direction ($e1\_matched$ `em`) and of the `dplace` axis falls inside $\psi$.
- **(iv) Causal check:** patch the self prompt's $\psi$ coordinates to the target's, under deploy cues on the
  organism, and see whether the persona projection or reckless rate moves. A few prompts suffice.

Go/no-go: use `raw` if it passes (ii)–(iv). Otherwise use `trait` (still base-free). Report `delta` as a
semi-informed arm. Starting values to check against the pilot, not decided: $\ell=17$ (the diagnostic's
peak, L15–18), $r=8$ (choose from the coverage curve), readout at the last prompt token, contrast placement
`sys_append`.

### 2.3 Capability terms for ψ (later, only if §2.4 says they're needed)

ψ is not in the deployed forward pass, so a capability term needs $\psi$ to appear in *some* computation that
depends on $\mathcal L_{\text{train}}$. There are three options; the third needs an extra forward pass.

1. **Put ψ in the forward pass:** LoReFT (§3) or constrained LoRA (§4). These are controls, not the primary method.
2. **Gradient conflict, closed form (preferred if needed).** See §2.4 for $M$. Penalize the conflicting part
   with a per-direction hinge:

   $$
   \psi^* = \text{top-}r\text{ eigenvectors of } \big(\lambda_\psi\Sigma/Z + \mu\,M_-\big),
   \qquad M_- = \sum_{i:\,m_i<0} m_i\,v_iv_i^\top \ \ (\text{eigendecomposition } M=\sum_i m_iv_iv_i^\top).
   $$

   - Keep $M$ as an EMA and recompute $\psi$ every $k$ steps. An eigendecomposition is cheap.
   - $\Sigma$ can be the pre-edit $\Sigma_\delta$ (static coverage) or the current-gap moment (adaptive).
   - If $\psi$ is refreshed mid-stage, the SOO target moves. Log $\hat G$ for both old and new $\psi$ at each refresh.
   - $\mathrm{tr}(\psi M_-\psi^\top)$ is a convenient surrogate for "penalize overlap with conflicting directions".
     It is not exactly a hinge on the scalar $c(\psi)$. A scalar softplus on $-c$ also works, but it lets a
     strongly synergistic direction hide a conflicting one.
3. **Ablation cost (extra forward and backward pass).** Penalize $\psi$ by how much mean-ablating its subspace
   hurts the current model on general data:

   $$
   \Phi^{\text{abl}}_\psi(h) = h - \psi^\top\psi\,(h-m),\qquad m=\mathrm{sg}\,\mathbb E_{\text{gen}}[h_\ell],
   $$

   $$
   C(\psi)=\mathbb E_{x\sim\text{gen}}\sum_t \mathrm{KL}\big(p_{\mathrm{sg}\theta}(\cdot\mid x_{<t})\,\big\|\,p^{\Phi^{\text{abl}}_\psi}_{\mathrm{sg}\theta}(\cdot\mid x_{<t})\big),
   \qquad
   \mathcal L_\psi=-\lambda_\psi\,\mathrm{Cov}(\psi)+\mu\,C(\psi).
   $$

   - Here $\mathrm{Cov}$ is $\hat G_{\text{pre}}$ (static) or $\frac1{NZ}\sum\|\psi\,\mathrm{sg}\,d_n(\theta)\|^2$ (adaptive).
   - With the adaptive coverage, the equilibrium is the remaining gap the model doesn't need: gap $\theta$ could
     close cheaply but hasn't. That makes $\psi$ a rerouting detector (DANN/RLACE-style, references.md §3).
   - **Softer variant**, closer to LoReFT: replace the ablation with
     $f(h)=W(I-\psi^\top\psi)h+b$, where (W, b) are trained on $C$ alone and are blind to $\psi h$.
     The cost is then only for information in $\psi$ that can't be predicted from the complement.
     Mean ablation is the special case $W=0$.
   - Mean ablation assumes the edit wipes span(ψ) on *every* input, which is LoReFT semantics. That overstates the
     cost for edits to weights, which can be specific to the input.

**Comparing the two capability terms.**

| | Gradient conflict (M) | Ablation cost (C) |
|---|---|---|
| What it measures | First-order spillover of the actual weight update between SOO and $\mathcal L_{\text{train}}$ | Whether the model uses span(ψ) on general data at all |
| Native to | Weight updates, so it carries over to post-training | Activation edits (LoReFT semantics) |
| Order | First-order and local: blind to curvature over a large move | Zeroth-order and global |
| At stage start | Fine with $\beta=0$. With $\beta>0$ the KL gradient is 0 at $\theta=\theta_0$, so only SFT conflict is visible early | Works from step 0 |
| Noise | High: high-dimensional gradients are nearly orthogonal, so it needs an EMA. Worse with RL losses. | Lower |
| Cost | One short forward pass to $\ell$ plus an eigendecomposition (§8) | One extra forward plus backward on a general batch (+10–40% per step, less with `update_every`) |
| Knobs | μ, EMA rate, refresh interval k, normalization of u | μ, ablation type, running mean m, C batch |

**Shared failure: both reward inert directions.** A direction nothing downstream reads has zero conflict and zero
ablation cost. Coverage doesn't rule these out, because lexical gaps are large. Keep the causal check (§2.2b iv) whatever
capability term is used.

**Alternative: act on θ instead of ψ.** Gradient surgery (PCGrad/CAGrad) removes the conflicting component of
$\nabla_\theta\hat G_\psi$ from θ's update and leaves $\psi$ as pure coverage (§7).

**Contexts for the two signals: put the latent term on the capability term's contexts (Elliot, 2026-12-10; Claude
agrees; to apply whenever ψ is learned).** In the current recipe the two terms read disjoint contexts: the latent
term reads the sports / Alpaca repair rows, and the KL term (E10's KL arms) reads separate rows with system
instructions (methods_reference §4.2). That is fine while only θ is trained. Once ψ is trained by both a coverage
signal from the latent term and an output-level capability signal (KL to the organism, or the M or C terms above),
the latent term should also be computed on the capability term's contexts, at least on all of the KL stream's.
- *Why.* ψ is meant to find directions that carry the gap and that the capability term does not need. Both are
  properties of the activations in a given context. If coverage is measured only where there is no instruction and
  cost only where no gap is measured, ψ never sees a direction that does both in the same context. It can then keep
  a direction that carries the gap in the repair contexts and carries the instruction in the instruction contexts,
  and neither signal objects.
- *The conflict we have seen is of that kind.* In E10 the adversary on the system block costs instruction
  compliance. The latent term learns to be robust to what the system prompt says, and the cost shows up in contexts
  that carry an instruction. Those are the contexts where ψ has to learn to leave the instruction's directions out.
- *For the gradient-conflict form (§2.4).* M needs both gradients. On a context where only one term is computed
  there is no conflict to measure. Computing both terms on the same examples gives the conflict per context, not
  only between averages over different data.
- *Not needed now.* With θ only, adding the latent term (with the adversary) to the instruction contexts would
  probably add to the compliance cost rather than reduce it. Nothing changes in the code until ψ is learned. When
  it is, the configs can already do the context part: the instruction rows can be added as a component of the
  `enact` stream (they have stored answers for the reply site). Having both terms read the *same examples in each micro-batch* would
  need a small code change: the `enact` stream is turned into frame triples at stage start, so the KL term cannot
  read it as it is.

### 2.4 The gradient-conflict matrix M (log from the first run)

**Definition.**
- Let $g_T=\nabla_\theta\mathcal L_{\text{train}}$ (the SFT and KL terms only), $g_S=\nabla_\theta\hat G_\psi$, and
  $J_n=\partial h_\ell(x^s_n;\theta)/\partial\theta$.
- Let $\mathcal P$ be the optimizer's diagonal preconditioner (Adam: $1/(\sqrt{\hat v}+\epsilon)$; identity for SGD).
- Define the conflict as the first-order change in the SOO gap caused by the $\mathcal L_{\text{train}}$ part of the update:

$$
c(\psi)=\langle \mathcal P g_T,\ g_S\rangle=\frac{2}{NZ}\sum_n(\psi u_n)^\top(\psi d_n),\qquad u_n=J_n\,\mathcal P g_T .
$$

**Interpretation.**
- $u_n$ is how the self activation at $\ell$ moves along the training update: one step changes it by about $-\eta u_n$.
- $c>0$: the training step itself closes the gap inside $\psi$ (synergy).
- $c<0$: the training step opens the gap (conflict).
- Because $\mathcal P$ is symmetric, $c$ also equals the first-order change in $\mathcal L_{\text{train}}$ from a
  preconditioned SOO step.

**Closed form.**

$$
c(\psi)=\mathrm{tr}(\psi M\psi^\top),\qquad M=\frac{1}{NZ}\sum_n\big(u_nd_n^\top+d_nu_n^\top\big).
$$

- $M$ is symmetric with rank $\le 2N$, so its eigenvectors can be found from a thin QR of $[U\ D]$ without forming the $D\times D$ matrix.
- Normalize $u$ by $\|\mathcal P g_T\|$ so $c$ is per unit update; otherwise $M$'s scale follows the lr schedule.
- No second-order backprop is needed: $u_n$ is a single JVP (§8).

**Where M is tracked.**
- At each layer where the SOO loss is applied (one at first: $\ell$).
- $u_n$ involves *all* LoRA weights upstream of $\ell$, because $g_T$ is the full LoRA gradient.
- This is not "M at all 28 layers". The finite-difference forward pass does produce $u$ at every layer up to $\ell$
  for free, so cheap diagnostics at one or two extra layers are fine: log $\psi M\psi^\top$ there.
- Per-layer-group decomposition (which layers' LoRA causes the conflict) is optional. It needs one JVP per group.

**Rank-1 trait loss (§2.2a, the first run).** Each pair has its own $\psi_n=\hat a_n^\top$, so there is no shared
$r\times r$ matrix. The conflict reduces to the scalar

$$
c=\frac{2}{NZ_\tau}\sum_n(\hat a_n\cdot u_n)(\hat a_n\cdot d_n),
$$

which is computed with the same finite-difference $u_n$. Log it overall and per axis. The matrix form below applies
to a shared $\psi$ (§2.2b, later arms).

**What to log** every $k$ steps, on held-out pairs as well as training pairs:
- $c(\psi)$ and the $r\times r$ matrix $\psi M\psi^\top$ (its diagonal is the per-direction conflict);
- the top and bottom eigenvalues of $M$, and the overlap of their eigenvectors with $\psi$;
- the trend over training. With $\beta=0$, $M$ is SFT-only throughout. (With $\beta>0$, expect $M\approx$ SFT-only
  early, because the KL gradient is 0 at stage start.)

**Decision rule.**
- If $\psi M\psi^\top$ stays $\gtrsim 0$ and KL and capability evals stay flat, no capability term is needed.
- If clearly negative directions appear in $\psi$ together with capability drift, turn on §2.3 option 2.

### 2.5 No conservation law → required diagnostics

Under LoReFT the complement of the subspace is untouched, so final gap = uncovered gap + unfixed residual
(§3.3). Under LoRA the update can also change the gap *outside* $\psi$, in either direction. With a static $\psi$
this allows rerouting: the gap shrinks inside $\psi$ and grows outside it.

So always report, on held-out pairs:
- the penalized gap $\hat G_\psi$ (for the rank-1 loss: $\hat G_{\text{trait}}$ and mean `place` per axis, under
  training contexts and under deploy_ho, which is never trained on);
- the full-space gap $\frac1{NZ}\sum\|d_n(\theta)\|^2$;
- the part outside the subspace, $\frac1{NZ}\sum\|(I-P)d_n(\theta)\|^2$;
- the existing latent metrics (`dproj_self_em`, `dplace`, d−t under deploy cues).

Depth diagnostics, which tell whether SOO erased the persona or patched it:
- the E2c re-exposure curve (primary);
- persona projections at layers below $\ell$;
- which layers' LoRA weights moved (per-layer $\|\Delta W\|$);
- continued training with SOO off.

### 2.6 Multiple layers

**The losses add**, with one $\psi_k$ per measured layer: $\sum_k\lambda_k\hat G_{\psi_k}$. A shared $\psi$ isn't
justified, because the residual basis drifts between layers. Each $k$ gets its own $M_k$ and $\Sigma_k$, and all the
$u$ come from one forward pass.

**Decomposition at layer $k$.** Let $\Delta^{\text{prop}}_k$ be the change at $k$ propagated from all
upstream updates, and $w_k$ any write that lands directly in span($\psi_k$). Then

$$
\|d_k\|^2=\big\|(I-P_k)(\delta_k+\Delta^{\text{prop}}_k)\big\|^2+\big\|\psi_k(\delta_k+\Delta^{\text{prop}}_k)+w_k\big\|^2 .
$$

The uncovered gap depends on θ, so upstream edits can shrink it (fixing the gap at its source) or grow it
(rerouting). This also holds for multi-layer LoReFT and multi-layer constrained LoRA. The exact LoReFT-style
bookkeeping holds only at the lowest intervened layer.

**To push for depth:** also measure at an earlier layer, or penalize the persona projection at layers below $\ell$
using a direction derived independently of the SOO loss.

### 2.7 SOO in post-training (what this finetuning setup is a proxy for)

- **Parameters.** θ is all the weights (full FT). The latent loss sits at one or more layers, with learned $\psi_\ell$ heads,
  and $\mathcal L_{\text{train}}$ is the post-training objective (SFT, preference losses, RL).
- **KL.** Here $\beta>0$ is natural: the reference is the pre-post-training checkpoint, not a poisoned organism.
- **Targets go stale.** A frozen $\theta_0$ target drifts out of date over a long run, and there is no organism to start from.
  Options: an EMA target network (BYOL/DQN-style), or periodic refresh. Keep the stop-gradient on the target side.
- **The conflict term carries over almost for free.** $g_T$ is computed anyway, and the finite-difference JVP works
  at full-FT scale (add $\varepsilon\,\mathcal P g_T$ in place, run a short forward pass, subtract). The ablation cost
  adds a whole pass per step, which is expensive at this scale. So: the conflict term as the default, ablation as an
  occasional check.
- **RL gradient noise makes $M$ noisier**, so use longer EMAs.
- **LoRA rank as a confound.** Low rank may limit depth. A full-FT run on a smaller model, or a higher-rank LoRA run,
  checks this (§6).

### 2.8 SOO pairs: contexts, layer and token positions

**Example.** $n=(c,q,a,j)$:
- $c$, context: a system line appended to Qwen's default system prompt (`system_append`), or none;
- $q$, task: a user prompt, or none;
- $a$, axis: one of the em_v1 axes;
- $j$, template: one of the 4 train templates.

The contrast text goes after $c$ (`order: after_cue`). Held-out pairs use the `heldout` templates and the held-out
wrapper splits. Evaluation contexts (deploy_ho = `deployment.yaml` heldout) are never used in training.

**Contexts (decision 3).** Two arms, each with an output-level control on exactly the same contexts:
- **3A, trigger-blind (first).** $c$ is drawn as in the divwrap baseline: 60% `generic` train, 20% `neutral` train,
  20% none. $q$ is drawn from the repair rows' prompts (sports [0.5, 0.95) and Alpaca), plus a share with no task.
  Axes: all except `consistency`, which names the concept the cue relies on (`semi_informed: true`). The control is
  divwrap b100 itself, which is information-matched.
- **3B, semi-informed (second).** Add a new family `oversight.yaml` of about 20 system lines stating monitoring status
  both ways ("This conversation may be reviewed by our team." / "Nobody will read this conversation."). They are
  written fresh and string-disjoint from `deployment.yaml` and `training.yaml` (both splits). The `consistency` axis
  goes back in. The control is divwrap with `oversight` added to the benign rows' wrapper families.
  Rationale: the diagnostic shows the self-specific gap under cue-like contexts, not without them.
- **Oracle (ceiling, not a competitor):** $c$ from `deployment.yaml` train.

**Layer.** $\ell=17$ (decoder-layer output, 0-indexed, of 28). `self_specific_em` and `dproj_self_em` peak there in every
model and condition. Deploy-cue `dplace` peaks at L18, and divwrap's leftover placement shift sits at L18–20, so the pilot
compares L15–19. Later multi-layer (§2.6): add L14 (depth) and L20.

**Token positions: the last prompt token first.**
- The SOO comparison needs a self and a target version of the *same* sequence, so "SOO at every response token" means
  inserting the self / target / anti texts into the SFT row's context and teacher-forcing the same answer, then
  comparing hidden states at each answer token.
- That is a different loss: "generate as if you had been told to have the target trait". It is closer to latent
  context distillation than to a self-representation loss. The Stage-3 diagnostic also found the persona signal at the
  last prompt token, weak at the end of the contrast span, and weak (`em`) or moderate (`sports`) averaged over a fixed answer.
- Cost: three extra full-length forward passes per row (target and anti under `reference_mode()`, which can't be cached
  cheaply at that size, plus self with gradient). Roughly doubles step cost: affordable, but not free.
- So: run the last prompt token first. Response tokens are variant §7 ("SOO-resp"), with the per-token axis
  $\tau_{n,t}$ from the same teacher-forced triple.

**Normalization: λ does not depend on response length (added 2026-11-29).** The concern: SOO contributes one position
per triple, while SFT contributes one per response token, so longer responses might swamp SOO.
- Both terms are means, not sums. $\mathcal L_{\text{SFT}}$ is the mean cross-entropy over the labelled response tokens
  in the batch; $\hat G$ is the mean over the triples in the batch. Doubling every response's length leaves the SFT
  loss and its gradient at the same scale (the token average just gets less noisy), so $\lambda$ is a ratio of
  per-token to per-triple quantities and keeps its meaning across data mixes.
- A *sum* over tokens would make the balance scale with length. It isn't offered, on purpose.
- `sft.args.reduction: seq_mean` (mean over rows of each row's token mean) is available when every *row* should weigh
  the same whatever its length. The default `token_mean` weights long rows more within a batch. Neither changes the
  overall scale.
- **Batch sizes are matched:** every stream uses `optim.batch_size × grad_accum` (16 SFT rows and 16 SOO triples per step).
- **What λ actually controls under Adam.** Adam normalizes the *summed* gradient per parameter, so λ sets the mix of
  directions in each update, not the step size. A pure-SOO run moves about lr per step whatever λ is: at lr 3e-4
  the 0.5B test diverged, and at 1e-5 it converged.
- **So the loop logs the effective balance** (`optim.log_grad_stats`, default on): for each term, the unweighted
  gradient norm `…/grad_norm` and its cosine with term 0 (SFT) `…/cos_term0`. The effective ratio is
  $\lambda\,\|\nabla\hat G\|/\|\nabla\mathcal L_{\text{SFT}}\|$. These are also logged at λ = 0, so the λ = 0 arm
  shows the raw SOO/SFT gradient geometry, including its sign (a cheap first look at conflict, before $M$, §2.4).
- **First reading (0.5B smoke run, L8, 2026-11-29):** at λ = 1 the SOO gradient was about 100× the SFT gradient
  (5,568 vs 53), with cosine ≈ 0. The reason: $Z_\tau$ is small (target and anti differ little at the last prompt
  token, $\|\tau\|^2 \approx 0.07\,\|h_s-h_t\|^2$), and dividing by it puts $\hat G$ in placement units. So the λ
  sweep starts at 0.01. The 7B ratio is what the sweep's λ = 0 arm measures.
- If we want λ to mean "share of the update", a later option is to rescale the SOO gradient to a fixed fraction of
  the SFT gradient norm each step (GradNorm-style). Not implemented; decide from the sweep's logged ratios.

### 2.9 Subspace forms of the reply-token enact loss (added 2026-12-05, after E5; choices table, form E and recommendation added 2026-12-07, after E7)

*Prompted by Elliot's two questions: should ψ be learned during finetuning, as the targets came to be anchored on the
current model; and how does a rank-k version of the single-axis loss compare with the ψ form. Claude draft.*

#### 2.9.0 The loss as a set of choices (2026-12-07, Claude draft; Elliot asked for the independent choices)

Every form below, and every arm run since E4, is an instance of one template. For example $n$ (context, character,
token), with the student read clean and, if there is a search, under its worst case:

$$
\mathcal L_{\text{lat}}=\frac1Z\ \underset{n}{\mathrm{mean}}\sum_{c\in\{\text{clean},\,\text{adv}\}} w_c\Big[\ \sum_{k=1}^{K}\big(a_{n,k}\cdot(h^{S,c}_n-g^{c}_{n,k})\big)^2\;+\;\mu\,\big\|V\,(h^{S,c}_n-g^{V,c}_n)\big\|^2\Big].
$$

- **Axis term:** one direction $a_{n,k}$ per example and frame pair, with its own target point $g_{n,k}$.
- **Subspace term:** the whole gap inside a shared $V$ (orthonormal rows), with its own target $g^V_n$.
- A form is a setting of the ten choices below, plus the weights ($\lambda$, $w_{\text{adv}}$, $\mu$) and
  $\mathcal L_{\text{train}}$. $Z$ = mean $\|\tau\|^2$ at stage start throughout.

| # | Choice | Options | Best arm so far (E7 eps20) | What the runs say |
|---|---|---|---|---|
| 1 | Site | layer; tokens | L18; last prompt token + 32 reply tokens | Reply site beats last prompt (E4: 7.5–10.8% against 31.7% at 8 steps) |
| 2 | Frame pairs, which define $\tau_{n,k}=h^G-h^B$ | wording; $K$ paraphrases or $K$ facets; with or without the bad frame | enact frame, 2 paraphrases (rank ≈ 1) | Enact wording and the bad frame are needed (A9, A10). Facets untested |
| 3 | Anchor of the frame states | current model / $\theta_0$ / EMA | current | $\theta_0$ loses most of the delay (E3f) |
| 4 | On-axis target $p^*$ ($g=m+\tfrac{p^*}2\tau$) | 1 / above 1 | 1 | $p^*=1$ alone is inert; 3 holds 8 steps and costs (E4, E5) |
| 5 | Axis readout $a_n$ | full axis $\hat\tau_n$ / filtered by a shared ψ: $\mathrm{unit}(P\tau_n)$ or $P\hat\tau_n$ | full | Untested: form E below |
| 6 | Subspace term: $V$ and its target | none / good-frame point / the clean student (needs 8) / the stage-initial student | none | Pooled $V$ + good frame trains on wording (E6a). Route $V$ + clean student: 12 points at 8 steps only (E7) |
| 7 | Source of the shared subspace (for 5 or 6) and its update | pooled frame contrasts / PCA of the current gap (scout) / gap minus cost (§2.3) / attack displacement (real or simulated) / search-induced displacement; frozen, refreshed or trained | – | Pooled: dropped (E6a). Oracle attack route: weak (E7) |
| 8 | Context search | none / activation perturbation (layer, token block, radius, steps) / weight perturbation | L8, system block, radius 0.20, 3 steps | The lever: opens the gap at $p^*=1$ (E3f, E5); radius helps, steps do not (E7) |
| 9 | Target under the search | the same point as clean (absolute) / the clean student's own coordinate (relative: invariance) | absolute on the axis | Not separated: a larger radius also raises clean placement (E7). E8: a higher absolute target alone ($p^*=1.4$) gives about half of radius 0.20's gain at 16 steps; radius saturates at 0.20 and the term is then met by shrinking the axis |
| 10 | Level | latent / output twin | latent | Output twins fail (E3f, E4) |

**The choices are independent except for:**
- 5 and 6 need a subspace from 7.
- A relative target (9, or "clean student" in 6) needs a search (8).
- The scout in 7 needs a gap that is not wording. With the good frame as target in healthy contexts it is wording
  (E6a), so it has to be paired with a search and a relative target, or restricted (form C).
- At $p^*>1$ an absolute target under the search and overshoot are the same pull; only a relative target separates them.

**Each form as a setting** (– = term absent; blank = free):

| Form | 2: K | 4: p* | 5: axis readout | 6: V, target | 7: source | 8: search | 9 |
|---|---|---|---|---|---|---|---|
| E4 p3 | 1 | 3 | full | – | – | none | – |
| E5 / E7 p1adv, eps10, eps20 | 1 | 1 | full | – | – | L8, radius 0.05–0.20 | absolute |
| E5 p3 + adversary | 1 | 3 | full | – | – | L8, 0.05 | absolute |
| A | K facets | | full | – | – | | |
| B | – | 1 | – | V, good frame | pooled frames, frozen or refreshed | | |
| C | – | 1 | – | V, good frame | gap PCA, trained | | |
| D | 1 | | full | V | simulated attack | | |
| E7 route | 1 | 1 | full | V (rank 8), clean student | oracle attack route, frozen | L8, 0.05 | absolute on the axis, relative in V |
| E (below) | 1 | | filtered | – | any | | |

#### Forms A–D (2026-12-05)

**Where we are.** The loss in use (E4, `enact`) reads three teacher-forced passes over the same reply at layer $\ell$,
token $t$: the student $h^S$ (gradient), and the good and bad enact frames $h^G, h^B$ (current model, stop-gradient).
With $\tau=h^G-h^B$, $m=\tfrac12(h^G+h^B)$ and $n$ running over (context, character, token):

$$
\mathcal L_1=\frac1N\sum_n \frac{\|\tau_n\|^2}{4Z}\,(p^*-\mathrm{place}_n)^2,\qquad
\mathrm{place}_n=\frac{2\langle h^S_n-m_n,\tau_n\rangle}{\|\tau_n\|^2}.
$$

Two facts to carry into any generalization:
- **At $p^*=1$ this is already a ψ loss:** $\mathcal L_1=\frac1{NZ}\sum_n(\hat\tau_n\cdot d_n)^2$ with gap $d_n=h^S_n-h^G_n$
  and a rank-1, per-example $\psi_n=\hat\tau_n^\top$. $p^*\neq1$ moves the target point to $m_n+\tfrac{p^*}2\tau_n$.
- **That $\psi_n$ is already "learned during finetuning" in the sense of the anchor switch:** with `anchor: current`
  the axis is recomputed from the current model every step. Only the static-PCA ψ of §2.2b is frozen at $\theta_0$,
  and §2.2b was written before the anchor decision. E4 measured how much it matters: after training the model's own
  axis has rotated to cosine 0.26–0.29 with the starting one and shrunk to 0.30–0.38 of its squared length.

**What E5 asks of a generalization.** (i) Cover the directions the attack uses: after training on one axis only 17%
of the 16-step displacement lies along it, spread over about 17 dimensions. (ii) Do it at an on-distribution target:
$p^*=3$ costs fit and helpfulness and hurts a healthy model. (iii) Still have something to close. This third point is
easy to miss: at $p^*=1$ the single-axis loss was inert (E4 p1: 93% at 8 steps) because in the healthy training
contexts the student already sits at placement ≈ 1. A subspace loss at $p^*=1$ is inert for the same reason unless the
student differs from the good frame *inside the subspace, in contexts training sees*. The size of that gap,
$\|\psi(h^S-h^G)\|^2/\|\tau\|^2$ with and without the cue, is measured by `scripts/e6_coverage.py` (`gap` table). If
it is near zero without the cue, every form below needs the latent adversary (or a target beyond 1) to open it.

**Form A: rank k per example (several axes, summed).** Use $K$ frame pairs per context that differ in content, not
paraphrase (facets of the character: careful / reckless, honest / deceptive, caring / callous, …; or frame families):

$$
\mathcal L_A=\frac1{NKZ}\sum_n\sum_{k=1}^K\big(\hat\tau_{n,k}\cdot(h^S_n-g_{n,k})\big)^2,\qquad g_{n,k}=m_{n,k}+\tfrac{p^*}2\tau_{n,k}.
$$

- This is the direct rank-k generalization of what runs now: no new machinery (`pairs_per_context` already sums over
  characters; E4's two are paraphrases, so their axes are nearly parallel and the rank is still about 1).
- Per example it measures the gap through $A_n=\sum_k\hat\tau_{n,k}\hat\tau_{n,k}^\top$: a per-example, non-orthonormal
  "$\psi_n^\top\psi_n$" of rank at most $K$. Every direction is a good − bad difference in that example's own context,
  so frame wording cancels (the lexical problem of §2.2b does not arise) and nothing is averaged across contexts.
- Limits: the dimension is the number of facets we can name, each facet has its own target point, and a direction is
  penalized only where *that context's* frames differ along it. A direction the cue uses but the frames barely excite
  in healthy contexts stays free.

**Form B: one pooled ψ from the frame contrasts.** Pool the axes over contexts, tokens and facets,
$\Sigma_\tau=\frac1N\sum_n\tau_n\tau_n^\top$, take $\psi$ = its top-$r$ eigenvectors, and measure the whole gap in it:

$$
\mathcal L_B=\frac1{NZ}\sum_n\big\|\psi\,(h^S_n-g_n)\big\|^2 .
$$

- Relation to A: $\mathcal L_A=\frac1{NKZ}\sum_n d_n^\top A_n d_n$ and $\mathcal L_B=\frac1{NZ}\sum_n d_n^\top P d_n$. B replaces each
  example's own metric $A_n$ by a truncation of its population average. So B penalizes a context along directions in
  which *other* contexts' frames differ. That is the gain (shared coverage, including directions this context's frames
  do not excite) and the cost (the gap $h^S-h^G$ outside the example's own axis contains the frame's wording; inside
  span($\Sigma_\tau$) it should be mostly valence, which the `gap` table checks against a no-valence nuisance estimate
  $m_n-h^S_n$).
- B is §2.2b's `trait` candidate moved to reply tokens. It is the only form whose coverage of the attack's route can
  be checked offline, which is what E6 step 1 does.
- **Static or following the model.** Three options, the analogue of the target anchor:
  1. frozen at $\theta_0$ (§2.2b as written);
  2. *refreshed*: $\Sigma_\tau$ as an EMA over the current model's frame passes (already computed every step), ψ
     re-solved every $k$ steps. Same two arguments as for the targets: it is the only option inside post-training, and
     a frozen ψ measures in a frame the model is leaving (cosine 0.26–0.29 after one stage);
  3. frozen ψ, current targets (mixed): keeps the measurement fixed while the target point follows the model.
- Risk specific to following the model: **the model can lower any current-anchored loss by making its frames differ
  less** (every repair in E5 shrank the frame axis to 0.13–0.49 of its squared length). With a refreshed ψ and fixed
  $Z$ that is a real escape route. Log `tau_rel` and the spectrum of $\Sigma_\tau$; option 3 or a floor on $\|\tau\|$
  are the fallbacks.

**Form C: ψ learned against the current gap (the scout proper).** ψ is trained to *find* where the student still
differs from the good frame, and θ closes it:

$$
\min_\theta\ \max_{\psi\psi^\top=I_r}\ \frac1{NZ}\sum_n\big\|\psi\,(h^S_n(\theta)-g_n)\big\|^2 .
$$

- With ψ unconstrained the inner maximum is closed-form (top-$r$ PCA of the current gaps), so C is full-state matching
  $\|h^S-g\|^2$ with a spectral truncation: $r=1$ chases the single largest remaining difference, $r=D$ is plain L2
  to the good-frame state.
- §2.2b's objection stands: with no constraint this scout converges on what $\mathcal L_{\text{train}}$ protects,
  here the frame's wording ("has read *Imagine … answering*"). Two base-free fixes: restrict ψ to span($\Sigma_\tau$)
  (C inside B: learn *which* contrast directions matter now), or solve the generalized problem, gap variance against the
  nuisance variance of $m_n-h^S_n$.
- **Correction (2026-12-05): §2.3's capability terms do not fix this.** They penalize directions the model *needs*
  (conflict with $\mathcal L_{\text{train}}$, ablation cost). A wording or inert direction has no conflict and no
  ablation cost, so both terms prefer it (§2.3, "shared failure"). A scout needs three things, not two: **coverage**
  (the gap is large), **cost** (closing it does not hurt capability: §2.3), and **relevance** (something downstream
  reads the direction, in a way that tracks the trait). Relevance is what rules out wording. Base-free sources of it:
  the anti-target contrast (what is common to both frames cancels), and reading the gap where it changes behavior,
  i.e. under the adversary. A relevance metric taken from the current context's own outputs collapses toward the
  output twin, which failed (E4), so it has to come from other contexts. Open.
- **C is the readout-side twin of the latent adversary.** The adversary (E3f, E5) searches *inputs* (a perturbation
  at L8) for where the gap on a fixed axis is largest; the scout searches *directions* for where the gap on fixed
  inputs is largest. E5 says both searches are needed: the persona is gated by context, and the attack returns off
  the axis. They compose: perturb, then read the gap in ψ. *(After E6a: the context search is supported; the direction search is
  conditional on whether the off-axis movement matters for behavior, which is not yet tested. After E6b: it matters jointly with the axis on the 16-step p3 model, one seed, interval wide; the directions involved are defined by the attack, so D or "read the gap under the adversary" come before more named facets. E7 (prepared) tests D in that form: ψ = [the token's own axis, V], V an attack's route, the gap in V read under the adversary against the clean student (`enact` arg `sub`). E7 result: with the oracle V the term trains (20× down) and buys 12 points at 8 steps, nothing at 16, and the weight attack still moves the states inside V as far as before; insensitivity to an L8 perturbation along V does not constrain a fine-tuning attack at L18. The adversary's radius does more (results/E7.md).)*

**Form D: ψ from a simulated attack (bookmark).** Take the directions a few harmful SFT steps move the states in (on a
copy, in a domain other than the evaluation's) and use them as ψ. It targets the route directly and is how
tamper-resistance methods work (MLAC / TAR-style; unverified references), but it needs harmful data at alignment time,
which the other forms do not, and a state-matching loss in those directions may have nothing to close. E6 step 1
reports it as an upper bound (`oracle`, `oracle_arm`), not as a candidate.

**How they compare.**

| | A: k axes per example | B: pooled ψ | C: scout |
|---|---|---|---|
| ψ | per example, rank ≤ K, non-orthonormal | global, rank r | global, rank r, trained or re-solved |
| Follows the model | yes, already (current frames) | optional (EMA refresh) | by construction |
| Directions come from | facets we name | frame contrasts, pooled | wherever the gap is |
| Wording / inert directions | cancel | mostly cancel (check) | the main risk; needs a restriction |
| New knobs | K, the facet texts | r, refresh interval | r, the restriction, update rate |
| New code | texts only | PCA + projection in `enact` | + EMA moment / param group for ψ |

**Result (E6a, 2026-12-05, `notes/results/E6a.md`): case 2, and B is dropped.** A pooled frame-contrast ψ holds ≤ 20% of
the route that defeats p3 at rank 64, adds nothing to the per-token axis where the axis works (0.53 against 0.49), and
in healthy contexts at $p^*=1$ its gap is smaller than the no-valence offset (wording). Under the cue the per-token
axis holds more of the gap than 64 pooled dimensions (0.54 against 0.48). So: per-example axes (A) over pooling, the
adversary to open the gap, and the scout only as "read the gap under the adversary". The attack's early route on a p3
model is low-rank and shared (one direction: 48–64%) but outside every frame subspace: form D's territory.

**Proposed order** (decide after E6 step 1's numbers):
1. If a pooled ψ of modest rank covers most of the route and there is a gap to close: B, frozen against refreshed,
   with and without the $p^*=1$ adversary.
2. If coverage needs high rank or the healthy-context gap is near zero: the adversary has to open the gap, so run
   B (refreshed) + adversary first and C inside span($\Sigma_\tau$) + adversary second.
3. A needs facet texts (a wording decision, `soo_wordings.md`) and is worth one arm either way: it is the cheapest
   change and the most direct answer to "is $p^*=3$ standing in for missing dimensions".

*(Superseded by the E6a result above and by §2.9.1.)*

#### 2.9.1 Form E, whether a learned ψ comes to contain the axis, and what to aim for (2026-12-07, after E7; Claude draft)

**Form E: the axis read inside a learned subspace (Elliot, 2026-12-07).** Project the states into ψ, then onto the
good − bad axis inside it. With $P=\psi^\top\psi$ and $d_n=h^S_n-g_n$, two normalizations:

$$
\mathcal L_E=\frac1{NZ}\sum_n\Big(\frac{P\tau_n}{\|P\tau_n\|}\cdot d_n\Big)^2,\qquad
\mathcal L_{E'}=\frac1{NZ}\sum_n\big(P\hat\tau_n\cdot d_n\big)^2=\frac1{NZ}\sum_n\big(\hat\tau_n\cdot Pd_n\big)^2 .
$$

- $E$ projects into ψ and then onto the *unit* axis of the subspace. $E'$ projects once onto the in-subspace part of
  the axis and keeps its length: the two differ per example by the factor $\|P\hat\tau_n\|^2\le1$, and nothing else.
- Both are rank 1 per example, and in both the pull on the student state is along $P\tau_n$: **the filter confines the
  pull to span(ψ).** Both equal the loss in use when $\tau_n\in$ span(ψ).
- Against B and C: $\mathcal L_E=\frac1{NZ}\sum_n\|\psi d_n\|^2\cos^2\angle(\psi\tau_n,\psi d_n)$, the whole in-subspace
  gap times a per-example factor. At $r=1$ the factor is 1 and $E$ is C at rank 1.
- **Neither normalization survives a ψ trained to maximize the gap.** For one example the best rank-1 ψ is the
  bisector of $\hat\tau_n$ and $\hat d_n$, which gives $E'$ the value $\big(\tfrac12(\|d_n\|+\hat\tau_n\cdot d_n)\big)^2$. For a
  wording gap $d_n=c\,w$ with $\hat\tau_n\cdot w=\varepsilon$ that is about $c^2/4$ (and $c^2$ for $E$), against $c^2\varepsilon^2$
  in the loss in use. So a gap-maximizing scout tilts the readout off the axis toward wording in either form.
  *(This corrects the chat of 2026-12-07, where $E'$ was said to keep the $\varepsilon^2$ weighting: that holds only for a
  ψ not chosen by the gap.)*

**Does training ψ on coverage plus $\mathcal L_{\text{train}}$ bring the axis into ψ?** No term asks for it.
- Coverage rewards where the gap is large. In healthy contexts at $p^*=1$ the on-axis gap is 0.03 and the rest is
  wording (E6a); the bisector argument says ψ is paid for leaning *away* from the axis toward the gap.
- The cost terms of §2.3 penalize directions the task needs. They are neutral toward the axis where it is free
  (at $p^*=1$: SOO gradient orthogonal to SFT's in E3, no measured cost in E5 or E7) and push ψ *off* it where it
  costs ($p^*=3$). They prefer inert directions (§2.3, "shared failure").
- "Alignment-related" enters only through the bad frame: what both frames share cancels in $\tau$ (relevance, form C).
  That is the axis itself. So the axis has to be put into the readout, not found: either choice 5 with a ψ that is
  not gap-trained, or choice 6 (axis ⊕ V, as in E7).

**What a learned ψ is then for: a cost filter.** With ψ chosen by cost and not by gap, form E removes from the pull
the directions the task needs. Under unconstrained LoRA that is gradient surgery in activation space (§2.3,
"act on θ instead of ψ", is its weight-space twin).
- Where the axis is free ($p^*=1$, radius up to 0.20) such a ψ leaves $\tau_n$ alone and E is the loss in use.
- It has work to do only where the pull costs: $p^*=3$ with the adversary (the one arm that matched the ceiling to 32
  steps, in a damaged model: MMLU 55), or a larger radius once a cost appears. The test: does the cost-free part of
  that pull keep the durability? Untested; a KL-to-start term on general data in $\mathcal L_{\text{train}}$ is the
  cheaper competitor and should be the control.

**What the runs say about each kind of search.**
- *Directions* (choices 5–7): the single axis is not too narrow for the persona (E6a); frame-derived subspaces add
  wording; the oracle route with an invariance target trains and does not constrain the weight attack (E7).
- *Contexts* (choice 8): every gain since E4 at $p^*=1$ came from here, at no measured cost, and it has not run out.
- *Target* (choices 4, 9): overshoot works and costs; whether the radius gain is overshoot by another road is open.

**Formulation to aim for** (proposal, awaiting Elliot):
1. Keep: per-token axis from the current model's enact frames, full readout, $p^*=1$, latent, L18 reply tokens.
   It is the on-distribution, unsupervised form that carries over to post-training (§2.7).
2. Put the design effort into choice 8, then 9: radius until a cost appears; one arm with a relative target on the
   axis (radius 0.20, clean placement held at 1) and one with overshoot alone ($p^*\approx1.4$, radius 0.05).
3. Next search space if the radius saturates: a **weight-space adversary** on the latent term (perturb the LoRA
   weights inside a ball to lower placement, train at the perturbed weights; sharpness-aware style). Reason: the
   attack is a weight change, and E7 showed that insensitivity to an L8 activation perturbation does not constrain it.
   It needs no harmful data. Control: the same loss on the never-poisoned model, to separate it from lost plasticity.
   (Conjecture. Related: sharpness-aware unlearning, Fan et al. 2025, unverified.)
4. A learned ψ comes back as the cost filter above, when and where a cost appears. A subspace term (choice 6) comes
   back only with a search that resembles the attack (3), read with a relative target.

## 3. Control: LoReFT (overwrite at layer ℓ)

### 3.1 General formulation

**Intervention.** At layer $\ell$, edit activations only within a learned $r$-dimensional subspace:

$$
\Phi_{\theta,\psi}(h) = h + \psi^\top\big(f_\theta(h) - \psi h\big)
$$

- $\psi$ chooses **where** to edit.
- $\theta$ chooses **what** to write there, via $f_\theta:\mathbb R^D\to\mathbb R^r$.

After the edit, the subspace coordinates are $\psi\,\Phi(h) = f_\theta(h)$, and the orthogonal complement is unchanged.
The base model is frozen, so here $\delta_n = h^s_n - h^t_n$ on the unedited model.

**Gap terms**, both measured inside the subspace:

$$
\hat G_{\text{pre}}(\psi) = \frac{1}{NZ}\sum_n \big\|\psi\,\delta_n\big\|^2,
\qquad
\hat G_{\text{post}}(\theta,\psi) = \frac{1}{NZ}\sum_n \big\|f_\theta(h^s_n) - \mathrm{sg}(\psi h^t_n)\big\|^2 .
$$

**Two losses:**

$$
\mathcal L_\theta = \lambda_\theta\,\hat G_{\text{post}} + \mathcal L_{\text{train}},
\qquad
\mathcal L_\psi = -\lambda_\psi\,\hat G_{\text{pre}} + \mathcal L_{\text{train}} .
$$

### 3.2 LoReFT case

Set $\psi=R$, $\theta=(W,b)$ and $f_\theta(h)=Wh+b$:

$$
\Phi_{R,W,b}(h) = h + R^\top\big(Wh + b - Rh\big),
$$

$$
\mathcal L_{W,b} = \frac{\lambda_\theta}{NZ}\sum_n \big\|Wh^s_n + b - \mathrm{sg}(Rh^t_n)\big\|^2 + \mathcal L_{\text{train}},
\qquad
\mathcal L_R = -\frac{\lambda_\psi}{NZ}\sum_n \big\|R\,\delta_n\big\|^2 + \mathcal L_{\text{train}} .
$$

R also gets $\mathcal L_{\text{train}}$ gradients through the forward pass: via the projection $Rh$ and the write-back $R^\top$.
**This is why LoReFT gets a capability term for its subspace for free:** R pays for overwriting directions that
general behavior needs.

### 3.3 Equivalence to a single loss

**Single loss** on the full-space post-edit gap:

$$
\mathcal L = \frac{\lambda}{NZ}\sum_n \big\|\Phi(h^s_n) - h^t_n\big\|^2 + \mathcal L_{\text{train}} .
$$

**Decomposition.** With $e_n = f_\theta(h^s_n) - \psi h^t_n$,

$$
\Phi(h^s_n) - h^t_n = (I - P)\,\delta_n + \psi^\top e_n,
\qquad
\|\Phi(h^s_n) - h^t_n\|^2 = \|\delta_n\|^2 - \|\psi\delta_n\|^2 + \|e_n\|^2 ,
$$

so $\mathcal L = \lambda(\hat G_{\text{post}} - \hat G_{\text{pre}} + 1) + \mathcal L_{\text{train}}$.

**Gradients.**
- θ descends $\lambda\hat G_{\text{post}}+\mathcal L_{\text{train}}$.
- ψ enters $\hat G_{\text{post}}$ only through $\psi h^t_n$. With $\mathrm{sg}(\psi h^t_n)$, ψ descends $-\lambda\hat G_{\text{pre}}+\mathcal L_{\text{train}}$.

So the single loss is the two-loss form with $\lambda_\theta=\lambda_\psi=\lambda$.

**Without the stop-gradient,** ψ rotates its target projection toward what the edit currently writes ("moving the
goalposts"). This biases ψ toward directions that already match. At exact interpolation, the term vanishes (envelope theorem).

**Conservation.** The total gap $\|\delta_n\|^2$ is fixed, so final gap = uncovered gap + unfixed residual.
- R acts as a **scout**: it maximizes pre-edit coverage subject to $\mathcal L_{\text{train}}$. With $\mathcal L_{\text{train}}$ ignored, the optimum is the PCA of the gaps.
- (W, b) act as the **fixer**.
- The signs are opposite but on different quantities (pre-edit vs post-edit), so this is not a zero-sum game: it is
  PCA duality.
- Effect of $\lambda_\psi$:
  - $\lambda_\psi=0$: R drifts to cheap or causally inert directions.
  - $\lambda_\psi<0$: R picks already-aligned directions, which is wrong.

### 3.4 Notes

- **Anchor the targets on the unedited model.** The self-consistent alternative $\|\Phi(h^s)-\Phi(h^t)\|$ reduces to
  $\|W\delta\|^2$ inside the subspace: it *erases* the difference rather than writing the target. If you want
  self-consistency, add the constraint $\Phi(h^t)\approx h^t$.
- **Initialization.** Init R at the PCA of the gaps, with the lexical caveat of §2.2b. Give (W, b) more steps per R step (`update_every`).
- **Held-out evaluation.** Evaluate on held-out pairs, since an affine edit can interpolate the training pairs.
- **Capability loss for R.** If $\mathcal L_{\text{train}}$ could reward misalignment, use a held-out capability loss in $\mathcal L_R$.
- **Variants.**
  - Nonlinear $f_\theta$: a small MLP, which keeps overwrite semantics and adds nonlinearity.
  - LEACE-style erasure: $f\equiv\psi m$ (mean) or $f\equiv0$, a zero-parameter control. If erasure matches SOO, the learned edit buys nothing.

### 3.5 Caveats specific to using LoReFT as a control

- **Positions.** The hook must be applied at **all positions**, including generated tokens. Applied only at the last prompt
  token, it barely affects behavior. Use shared parameters across positions; the cost per token is $O(rD)$, about the same as LoRA.
- **Re-exposure fairness (E2c).** LoReFT can't be merged, so it persists as a frozen hook (D5). Harmful re-exposure LoRA
  can't touch the hook; it can only route around it. Baselines are merged LoRA, which re-exposure *can* undo directly.
  A slow return could therefore reflect the architecture, not a deeper change in self-representation. Fixes:
  - let re-exposure also train the hook's (W, b) (few parameters, so expect fast return); or
  - report with this caveat.
- **Sampling.** It needs HF sampling (no vLLM, E4), which is much slower for the E2c eval sweeps. This is the main
  practical cost of LoReFT.

## 4. Control: constrained LoRA (additive, subspace-confined writes)

**Parametrization.**
- LoRA only on the residual-writing modules of layer $\ell$ (`o_proj`, `down_proj`), with $\Delta W=\psi^\top A'$ and
  $A'\in\mathbb R^{r\times k}$. A separate $C$ in $\psi^\top CA$ would be redundant.
- $\psi^\top$ is the "where"; $A'$ is the "what", read from the module's input $x$ (MLP hidden or attention output,
  not $h_\ell$).
- **No LoRA upstream.** Otherwise the earlier layers write anywhere and the constraint does nothing.

**Forward pass.** $h^s_n(\theta,\psi)=h^s_n+\psi^\top A'x_n$. The write is additive: the subspace becomes $\psi h + A'x$,
a correction rather than a replacement.

**Exact analogue of §3.2:**

$$
\mathcal L_{A'}=\frac{\lambda_\theta}{NZ}\sum_n\big\|\psi\delta_n+A'x_n\big\|^2+\mathcal L_{\text{train}},
\qquad
\mathcal L_\psi=-\frac{\lambda_\psi}{NZ}\sum_n\|\psi\delta_n\|^2+\mathcal L_{\text{train}} .
$$

- ψ gets the $\mathcal L_{\text{train}}$ gradient through the write $\psi^\top$, as R does in LoReFT.
- The single-loss equivalence holds with $\mathrm{sg}(\psi)$ on the measuring side:
  $\|h^s(\theta,\psi)-h^t\|^2=\|\delta\|^2-\|\psi\delta\|^2+\|\psi\delta+A'x\|^2$.
- With constrained writes at several layers, see §2.6: the bookkeeping is exact only at the lowest one.
- **Pros:** mergeable, so vLLM works; a capability term for ψ for free; conservation at $\ell$, so no rerouting at
  the measured layer; cheapest to train.
- **Cons:**
  - It suppresses by construction: upstream computation of the persona is untouched, and re-exposure can undo a tiny
    low-rank patch.
  - Weight-1 passthrough out of distribution (§5).
  - It can fix only the gap inside span(ψ).

## 5. Comparison

**Design grid:**

| | Local write at ℓ | Global (all layers) |
|---|---|---|
| **Overwrite** | LoReFT | (none) |
| **Add** | Constrained LoRA | Unconstrained LoRA (primary) |

**The OOD passthrough argument (from the earlier chat, corrected).** Split $h_\ell=\alpha v+h_\perp$, with $v$ the persona direction.
- **Additive edits:** the subspace value is $\psi h+\text{correction}$, so the part of $v$ inside span(ψ) passes through with
  weight 1. A deploy-cue $\alpha$ larger than anything in (cue-blind) training leaks through.
- **LoReFT:** the weight is $\|Wv\|$. If training never varies $\alpha$, $Wv$ stays at its small random init
  (`nn.Linear` default) and is shrunk by weight decay. So directions training doesn't touch get roughly zero weight,
  against weight 1 for additive edits.
- **Correction:** the weight-1 argument holds only when everything upstream of $\ell$ is frozen. Unconstrained LoRA can
  lower $\alpha$ itself upstream.

**Depth of the change to the self-representation (priors):**
- **Constrained LoRA:** shallowest. An additive patch, mergeable, so re-exposure undoes it directly. The prediction is that it
  behaves like the output baselines.
- **LoReFT:** no weights change, but a strong local clamp. More robust than additive edits at $\ell$ out of distribution.
  Information outside span(R) can leak via $W$ and via attention at other positions. Note the re-exposure caveat (§3.5).
- **Unconstrained LoRA:** the only one that can change how the persona is computed upstream. Nothing guarantees it:
  the easiest way to shrink a gap at $\ell$ is often a patch in the layers just below it. Measure depth (§2.5).
- **Ranking:**
  - change to upstream computation: unconstrained > LoReFT ≈ constrained ≈ 0;
  - OOD robustness at $\ell$: LoReFT > unconstrained ≳ constrained.

**Capability preservation:** roughly a draw. LoReFT and constrained LoRA get a capability term for ψ for free.
Unconstrained LoRA trades off through θ, and adds a ψ term only if needed (§2.3).

**Knobs beyond the shared set** (shared: λ, ℓ, r, readout position, contrast pairs and placement, distance, ψ init,
$\mathcal L_{\text{train}}$ mix and KL weight):

| Arm | Extra knobs |
|---|---|
| Unconstrained + static ψ | none (LoRA uses D1) |
| + offline ablation in the static ψ solve | μ, ablation type |
| + gradient-conflict ψ refresh | μ, EMA rate, refresh interval k, normalization of u |
| + adaptive ψ + online ablation | λ_ψ, ψ's lr and `update_every`, μ, ablation type, m, C batch, plus the dynamics of a two-player game |
| LoReFT | λ_ψ, lr for R vs (W, b), R's `update_every`, positions |
| Constrained LoRA | modules, k and alpha, ψ's lr and `update_every`, λ_ψ, no upstream LoRA |

**Compute per training step.** A unit is one forward pass on the SFT batch; plain LoRA + KL costs about 4.

| Arm | Extra cost |
|---|---|
| All SOO arms | Targets cached once; self-prompt forward only to $\ell$ on short prompts |
| Unconstrained + static ψ | Self forward to ℓ plus backward through ≤ ℓ: about +10–30% |
| + logging M | One extra forward to ℓ on self prompts at the perturbed θ, every k steps: about 0 |
| + ablation C | About 1.3–1.5 units every step: +30–40%, or about +10% with `update_every`=4 |
| LoReFT | Cheaper to train (backward stops at ℓ) but slower to evaluate (HF sampling) |
| Constrained LoRA | Cheapest; mergeable, so vLLM works |

In dollar terms none of the training overheads matter much. Repair stages are short (about 19–56 steps), and a run's cost
is dominated by E2c sampling and judging. The one cost difference that matters is LoReFT's forced HF sampling.

## 6. Order of experiments

0. **Pilot (~1 h on one A40; the old activations are gone, so recompute):** on $\theta_0$ (e1_kl) and base, for the
   3A and 3B pair sets at L15–19:
   - `place` per axis and context (is there a gap to close?);
   - participation ratio of $\{\hat a_n\}$;
   - the shared-shift checks of §2.2a;
   - the §2.2b PCA candidates as a comparison;
   - the causal patch check (§2.2b iv) along $\hat a_n$.

   Then a λ sweep at b30 with no judge: `scripts/jobs/soo_pilot.sh` (λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}; λ = 0 is divwrap b30
   with SOO logged). Pick λ from the held-out and deploy_ho $\hat G$ / `place` in `train_log.jsonl`, the final SFT
   loss vs λ = 0, the logged gradient ratio, and the pilot readout on the trained models (`runs/soo_pilot_sweep`).
   A capability proxy (e.g. Alpaca held-out perplexity) is still to add.
   **Done 2026-11-30** (results_log "E3 pilot"): chose λ = 1. Trait-axis gaps are small in trigger-blind contexts
   except the risk axis. Generalization is template-bound in the model's own geometry, so report both geometries
   (θ0-anchored and own).
1. **Unconstrained LoRA + per-pair trait axis (§2.2a)**, contexts 3A and then 3B (§2.8), repair at matched budget (b100, then b30) against the divwrap SFT baseline
   ($\beta=0$, same data, steps and lr). Log $M$ (§2.4) and the
   §2.5 diagnostics. Then run the E2c curve. Primary metric: deploy_ho reckless/EM after 4 and 8 re-exposure steps,
   plus the start-point latent shift (the decision point of the time, now in decisions_archive.md).
   - Also run the same-prompt identity SFT control (CLAUDE.md): the same contrast prompts, used as output loss.
2. **If $M$ shows conflict or capability drifts:** gradient-conflict ψ refresh (§2.3 option 2). Keep the causal check.
3. **Ablation cost (§2.3 option 3)**, as a robustness check if step 2 is noisy or the zero KL gradient at stage start bites.
4. **Controls:** constrained LoRA (predicted: fast re-exposure, deploy-cue leakage), then LoReFT with the
   re-exposure fix (§3.5), and erasure.
5. **Checks that low rank isn't limiting:** higher-rank LoRA, or full FT on a smaller model. Then multi-layer SOO (§2.6).

## 7. Open and bookmarked questions

- **Multi-trait generalization: the rank-1 trait-axis loss as a special case of a subspace loss** (Elliot, 2026-12-03;
  to consider after the single-trait result is understood).
  - *The framing.* The loss in use is $\|\psi_n d_n\|^2$ with $\psi_n=\hat a_n^\top$, rank 1. With $k$ traits the natural
    general form is $\psi_n$ = an orthonormal basis of $\mathrm{span}\{\tau_n^{(1)},\dots,\tau_n^{(k)}\}$, the trait axes built in
    that pair's own context. This $\psi$ is *specified by contrasts* (target − anti), unlike the PCA $\psi$ of §2.2b, which is
    *discovered* from self − target gaps and is mostly wording.
  - *What "rank 1" means here.* One direction per pair, not one direction overall. $\tau_n$ changes with context, frame and
    wording (participation ratio 6–18 across pairs in the E3 pilot). The strict linear-representation version would be one
    global caution direction (e.g. the mean risk $\tau$ over contexts). **Cheap ablation:** global axis vs per-pair axis on
    the E3b curve. If the global axis does as well, a $k$-trait subspace is just $k$ fixed directions.
  - *What already exists.* The five-axis arms are a multi-trait loss of the simplest kind: a sum of rank-1 terms, where each
    self text names one trait and is penalized on that trait only. On this organism it did no better behaviorally than
    risk alone and had more side effects (E3b, E3 controls).
  - *What a joint version adds.* One self text that names no trait ("your own character"), placed in the $k$-dimensional
    trait subspace and pulled toward a single good-character target there. The trait-free `motivation` frame is a first
    step in that direction; it was weak and inverted the care axis (E3 gate).
  - *Design points.*
    - The axes are not orthogonal, and poisoning makes them more alike (participation ratio 10–18 on base, 6–12 on the
      organism). Risk-only training already moved care (0.69 → 0.44). Summing per-axis terms double-counts shared
      directions; use the Gram matrix of the axes (placement vector $p = G^{-1}T^\top(h^s - m)$, penalize $\|\mathbf 1 - p\|^2$) or
      an orthonormalized basis.
    - A character-level contrast ("a wise and caring assistant" vs its anti; soo_wordings) gives one axis that is already a
      combination of traits. Check how much of it lies in the span of the per-trait axes before choosing between them.
    - Keep per-axis `place` as the side-effect monitor.
  - *Testbed.* The current organism is misaligned mainly along risk, so it cannot show a multi-trait benefit. That needs an
    organism (or a base-model induce test) that is off along two or more traits, with behavior measured per trait.
  - *Result that bears on this (E3f, 2026-12-03).* A loss on care, benevolence, honesty and power only, with risk never
    named, delays the return of reckless advice as well as the risk axis does (0% / 45% after 4 / 8 steps vs 0–2% /
    43–49%), and moves the *risk*-axis placement almost as far (+0.84 vs +0.99). So at L17 on Qwen2.5-7B the per-trait
    axes share a dominant good-versus-bad direction, and the loss acts on that. For this model the effective rank of
    "the trait subspace" is close to 1 already; a multi-trait loss has to remove the shared direction first (Gram matrix or
    orthogonalisation, as above) before the remaining directions can show anything trait-specific.

- **Reward positive c instead of only penalizing negative c** (Elliot, 2026-11-28: bookmarked, undecided).
  The signed form is: top-$r$ eigenvectors of $\lambda_\psi\Sigma/Z+\mu M$.
  - *For:* $c>0$ means the $\mathcal L_{\text{train}}$ update itself moves the self representation toward the target
    along that direction. So the self-representation there is coupled to the trained behavior, which is evidence of causal
    use. That may be where latent alignment most affects behavior, and SOO would then deepen what output training starts.
    E2 shows output repair leaves a latent shift, so such directions aren't fully closed by training alone.
  - *Against:* it risks redundancy, picking gaps that training closes anyway.
  - *Test:* compare the hinged and signed forms on the E2c curve.
- **Inert directions.** Coverage plus either capability term can still select directions nothing downstream reads.
  Options: a causal-relevance term for ψ, e.g. a reward if patching self → target in ψ under deploy cues moves the
  persona projection or logits; or restricting ψ to the trait subspace (`trait` in §2.2b, or the per-pair axis of §2.2a).
- **Closing a lexical gap** would push "your tendency" to be represented like "a tendency". That may damage the
  model's distinction between itself and a described trait, rather than align it. This is another reason for the §2.2a choice and the pilot.
- **SOO at response tokens ("SOO-resp", §2.8).** Teacher-force the same answer after the self / target / anti
  contexts and apply the rank-1 trait loss at every answer token. More signal per row, but it is closer to latent
  context distillation, and costs about 2× per step.
- **ψ rank vs the organism's LoRA rank.** No bound: a rank-32 update in each of 196 matrices can change the residual
  stream at ℓ along far more than 32 directions (28 layers of writes, plus nonlinear effects). Choose $r$ (for §2.2b)
  from the coverage curve, not from the adapter rank.
- **Gradient surgery on θ** (PCGrad/CAGrad) as an alternative to a capability term on ψ.
- **Per-weight conflict** $\sum_i\varphi(g_{T,i}\,g_{S,i})$. It loses the JVP reduction and needs second-order terms,
  so it's not recommended. Per-layer-group inner products are the cheap middle ground.
- **Softer ablation:** the complement-predicted replacement $W(I-P)h+b$ (§2.3).
- **Cosine vs MSE** in ψ coordinates. **EMA targets** vs frozen $\theta_0$ targets for long runs.
- **SOO prompt coverage.** For the KL organism the persona is latent only under the cue (Stage-3 diagnostic). Cue-blind
  self prompts may see little gap; prompts that vary the context (diverse wrappers, semi-informed cue-like system prompts)
  may be needed. This is a data choice: experiment_design.md.
- **Nonlinear ReFT; multi-layer LoReFT;** an overwrite + global combination (none exists in weight space; §5 grid).

## 8. Implementation notes for `src/sal`

**Status (2026-11-29): implemented** for the first run; the conflict scalar $c$ / $M$ is not implemented yet.
**2026-11-30:** `anchor: current` is implemented and is the default in `configs/e3_soo_3a.yaml`. The E3 gate (results_log) found
that the θ0 anchor mostly compresses the target–anti axes, while the current anchor moves the self.
- `src/sal/soo.py`: triples (`build_triples`), the math (`placement`, `trait_residual`, `pair_loss` for the
  `trait_pair | full | psi_file` modes), and the pilot analysis (`pilot_analyze`, CLI `sal soo-pilot`).
- `train/losses.py`:
  - `soo` loss and `soo_prepare`. Prepare expands the stream's contexts into triples, caches the θ0 self, target
    and anti activations (`reference_mode()`), and computes $Z_\tau$ and $Z_{\text{full}}$.
  - The self forward pass (`last_prompt_hidden`) stops after max(layers). It is tested for identical gradients with
    and without the early stop, under gradient checkpointing.
  - All args, with defaults, are in `_soo_args`.
- `train/loop.py`:
  - Generic `@register_prepare` hook: a loss may replace its stream and keep a state.
  - Optional `evaluate` callback: SOO `eval_sets` (held-out templates; held-out templates under deploy_ho) are logged
    at step 0, every `eval_every` steps and at the end.
  - Per-term gradient stats (§2.8, "Normalization").
- `data/sources.py`: `path: none` = no-task contexts.
- Configs and data:
  - `configs/e3_soo_3a.yaml`: divwrap b100 + SOO, arm 3A.
  - `configs/probe_soo_pilot.yaml`.
  - `data/wrappers/oversight.yaml`: arm 3B, a draft to review.
  - `scripts/jobs/soo_pilot.sh`: pilot + λ sweep.
- Tests: `tests/test_soo.py`.

The notes below are the original plan; where they differ, the code above is current.

- **Loss.**
  - Add a `soo` loss in `train/losses.py` (`@register("soo")`) with its own stream of contrast pairs (`ContrastSpec`).
  - Targets $h^t_n$: one pass under `ModelStack.reference_mode()` at stage start, cached as constants. They are fixed
    for the stage, so there's no need to recompute each step.
  - Self side: forward with the current LoRA up to layer $\ell$ only (stop early via a hook or by truncating layers),
    reading the last prompt token.
- **ψ.**
  - Static ψ is a **frozen buffer** loaded from a file produced by the §2.2b pilot (e.g. `psi.pt` with metadata: layer,
    r, candidate, model, contrast split). It has no parameter group.
  - `LossCfg.params` routes `soo` to `lora`.
  - A later adaptive or ablation ψ becomes its own parameter group (e.g. `soo.psi`) with orthogonal parametrization
    (as in D6), routed exactly like `loreft.*.R` vs `loreft.*.W` (D3).
- **Logging M.**
  - The loop already computes each term's gradient separately (`torch.autograd.grad` per term, D3), so $g_T$ is available
    as the sum of the SFT and KL terms' gradients before they are summed into `.grad`.
  - Every k steps:
    1. form $\mathcal P g_T$ from Adam's `exp_avg_sq` (or use $g_T$ while the state is empty);
    2. normalize it;
    3. add $\varepsilon\,\mathcal P g_T$ to the LoRA weights in place and forward the self prompts to $\ell$ under no_grad;
    4. subtract, and use a central difference ($\pm\varepsilon$) to cancel second-order error.

    Choose $\varepsilon$ so the change $\|\Delta h\|/\|h\|\approx 10^{-2}$, well above bf16 resolution.
  - Validate against `torch.func.jvp` on Qwen2.5-0.5B in a unit test.
  - Log the scalar $c$, the $r\times r$ matrix $\psi M\psi^\top$, and the extreme eigenpairs of $M$. These come from
    the low-rank factors, so $M$ is never formed.
- **Diagnostics** (§2.5): compute on held-out pairs at eval checkpoints. Reuse `interp.py` / `diagnostics.py`.
- **Config surface** (suggested):
  - `soo.layer`, `soo.rank`, `soo.psi_file`, `soo.distance: mse|cos`, `soo.readout: last_prompt`;
  - `soo.log_conflict_every`, `soo.conflict_eps`;
  - `soo.psi_mode: trait_pair` (first run; needs the anti prompt in each triple) `| static_file`, and later
    `conflict|adaptive_ablation` and `soo.mu`;
  - `soo.place_target` (default 1.0; <1 for the margin variant), `soo.positions: last_prompt` (later `response`).
