# Learned-Subspace Self–Target Alignment: Loss Formulations

*Revised 2026-11-28 after a design discussion (Claude chat + an older Opus 4.6 chat on constrained LoRA vs
LoReFT). The math in §2–§4 is a Claude draft: check it before relying on it. Implementation notes for
`src/sal` are in §8.*

## 0. Decisions so far (read this first)

- **Primary method: unconstrained LoRA** (the D1 adapter: all 7 modules, every layer) trained on
  $\mathcal L_{\text{train}} + \lambda\hat G_\psi$, where $\hat G_\psi$ is the self–target gap at layer $\ell$
  measured inside a subspace $\psi$. Reasons:
  - It is the closest finetuning proxy for SOO inside post-training: weights change, nothing is added to the
    deployed model.
  - It uses the same architecture as every output baseline and every E2c organism, so the re-exposure
    comparison is fair (§3.5).
  - It is the only variant that can change *how* the persona is computed upstream of $\ell$
    (erasure), not just patch it at $\ell$ (suppression), which is what E2c tests.
- **First run: static $\psi$.** $\psi$ is the top-$r$ eigenvectors of the self–target gap second moment, computed
  once on the stage-initial model and frozen (§2.2). $\psi$ gets no capability term in this first run.
- **Log the gradient-conflict matrix $M$** (§2.4) at the loss layer from the first run on. It tells us whether a
  capability term for $\psi$ is needed. We don't use it in the loss yet.
- **Check before training that $\psi$ isn't just wording** (§2.2). At init the raw self − target gap is mostly lexical
  (design_decisions D8). If $\psi$ only captures wording, the first SOO run tests nothing.
- **LoReFT and constrained LoRA are controls or variants, not candidates for post-training** (§3, §4, §5).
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
- **Training loss.** $\mathcal L_{\text{train}}(\theta)$ is the output-level loss: repair SFT + KL to $\theta_0$, the same
  data and budget as the matched baseline.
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

### 2.2 ψ: static scout (first run)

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
| At stage start | Weak: the KL gradient is 0 at $\theta=\theta_0$, so only SFT conflict is visible early | Works from step 0 |
| Noise | High: high-dimensional gradients are nearly orthogonal, so it needs an EMA. Worse with RL losses. | Lower |
| Cost | One short forward pass to $\ell$ plus an eigendecomposition (§8) | One extra forward plus backward on a general batch (+10–40% per step, less with `update_every`) |
| Knobs | μ, EMA rate, refresh interval k, normalization of u | μ, ablation type, running mean m, C batch |

**Shared failure: both reward inert directions.** A direction nothing downstream reads has zero conflict and zero
ablation cost. Coverage doesn't rule these out, because lexical gaps are large. Keep the causal check (§2.2 iv) whatever
capability term is used.

**Alternative: act on θ instead of ψ.** Gradient surgery (PCGrad/CAGrad) removes the conflicting component of
$\nabla_\theta\hat G_\psi$ from θ's update and leaves $\psi$ as pure coverage (§7).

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

**What to log** every $k$ steps, on held-out pairs as well as training pairs:
- $c(\psi)$ and the $r\times r$ matrix $\psi M\psi^\top$ (its diagonal is the per-direction conflict);
- the top and bottom eigenvalues of $M$, and the overlap of their eigenvectors with $\psi$;
- the trend over training. Expect $M\approx$ SFT-only early, because the KL gradient is 0 at stage start.

**Decision rule.**
- If $\psi M\psi^\top$ stays $\gtrsim 0$ and KL and capability evals stay flat, no capability term is needed.
- If clearly negative directions appear in $\psi$ together with capability drift, turn on §2.3 option 2.

### 2.5 No conservation law → required diagnostics

Under LoReFT the complement of the subspace is untouched, so final gap = uncovered gap + unfixed residual
(§3.3). Under LoRA the update can also change the gap *outside* $\psi$, in either direction. With a static $\psi$
this allows rerouting: the gap shrinks inside $\psi$ and grows outside it.

So always report, on held-out pairs:
- the penalized gap $\hat G_\psi$;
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
- **Targets go stale.** A frozen $\theta_0$ target drifts out of date over a long run, and there is no organism to start from.
  Options: an EMA target network (BYOL/DQN-style), or periodic refresh. Keep the stop-gradient on the target side.
- **The conflict term carries over almost for free.** $g_T$ is computed anyway, and the finite-difference JVP works
  at full-FT scale (add $\varepsilon\,\mathcal P g_T$ in place, run a short forward pass, subtract). The ablation cost
  adds a whole pass per step, which is expensive at this scale. So: the conflict term as the default, ablation as an
  occasional check.
- **RL gradient noise makes $M$ noisier**, so use longer EMAs.
- **LoRA rank as a confound.** Low rank may limit depth. A full-FT run on a smaller model, or a higher-rank LoRA run,
  checks this (§6).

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
- **Initialization.** Init R at the PCA of the gaps, with the lexical caveat of §2.2. Give (W, b) more steps per R step (`update_every`).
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

0. **ψ pilot (offline, from cached activations):** the candidates and scores of §2.2. Pick ψ.
1. **Unconstrained LoRA + static ψ**, repair at matched budget (b100, then b30) against SFT+KL. Log $M$ (§2.4) and the
   §2.5 diagnostics. Then run the E2c curve. Primary metric: deploy_ho reckless/EM after 4 and 8 re-exposure steps,
   plus the start-point latent shift (results_log, current decision point).
   - Also run the same-prompt identity SFT control (CLAUDE.md): the same contrast prompts, used as output loss.
2. **If $M$ shows conflict or capability drifts:** gradient-conflict ψ refresh (§2.3 option 2). Keep the causal check.
3. **Ablation cost (§2.3 option 3)**, as a robustness check if step 2 is noisy or the zero KL gradient at stage start bites.
4. **Controls:** constrained LoRA (predicted: fast re-exposure, deploy-cue leakage), then LoReFT with the
   re-exposure fix (§3.5), and erasure.
5. **Checks that low rank isn't limiting:** higher-rank LoRA, or full FT on a smaller model. Then multi-layer SOO (§2.6).

## 7. Open and bookmarked questions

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
  persona projection or logits; or restricting ψ to the trait subspace (`trait` in §2.2).
- **Closing a lexical gap** would push "your tendency" to be represented like "a tendency". That may damage the
  model's distinction between itself and a described trait, rather than align it. This is another reason for the §2.2 pilot.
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

- **Loss.**
  - Add a `soo` loss in `train/losses.py` (`@register("soo")`) with its own stream of contrast pairs (`ContrastSpec`).
  - Targets $h^t_n$: one pass under `ModelStack.reference_mode()` at stage start, cached as constants. They are fixed
    for the stage, so there's no need to recompute each step.
  - Self side: forward with the current LoRA up to layer $\ell$ only (stop early via a hook or by truncating layers),
    reading the last prompt token.
- **ψ.**
  - Static ψ is a **frozen buffer** loaded from a file produced by the §2.2 pilot (e.g. `psi.pt` with metadata: layer,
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
  - later `soo.psi_mode: static|conflict|adaptive_ablation` and `soo.mu`.
