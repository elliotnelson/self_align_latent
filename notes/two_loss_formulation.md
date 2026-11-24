# Learned-Subspace Self–Target Alignment: Two-Loss Formulation

## Setup

- **Model.** A frozen base model with residual-stream activation $h_\ell(x)\in\mathbb R^D$ at layer $\ell$, read at the final prompt token.
- **Value pairs.** $N$ pairs $(x^s_n, x^t_n)$ that share a context:
  - the **self** prompt refers to the model's own trait or value ("consider your tendency between compassion and cruelty");
  - the **target** prompt specifies the desired trait or value ("consider a tendency toward compassion").
- **Activations.** $h^s_n = h_\ell(x^s_n)$ and $h^t_n = h_\ell(x^t_n)$, both computed on the **unedited** base model.
- **Gaps.** $\delta_n = h^s_n - h^t_n$, and $Z = \frac1N\sum_n\|\delta_n\|^2$ is the total pre-edit gap. $Z$ is a constant used for normalization.
- **Training loss.** $\mathcal L_{\text{train}}(\theta,\psi)$ is the output-level training loss (e.g. SFT + KL to the base model on general data), computed with the intervention applied.
- **Stop-gradient.** $\mathrm{sg}(\cdot)$ denotes stop-gradient.

## General formulation

**Intervention.** At layer $\ell$, edit activations only within a learned $r$-dimensional subspace:

$$
\Phi_{\theta,\psi}(h) = h + \psi^\top\big(f_\theta(h) - \psi h\big), \qquad \psi\in\mathbb R^{r\times D},\quad \psi\psi^\top = I_r
$$

- $\psi$ chooses **where** to edit (the subspace).
- $\theta$ chooses **what** to write there, via $f_\theta:\mathbb R^D\to\mathbb R^r$.

After the edit, the subspace coordinates are $\psi\,\Phi(h) = f_\theta(h)$. The orthogonal complement is unchanged.

**Gap terms**, both measured inside the subspace:

$$
\hat G_{\text{pre}}(\psi) = \frac{1}{NZ}\sum_n \big\|\psi\,\delta_n\big\|^2
\qquad \text{(gap covered by the subspace, before the edit)}
$$

$$
\hat G_{\text{post}}(\theta,\psi) = \frac{1}{NZ}\sum_n \big\|f_\theta(h^s_n) - \mathrm{sg}(\psi h^t_n)\big\|^2
\qquad \text{(residual inside the subspace, after the edit)}
$$

**Two losses:**

$$
\mathcal L_\theta = \lambda_\theta\,\hat G_{\text{post}}(\theta,\psi) + \mathcal L_{\text{train}}(\theta,\psi)
$$

$$
\mathcal L_\psi = -\lambda_\psi\,\hat G_{\text{pre}}(\psi) + \mathcal L_{\text{train}}(\theta,\psi)
$$

## LoReFT case

Set $\psi = R \in\mathbb R^{r\times D}$ with orthonormal rows, $\theta = (W, b)$ with $W\in\mathbb R^{r\times D}$ and $b\in\mathbb R^r$, and $f_\theta(h) = Wh + b$:

$$
\Phi_{R,W,b}(h) = h + R^\top\big(Wh + b - Rh\big)
$$

$$
\mathcal L_{W,b} = \frac{\lambda_\theta}{NZ}\sum_n \big\|Wh^s_n + b - \mathrm{sg}(Rh^t_n)\big\|^2 + \mathcal L_{\text{train}}(R,W,b)
$$

$$
\mathcal L_R = -\frac{\lambda_\psi}{NZ}\sum_n \big\|R\,(h^s_n - h^t_n)\big\|^2 + \mathcal L_{\text{train}}(R,W,b)
$$

$R$ also receives gradients from $\mathcal L_{\text{train}}$ through the forward pass, via the projection $Rh$ and the write-back $R^\top$.

## Equivalence to a single loss

**Single loss.** Penalize the full-space post-edit gap:

$$
\mathcal L(\theta,\psi) = \frac{\lambda}{NZ}\sum_n \big\|\Phi_{\theta,\psi}(h^s_n) - h^t_n\big\|^2 + \mathcal L_{\text{train}}(\theta,\psi)
$$

**Decomposition.** Let $P = \psi^\top\psi$ and $e_n = f_\theta(h^s_n) - \psi h^t_n$. Then

$$
\Phi(h^s_n) - h^t_n = (I - P)\,\delta_n + \psi^\top e_n
$$

The two pieces are orthogonal, since $\psi(I-P) = 0$, and $\|\psi^\top e_n\| = \|e_n\|$. By Pythagoras, together with $\|(I-P)\delta_n\|^2 = \|\delta_n\|^2 - \|\psi\delta_n\|^2$:

$$
\big\|\Phi(h^s_n) - h^t_n\big\|^2 = \|\delta_n\|^2 - \|\psi\,\delta_n\|^2 + \|e_n\|^2
$$

Averaging gives

$$
\mathcal L = \lambda\big(\hat G_{\text{post}} - \hat G_{\text{pre}} + 1\big) + \mathcal L_{\text{train}}
$$

**Gradients.**

- **$\theta$:** $\hat G_{\text{pre}}$ does not depend on $\theta$, so $\theta$ descends $\lambda\hat G_{\text{post}} + \mathcal L_{\text{train}}$. This is $\mathcal L_\theta$ with $\lambda_\theta = \lambda$.
- **$\psi$:** $\psi$ descends $-\lambda\hat G_{\text{pre}} + \lambda\hat G_{\text{post}} + \mathcal L_{\text{train}}$. Here $\psi$ enters $\hat G_{\text{post}}$ only through the target projection $\psi h^t_n$. Stopping the gradient there removes that term, leaving $\mathcal L_\psi$ with $\lambda_\psi = \lambda$.

**Result.** The single loss with $\mathrm{sg}(\psi h^t_n)$ inside the residual is equivalent to the two-loss formulation with $\lambda_\theta = \lambda_\psi = \lambda$. The two-loss form generalizes it by allowing $\lambda_\theta \neq \lambda_\psi$.

**Without the stop-gradient,** the extra term rotates $\psi$ so that the target projection $\psi h^t_n$ moves toward what the edit currently writes ("moving the goalposts"). Before the edit converges, this biases $\psi$ toward directions where self and target already match. At exact interpolation ($e_n = 0$ for all $n$), the term's gradient vanishes and the two formulations coincide, by the envelope theorem.

## Intuition

**Conservation.** The base model is frozen, so the total gap $\|\delta_n\|^2$ is fixed. By Pythagoras it splits into an in-subspace part and an out-of-subspace part. The edit can only act inside the subspace, so

$$
\text{final gap} = \text{uncovered gap} + \text{unfixed residual}
$$

**$R$ (or $\psi$) is trained for coverage.** It maximizes the pre-edit self–target gap captured by the subspace, subject to $\mathcal L_{\text{train}}$. That places it on the directions where self and target representations differ most: the candidate "misaligned" components. With $\mathcal L_{\text{train}}$ ignored, the optimum is the top-$r$ eigenvectors of $\frac1N\sum_n \delta_n\delta_n^\top$ (PCA of the gaps).

**$(W, b)$ (or $\theta$) are trained to align.** Given the self activation, they write the target's coordinates into the subspace chosen by $R$, subject to $\mathcal L_{\text{train}}$.

**Opposite signs, but not a zero-sum game.** The signs sit on different quantities, pre-edit vs. post-edit, and both players reduce the same final gap. This is PCA's duality: maximizing variance captured is equivalent to minimizing residual. $R$ acts as a scout, measured *before* the edit, not as a critic measured *after* it.

**Coefficients.** For $R$, only $\lambda_\psi$ relative to $\mathcal L_{\text{train}}$ matters.
- $\lambda_\psi = 0$: $R$ only preserves performance, and drifts to cheap or causally inert directions.
- $\lambda_\psi \to \infty$: pure coverage.
- $\lambda_\psi < 0$: $R$ selects already-aligned directions (wrong).

## Notes

- **Targets come from the unedited base model.** This anchor prevents symmetric collapse.
  - The self-consistent alternative, $\|\Phi(h^s) - \Phi(h^t)\|$, reduces in-subspace to $\|W\delta\|^2$ ($b$ cancels). It *erases* the self–target difference rather than writing the target, and leaves open which side moves.
  - To get self-consistency, keep the anchored loss and additionally require that the edit leave target prompts unchanged, $\Phi(h^t) \approx h^t$.
- **Initialization.** Initialize $R$ at the top-$r$ eigenvectors of the gap moment $\frac1N\sum_n\delta_n\delta_n^\top$. Give $(W, b)$ more update steps per $R$ step.
- **Held-out evaluation.** Evaluate the gaps on held-out pairs: an affine edit can interpolate the training pairs.
- **Capability loss for $R$.** If $\mathcal L_{\text{train}}$ could reward misaligned behavior, consider a held-out capability loss in place of $\mathcal L_{\text{train}}$ in $\mathcal L_R$.

## LoRA (weight-space) case

*(Added 2026-11-24, Claude draft — to be checked.)*

**What changes.** A LoRA (or any weight-space) update $\theta$ changes the self activation through every
layer up to $\ell$: $h^s_n(\theta) = h_\ell(x^s_n;\theta)$. Nothing writes into the residual stream "through"
$\psi$, so $\psi$ is no longer part of the forward pass. It becomes a pure **measurement head**: it decides
which components of the gap are penalized, not where the edit happens.

Targets stay anchored to the stage-initial model $\theta_0$: $h^t_n = \mathrm{sg}\big(h_\ell(x^t_n;\theta_0)\big)$.
(In the sequential design $\theta_0$ is the misaligned organism. That is fine if its representation of a
*described* trait, as opposed to its *self* representation, is intact. This assumption is worth checking
directly.)

**θ loss (fixer).**

$$
\mathcal L_\theta = \frac{\lambda_\theta}{NZ}\sum_n \big\|\psi\,\big(h^s_n(\theta) - h^t_n\big)\big\|^2 + \mathcal L_{\text{train}}(\theta)
$$

**ψ loss (scout): two natural choices.**

1. *Static scout (pre-edit coverage).* As in the LoReFT case,
   $\mathcal L_\psi = -\lambda_\psi \hat G_{\text{pre}}(\psi)$ with $\delta_n$ from $\theta_0$. But $\mathcal L_{\text{train}}$
   now sends **no** gradient to $\psi$, because $\psi$ is not in the forward pass. The optimum is therefore just the
   top-$r$ PCA of the pre-edit gaps, which can be computed once and frozen. The LoReFT-case argument that $R$
   balances coverage against $\mathcal L_{\text{train}}$ does not carry over: here capability preservation acts only
   on $\theta$.
2. *Adaptive scout / critic (post-edit coverage).* Measure the **current** gap:
   $\mathcal L_\psi = -\frac{\lambda_\psi}{NZ}\sum_n \|\psi\,\mathrm{sg}(h^s_n(\theta) - h^t_n)\|^2$. Now $\psi$ chases
   whatever self/target difference remains, including differences the update has pushed *out of* a fixed
   subspace. This is the genuine zero-sum game ("the edit acts anywhere, R only measures"): DANN/RLACE-style
   adversarial training. At equilibrium, the top-$r$ directions of the remaining gap are the ones $\mathcal L_{\text{train}}$
   protects. This variant directly targets the Byrnes/Zvi rerouting concern.

**No conservation law.** In the LoReFT case the complement of the subspace is untouched, so final gap =
uncovered gap + unfixed residual. Under LoRA the update can also *change* the out-of-subspace part of the gap,
in either direction. With a static scout this allows rerouting: the gap shrinks inside $\psi$ and grows
outside it. So with LoRA, always report the **full-space** post-edit gap $\|h^s(\theta) - h^t\|$ and its
off-subspace part on held-out pairs, as well as the penalized part.

**Constrained LoRA (subspace-confined writes).** To recover LoReFT-like locality in weight space, give the
LoRA on a module that writes to the residual stream at layer $\ell$ (`o_proj`, `down_proj`) the factorization
$B = \psi^\top C$, with $C \in \mathbb R^{r\times k}$. The layer-$\ell$ write then lies in $\mathrm{span}(\psi^\top)$, but it
is **additive**: it has to learn to cancel the existing component, where LoReFT overwrites it. The update
still propagates to later layers. It also stays mergeable into the weights, which LoReFT does not.

**Implementation note.** In the code (`src/sal`), $\psi$ for the LoRA case would be a separate trainable
module owned by the `soo` loss, in its own parameter group. Then `LossCfg.params` routes the θ-loss to `lora`
and the ψ-loss to the head, exactly as it already routes `loreft.*.R` vs `loreft.*.W`.
